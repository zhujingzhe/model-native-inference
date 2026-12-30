#!/usr/bin/env python3
"""CPU-only bounded-scope analysis of PyTorch Chrome traces and vLLM logs.

Interval unions describe observed GPU kernel occupancy, not causal critical
paths. Files/devices are not merged across potentially different clock domains.
Unknown kernels stay unclassified; NCCL uses an explicit name match only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import re


ITERATION_RE = re.compile(
    r"Iteration\((?P<iteration>\d+)\):\s*"
    r"(?P<context_requests>\d+) context requests,\s*"
    r"(?P<context_tokens>\d+) context tokens,\s*"
    r"(?P<generation_requests>\d+) generation requests,\s*"
    r"(?P<generation_tokens>\d+) generation tokens,\s*"
    r"iteration elapsed time:\s*(?P<elapsed_ms>[\d.]+) ms(?P<dummy>\s*\(dummy\))?"
)
ENGINE_RE = re.compile(r"\bEngine\s+(\d+)\s*:")
KV_RE = re.compile(r"(?P<device>\w+) KV cache usage:\s*(?P<percent>[\d.]+)%")
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
DETAILED_ANNOTATION_RE = re.compile(
    r"^execute_(?P<scheduled>\d+)_context_(?P<context_requests>\d+)"
    r"\(sq(?P<context_tokens>\d+)sk\d+sqsq\d+sqsk\d+\)_generation_"
    r"(?P<generation_requests>\d+)\(sq(?P<generation_tokens>\d+)sk\d+sqsq\d+sqsk\d+\)$"
)
SIMPLE_ANNOTATION_RE = re.compile(
    r"^execute_context_(?P<context_requests>\d+)\((?P<context_tokens>\d+)\)"
    r"_generation_(?P<generation_requests>\d+)\((?P<generation_tokens>\d+)\)$"
)


def union_intervals(intervals):
    """Union of half-open intervals; adjacency may be merged without changing length."""
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def interval_length(intervals):
    return sum(end - start for start, end in union_intervals(intervals))


def intersection_length(left, right):
    left, right = union_intervals(left), union_intervals(right)
    i = j = 0
    overlap = 0.0
    while i < len(left) and j < len(right):
        overlap += max(0.0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def valid_interval(event):
    try:
        start, duration = float(event["ts"]), float(event["dur"])
    except (KeyError, ValueError, TypeError):
        return None
    if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
        return None
    return start, start + duration


def is_kernel(event):
    # PyTorch labels real CUDA/HIP kernel activity 'kernel'. CPU operators,
    # runtime calls, memcpy and annotations must not count as GPU kernels.
    categories = {item.strip().lower() for item in str(event.get("cat", "")).split(",")}
    return event.get("ph") == "X" and "kernel" in categories


def kernel_device(event):
    args = event.get("args") or {}
    for key in ("device", "device_id", "Device Id"):
        if key in args:
            return str(args[key]), "explicit_event_args"
    # A profiler PID can denote a GPU but isn't guaranteed to be a CUDA device
    # ordinal. Keep unresolved groups distinct without asserting that mapping.
    return f"unresolved_pid:{event.get('pid', 'missing')}", "unresolved_profiler_pid"


def parse_annotation(name):
    match = DETAILED_ANNOTATION_RE.match(name) or SIMPLE_ANNOTATION_RE.match(name)
    if not match:
        return None
    result = {key: int(value) for key, value in match.groupdict().items()}
    result["mixed_context_generation_tokens"] = (
        result["context_tokens"] > 0 and result["generation_tokens"] > 0
    )
    return result


def summarize_device(rows, top_names=30):
    all_intervals = [interval for _, interval in rows]
    nccl = [interval for event, interval in rows if "nccl" in str(event.get("name", "")).lower()]
    other = [interval for event, interval in rows if "nccl" not in str(event.get("name", "")).lower()]
    merged = union_intervals(all_intervals)
    start, end = (merged[0][0], merged[-1][1]) if merged else (None, None)
    span = end - start if start is not None else 0.0
    busy = interval_length(all_intervals)
    overlap = intersection_length(nccl, other)
    name_counts = Counter()
    name_duration = Counter()
    for event, interval in rows:
        name = str(event.get("name", ""))
        name_counts[name] += 1
        name_duration[name] += interval[1] - interval[0]
    return {
        "kernel_event_count": len(rows),
        "first_kernel_ts_us": start, "last_kernel_end_us": end,
        "observed_kernel_span_us": span,
        "kernel_duration_sum_us_not_critical_path": sum(e - s for s, e in all_intervals),
        "kernel_union_busy_us": busy,
        "kernel_union_busy_fraction_of_observed_span": busy / span if span else None,
        "gaps_without_kernel_within_observed_span_us": max(0.0, span - busy),
        "nccl_named_kernel_event_count": len(nccl),
        "nccl_named_kernel_union_us": interval_length(nccl),
        "other_unclassified_kernel_union_us": interval_length(other),
        "nccl_other_kernel_overlap_us": overlap,
        "nccl_without_other_kernel_us_not_exposed_latency": interval_length(nccl) - overlap,
        "streams_seen": sorted({str((event.get("args") or {}).get("stream", event.get("tid", "unknown")))
                                for event, _ in rows}),
        "kernel_name_classification": "explicit case-insensitive 'nccl' substring; all others unclassified",
        "top_kernel_names_by_cumulative_duration_not_critical_path": [
            {"name": name, "event_count": name_counts[name], "cumulative_duration_us": total}
            for name, total in name_duration.most_common(top_names)
        ],
    }


def analyze_trace_payload(payload, source="<memory>", top_names=30):
    if isinstance(payload, list):
        events, metadata = payload, {}
    elif isinstance(payload, dict) and isinstance(payload.get("traceEvents"), list):
        events = payload["traceEvents"]
        metadata = {key: payload[key] for key in (
            "schemaVersion", "displayTimeUnit", "traceName", "baseTimeNanoseconds",
            "distributedInfo", "deviceProperties", "trace_id", "vllm_version",
            "record_shapes", "host_name", "cuda_runtime_version", "cuda_driver_version",
            "cupti_version") if key in payload}
    else:
        raise ValueError("Expected Chrome event list or object with traceEvents list")
    groups = defaultdict(list)
    resolutions = {}
    invalid_kernel_events = 0
    annotations = []
    categories = Counter()
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        categories[str(event.get("cat", "<none>"))] += 1
        if is_kernel(event):
            interval = valid_interval(event)
            if interval is None:
                invalid_kernel_events += 1
                continue
            device, resolution = kernel_device(event)
            groups[device].append((event, interval))
            resolutions[device] = resolution
        if event.get("ph") == "X" and (annotation := parse_annotation(str(event.get("name", "")))):
            interval = valid_interval(event)
            annotations.append({"event_index": index, "name": event["name"],
                                "category": event.get("cat"),
                                "pid": event.get("pid"), "tid": event.get("tid"),
                                "interval_us": interval, **annotation})
    annotation_categories = Counter(str(row["category"]) for row in annotations)
    mixed_annotation_categories = Counter(str(row["category"]) for row in annotations
                                          if row["mixed_context_generation_tokens"])
    cpu_annotations = [row for row in annotations if row["category"] == "user_annotation"]
    cpu_intervals = [row["interval_us"] for row in cpu_annotations if row["interval_us"] is not None]
    cpu_merged = union_intervals(cpu_intervals)
    devices = []
    for device, rows in sorted(groups.items()):
        devices.append({"device": device, "device_resolution": resolutions[device],
                        **summarize_device(rows, top_names)})
    return {
        "source": str(source), "metadata": metadata,
        "trace_event_count": len(events), "event_category_counts": dict(categories),
        "invalid_kernel_events_skipped": invalid_kernel_events,
        "devices": devices,
        "execute_annotation_events": annotations,
        "execute_annotation_event_count_by_category": dict(annotation_categories),
        "mixed_execute_annotation_event_count_by_category": dict(mixed_annotation_categories),
        "mixed_execute_annotation_event_count": sum(row["mixed_context_generation_tokens"] for row in annotations),
        "cpu_execute_annotation_scope_summary": {
            "event_count": len(cpu_annotations),
            "mixed_context_generation_token_scope_count": sum(row["mixed_context_generation_tokens"] for row in cpu_annotations),
            "first_ts_us": cpu_merged[0][0] if cpu_merged else None,
            "last_end_us": cpu_merged[-1][1] if cpu_merged else None,
            "scope_union_us_not_gpu_time": interval_length(cpu_intervals),
            "scope_span_us": cpu_merged[-1][1] - cpu_merged[0][0] if cpu_merged else None,
            "largest_scope_us": max((end - start for start, end in cpu_intervals), default=None),
            "interpretation": "CPU user_annotation execute scopes only; matching GPU annotations are separate views, not extra iterations; no native iteration IDs inferred",
        },
        "coverage": {
            "scope": "only events contained in this trace; no whole-workload coverage inferred",
            "timestamps_and_durations": "PyTorch Chrome schema microseconds; displayTimeUnit is viewer formatting",
            "cross_file_clocks_merged": False,
            "causal_critical_path_reconstructed": False,
            "annotation_event_count_is_not_assumed_global_iteration_count": True,
            "cpu_and_gpu_execute_annotations_are_not_added_as_independent_iterations": True,
            "kernel_intervals_exclude_memcpy_memset_and_cpu_work": True,
            "nccl_label_does_not_identify_collective_type_or_semantic_EP_phase": True,
        },
    }


def analyze_trace(path, top_names=30):
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return analyze_trace_payload(json.load(handle), str(path), top_names)


def parse_iteration_logs(text, source="<memory>"):
    rows = []
    candidates_without_match = []
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = ANSI_RE.sub("", raw_line)
        match = ITERATION_RE.search(line)
        if not match:
            if "Iteration(" in line and len(candidates_without_match) < 10:
                candidates_without_match.append({"line_number": line_number, "text": line[:1000]})
            continue
        values = match.groupdict()
        row = {key: int(values[key]) for key in (
            "iteration", "context_requests", "context_tokens", "generation_requests", "generation_tokens")}
        row["elapsed_ms"] = float(values["elapsed_ms"])
        row["dummy"] = bool(values["dummy"])
        engine = ENGINE_RE.search(line[:match.start()])
        row["engine_index"] = int(engine.group(1)) if engine else None
        row["line_number"] = line_number
        row["source"] = str(source)
        row["mixed_context_generation_tokens"] = (
            not row["dummy"] and row["context_tokens"] > 0 and row["generation_tokens"] > 0
        )
        if kv := KV_RE.search(line):
            row.update(kv_device=kv["device"], kv_usage_percent=float(kv["percent"]))
        rows.append(row)
    buckets = defaultdict(list)
    for row in rows:
        buckets[str(row["engine_index"]) if row["engine_index"] is not None else "unresolved"].append(row)
    engine_summary = {}
    for engine, selected in buckets.items():
        real = [row for row in selected if not row["dummy"]]
        identities = Counter(row["iteration"] for row in selected)
        engine_summary[engine] = {
            "iteration_record_count": len(selected), "non_dummy_record_count": len(real),
            "dummy_record_count": len(selected) - len(real),
            "iteration_index_min": min(identities), "iteration_index_max": max(identities),
            "duplicate_iteration_index_record_count": sum(value - 1 for value in identities.values()),
            "mixed_same_iteration_record_count": sum(row["mixed_context_generation_tokens"] for row in real),
            "context_only_record_count": sum(row["context_tokens"] > 0 and row["generation_tokens"] == 0 for row in real),
            "generation_only_record_count": sum(row["context_tokens"] == 0 and row["generation_tokens"] > 0 for row in real),
            "elapsed_ms_sum_not_gpu_time_or_critical_path": sum(row["elapsed_ms"] for row in real),
            "recorded_context_tokens_sum": sum(row["context_tokens"] for row in real),
            "recorded_generation_tokens_sum": sum(row["generation_tokens"] for row in real),
        }
    return {"source": str(source), "parsed_iteration_record_count": len(rows),
            "by_engine": engine_summary, "records": rows,
            "unparsed_iteration_line_examples": candidates_without_match,
            "coverage": "logged iterations only; log records are not automatically correlated to profiler window; duplicates are reported, not silently dropped",
            "mixed_definition": "context_tokens>0 AND generation_tokens>0 in the SAME non-dummy iteration record"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", nargs="+", action="extend", default=[], help=".json or .json.gz Chrome files")
    parser.add_argument("--log", action="append", default=[], help="vLLM server log; repeat for multiple files")
    parser.add_argument("--top-names", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True, help="New output JSON; never overwrites")
    args = parser.parse_args()
    if not args.trace and not args.log:
        parser.error("provide --trace and/or --log")
    result = {"analysis_version": 2, "traces": [analyze_trace(path, args.top_names) for path in args.trace],
              "logs": [parse_iteration_logs(Path(path).read_text(errors="replace"), path) for path in args.log],
              "interpretation_limits": [
                  "Observed interval unions are not causal critical paths or critical-path fractions.",
                  "No unknown kernel is assigned to Attention/MoE; NCCL names alone don't identify EP traffic.",
                  "A bounded profile does not cover all requests or all load phases unless independently demonstrated.",
                  "No cross-rank/file clock alignment or endpoint latency attribution is attempted.",
              ]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"out": str(args.out), "trace_files": len(result["traces"]),
                      "log_files": len(result["logs"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
