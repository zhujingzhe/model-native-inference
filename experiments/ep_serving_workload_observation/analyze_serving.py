#!/usr/bin/env python3
"""CPU-only request and native Prometheus analysis; never infer token ITL.

Success-conditioned latency is reported alongside failures and incomplete work.
No text/prompt contents are copied to the analysis output. Prometheus counters
are differenced only between snapshots for the same phase, repeat, and labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def quantile(values: list[float], p: float) -> float | None:
    """Linear interpolation at p*(n-1); repeats/tokens are not sample units."""
    if not values:
        return None
    ordered = sorted(values)
    index = p * (len(ordered) - 1)
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def distribution(values: list[float | None]) -> dict[str, Any]:
    valid = [v for v in values if v is not None and math.isfinite(v)]
    return {"n": len(valid), "p50": quantile(valid, .5), "p95": quantile(valid, .95),
            "min": min(valid) if valid else None, "max": max(valid) if valid else None,
            "mean": sum(valid) / len(valid) if valid else None}


def group_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("phase", "unspecified")), str(row.get("repeat", "unspecified"))


def classify(row: dict[str, Any]) -> tuple[str, str]:
    error = row.get("error")
    status = row.get("status")
    if error:
        # Preserve the error category, not unbounded potentially sensitive text.
        category = row.get("error_type") or (error.get("type") if isinstance(error, dict) else None)
        if not category and isinstance(error, str) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*:', error):
            category = error.split(":", 1)[0]
        return "failed", str(category or "error_present")
    if isinstance(status, int) and not isinstance(status, bool) and status >= 400:
        return "failed", f"http_{status}"
    if isinstance(status, str) and status.lower() in {"failed", "error", "timeout", "timed_out", "cancelled", "canceled", "aborted"}:
        return "failed", status.lower()
    sent, finished, elapsed = (number(row.get(key)) for key in ("sent_s", "finished_s", "e2e_s"))
    if sent is None or finished is None or elapsed is None:
        return "incomplete", "missing_terminal_timing"
    if finished < sent or elapsed < 0:
        return "invalid", "negative_or_reversed_timing"
    if isinstance(status, str) and status.lower() in {"pending", "running", "queued", "started"}:
        return "incomplete", f"status_{status.lower()}"
    if isinstance(status, str) and status.lower() not in {"ok", "success", "succeeded", "complete", "completed", "done", "200"}:
        return "invalid", "unrecognized_terminal_status"
    if isinstance(status, int) and not (200 <= status < 300):
        return "invalid", "unrecognized_http_status"
    if row.get("trace_shape_matches") is False:
        return "invalid", "trace_output_shape_mismatch"
    if row.get("token_ids_match_usage") is False:
        return "invalid", "token_ids_usage_mismatch"
    return "success", "terminal_without_error" if status is not None else "inferred_from_terminal_timing"


def output_tokens(row: dict[str, Any]) -> int | None:
    value = row.get("num_tokens")
    if value is None and isinstance(row.get("usage"), dict):
        value = row["usage"].get("completion_tokens")
    valid = number(value)
    return int(valid) if valid is not None and valid >= 0 and valid.is_integer() else None


def event_stats(row: dict[str, Any]) -> tuple[list[float], list[int], int]:
    """Only token-bearing SSE events; a multi-token event is NOT multiple ITLs."""
    times, token_counts, invalid = [], [], 0
    for event in row.get("events", []) or []:
        if not isinstance(event, dict):
            invalid += 1
            continue
        ids, text = event.get("token_ids"), event.get("text")
        if not ids and not text:
            continue
        timestamp = number(event.get("t_s"))
        if timestamp is None:
            invalid += 1
            continue
        times.append(timestamp)
        if isinstance(ids, list):
            token_counts.append(len(ids))
    gaps = []
    for previous, current in zip(times, times[1:]):
        if current < previous:
            invalid += 1
        else:
            gaps.append(current - previous)
    return gaps, token_counts, invalid


def summarize_requests(rows: list[dict[str, Any]], event_gap_threshold_s: float = .25,
                       phase_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    classes = [classify(row) for row in rows]
    successful = [row for row, (kind, _) in zip(rows, classes) if kind == "success"]
    sent_values = [v for row in rows if (v := number(row.get("sent_s"))) is not None]
    terminal_values = [v for row in rows if (v := number(row.get("finished_s"))) is not None]
    # sent_s/finished_s are phase-relative and must never be pooled as a shared
    # timeline across repeats. Per-phase metadata includes the full drain.
    window = number((phase_metadata or {}).get("wall_s"))
    window_basis = "completion_phase_wall_s"
    if window is None:
        window = max(terminal_values) - min(sent_values) if sent_values and terminal_values else None
        window_basis = "observed_first_send_to_last_terminal"
    if window is not None and window <= 0:
        window = None
    all_tokens = [output_tokens(row) for row in rows]
    success_tokens = [output_tokens(row) for row in successful]
    drift = []
    for row in rows:
        sent, planned = number(row.get("sent_s")), number(row.get("planned_s"))
        if sent is not None and planned is not None:
            drift.append(sent - planned)
    gaps, per_event, bad_events = [], [], 0
    for row in rows:
        g, count, bad = event_stats(row)
        gaps.extend(g)
        per_event.extend(count)
        bad_events += bad
    inflight_events = []
    for row in rows:
        sent, finished = number(row.get("sent_s")), number(row.get("finished_s"))
        if sent is not None:
            inflight_events.append((sent, 1))
            if finished is not None and finished >= sent:
                inflight_events.append((finished, -1))
    current = peak = 0
    for _, change in sorted(inflight_events, key=lambda item: (item[0], -item[1])):
        current += change
        peak = max(peak, current)
    expected = (phase_metadata or {}).get("n")
    missing_planned = max(0, expected - len(rows)) if isinstance(expected, int) else 0
    incomplete_n = sum(kind == "incomplete" for kind, _ in classes) + missing_planned
    rate_window = window if not incomplete_n else None
    completion_reasons = Counter(str(row.get("finish_reason", "missing")) for row in rows)
    token_total, successful_token_total = sum(x or 0 for x in all_tokens), sum(x or 0 for x in success_tokens)
    result = {
        "n_observed_requests": len(rows),
        "request_outcomes": dict(Counter(kind for kind, _ in classes)),
        "outcome_reasons": dict(Counter(f"{kind}:{reason}" for kind, reason in classes)),
        "non_success_fraction": sum(kind != "success" for kind, _ in classes) / len(rows) if rows else None,
        "latency_scope": "success-conditioned latency; failures/incomplete separately retained, not treated as zero latency",
        "http_status_counts": dict(Counter(str(row.get("status")) for row in rows)),
        "ttft_basis_counts": dict(Counter(str(row.get("ttft_basis", "unspecified")) for row in rows)),
        "success_ttft_s": distribution([number(row.get("ttft_s")) for row in successful]),
        "success_e2e_s": distribution([number(row.get("e2e_s")) for row in successful]),
        "all_terminal_e2e_s": distribution([number(row.get("e2e_s")) for row in rows]),
        "send_drift_s": distribution(drift),
        "send_drift_negative_n": sum(value < 0 for value in drift),
        "observed_window_s": window,
        "observed_window_basis": window_basis,
        "throughput_window_warning": "censored/incomplete requests exist; completed-request throughput is not sustainable capacity" if incomplete_n else "finite drain-inclusive observation window; not a capacity estimate",
        "successful_requests_per_s": len(successful) / rate_window if rate_window else None,
        "successful_output_tokens_per_s": successful_token_total / rate_window if rate_window else None,
        "all_observed_output_tokens_per_s": token_total / rate_window if rate_window else None,
        "throughput_not_reported_for_missing_or_incomplete_work": bool(incomplete_n),
        "successful_output_tokens": successful_token_total,
        "all_observed_output_tokens": token_total,
        "requests_missing_token_count": sum(value is None for value in all_tokens),
        "peak_client_inflight": peak,
        "recorded_inflight_at_send_max": max((number(row.get("inflight_at_send")) or 0 for row in rows), default=0),
        "finish_reasons_all_requests": dict(completion_reasons),
        "natural_eos_policy_requests_n": sum(row.get("ignore_eos") is False for row in rows),
        "natural_eos_policy_length_terminated_n": sum(row.get("ignore_eos") is False and row.get("finish_reason") == "length" for row in rows),
        "intentional_fixed_length_requests_n": sum(row.get("ignore_eos") is True for row in rows),
        "trace_output_shape_mismatch_n": sum(row.get("trace_shape_matches") is False for row in rows),
        "token_ids_usage_mismatch_n": sum(row.get("token_ids_match_usage") is False for row in rows),
        "sse_event_gap_s_descriptive_only": distribution(gaps),
        "sse_event_token_count": distribution([float(x) for x in per_event]),
        "sse_events_with_multiple_token_ids": sum(x > 1 for x in per_event),
        "sse_invalid_or_reversed_events": bad_events,
        "sse_gap_diagnostic_threshold_s": event_gap_threshold_s,
        "sse_gap_above_diagnostic_threshold_n": sum(value > event_gap_threshold_s for value in gaps),
        "sse_warning": "event intervals are not per-token ITL; token IDs in one event share one observation timestamp",
    }
    delivery, post_first_e2e = [], []
    for row in successful:
        elapsed, first = number(row.get("e2e_s")), number(row.get("ttft_s"))
        if elapsed is not None and first is not None and 0 <= first <= elapsed:
            post_first_e2e.append(elapsed - first)
        value = number(row.get("d_delivery_s"))
        if value is None:
            last = number(row.get("last_token_s"))
            value = last - first if last is not None and first is not None else None
        if value is not None and value >= 0:
            delivery.append(value)
    result["success_first_to_last_sse_token_delivery_s_not_gpu_decode_time"] = distribution(delivery)
    result["success_first_token_to_request_end_s"] = distribution(post_first_e2e)
    if phase_metadata:
        result["expected_requests_in_phase"] = expected
        result["missing_phase_request_records"] = max(0, expected - len(rows)) if isinstance(expected, int) else None
        result["planned_last_s"] = phase_metadata.get("planned_last_s")
        result["phase_recorded_failures"] = phase_metadata.get("failures")
        if isinstance(expected, int):
            missing = max(0, expected - len(rows))
            result["planned_completion_coverage"] = len(rows) / expected if expected else None
            result["not_successful_or_unobserved_fraction_of_planned"] = (sum(kind != "success" for kind, _ in classes) + missing) / expected if expected else None
            result["missing_record_interpretation"] = "not distinguishable: unsent, in-flight at termination, or lost record; not automatically counted as failed or successful"
        planned_ids = phase_metadata.get("planned_source_ids")
        if planned_ids is not None:
            observed_ids = {str(row.get("source_id")) for row in rows}
            result["planned_source_ids_without_terminal_records"] = [source for source in planned_ids if source not in observed_ids]
    return result


SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{((?:[^"}]|"(?:\\.|[^"\\])*")*)\})?\s+([^\s]+)(?:\s+[^\s]+)?$')
LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*("(?:\\.|[^"\\])*")\s*(?:,|$)')


def parse_prometheus(text: str) -> dict[str, Any]:
    types, samples, errors = {}, {}, []
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# TYPE "):
            parts = line.split()
            if len(parts) == 4:
                types[parts[2]] = parts[3]
            continue
        if line.startswith("#"):
            continue
        match = SAMPLE.match(line)
        if not match:
            errors.append({"line": line_number, "reason": "unparsed_sample"})
            continue
        name, label_text, value_text = match.groups()
        labels, cursor = [], 0
        label_text = label_text or ""
        while cursor < len(label_text):
            label = LABEL.match(label_text, cursor)
            if not label:
                errors.append({"line": line_number, "reason": "unparsed_labels"})
                break
            labels.append((label.group(1), json.loads(label.group(2))))
            cursor = label.end()
        else:
            try:
                value = float(value_text)
            except ValueError:
                value = float("nan")
            if not math.isfinite(value):
                errors.append({"line": line_number, "reason": "nonfinite_sample"})
                continue
            key = (name, tuple(sorted(labels)))
            if key in samples:
                errors.append({"line": line_number, "reason": "duplicate_sample"})
            samples[key] = value
    return {"types": types, "samples": samples, "errors": errors}


def sample_type(name: str, types: dict[str, str]) -> str:
    if name in types:
        return types[name]
    for suffix in ("_bucket", "_sum", "_count", "_created", "_total"):
        if name.endswith(suffix) and name[:-len(suffix)] in types:
            return types[name[:-len(suffix)]]
    return "untyped"


def prometheus_difference(before_text: str, after_text: str) -> dict[str, Any]:
    before, after = parse_prometheus(before_text), parse_prometheus(after_text)
    types = {**before["types"], **after["types"]}
    deltas, gauges, resets, unmatched = [], [], [], []
    for key in sorted(set(before["samples"]) | set(after["samples"])):
        name, labels = key
        item = {"name": name, "labels": dict(labels), "type": sample_type(name, types)}
        if key not in before["samples"] or key not in after["samples"]:
            unmatched.append({**item, "missing": "before" if key not in before["samples"] else "after"})
            continue
        old, new = before["samples"][key], after["samples"][key]
        item.update(before=old, after=new)
        # Creation timestamps are gauges even within a counter family.
        monotonic = ((item["type"] == "counter" and not name.endswith("_created")) or
                     (item["type"] in {"histogram", "summary"} and name.endswith(("_bucket", "_sum", "_count"))))
        if monotonic and new < old:
            resets.append(item)
        elif monotonic:
            deltas.append({**item, "delta": new - old})
        else:
            gauges.append({**item, "difference_not_integral": new - old})
    by_key = {(item["name"], tuple(sorted(item["labels"].items()))): item["delta"] for item in deltas}
    histogram_means = []
    for (name, labels), value in by_key.items():
        if name.endswith("_sum"):
            count = by_key.get((name[:-4] + "_count", labels))
            if count is not None:
                histogram_means.append({"name": name[:-4], "labels": dict(labels),
                    "count_delta": count, "sum_delta": value, "mean": value / count if count > 0 else None})
    return {"monotonic_deltas": deltas, "gauge_endpoints": gauges,
        "counter_resets_delta_invalid": resets, "unmatched_samples": unmatched,
        "histogram_or_summary_means_from_deltas": histogram_means,
        "parse_errors_before": before["errors"], "parse_errors_after": after["errors"],
        "warning": "phase-window native metrics are not per-request attribution; histogram means are not critical-path decomposition"}


def metric_time(row: dict[str, Any]) -> float | None:
    return number(row.get("unix")) if row.get("unix") is not None else number(row.get("t_s"))


def analyze_metrics(metric_rows: list[dict[str, Any]],
                    metadata: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    valid = [row for row in metric_rows if isinstance(row.get("text"), str) and not row.get("error") and row.get("status", 200) == 200]
    keys = set(metadata) | {group_key(row) for row in valid if row.get("phase") is not None and row.get("phase") != "warmup"}
    differences = []
    for key in sorted(keys):
        meta = metadata.get(key, {})
        tagged = [row for row in valid if group_key(row) == key]
        start = [row for row in tagged if row.get("boundary") == "start"]
        end = [row for row in tagged if row.get("boundary") == "end"]
        basis = "explicit_phase_boundary_snapshots"
        if start and end:
            first, last = start[0], end[-1]
        elif number(meta.get("started_unix")) is not None and number(meta.get("ended_unix")) is not None:
            left = [row for row in valid if metric_time(row) is not None and metric_time(row) <= meta["started_unix"]]
            right = [row for row in valid if metric_time(row) is not None and metric_time(row) >= meta["ended_unix"]]
            if left and right:
                first, last = max(left, key=metric_time), min(right, key=metric_time)
                basis = "periodic_snapshots_bracketing_phase_includes_neighbor_time"
            else:
                differences.append({"phase": key[0], "repeat": key[1], "error": "no_complete_metric_phase_bracket"})
                continue
        elif len(tagged) >= 2:
            ordered = sorted(enumerate(tagged), key=lambda pair: metric_time(pair[1]) if metric_time(pair[1]) is not None else pair[0])
            first, last = ordered[0][1], ordered[-1][1]
            basis = "tagged_first_last_no_phase_boundary_guarantee"
        else:
            differences.append({"phase": key[0], "repeat": key[1], "error": "fewer_than_two_text_snapshots", "snapshots": len(tagged)})
            continue
        first_time, last_time = metric_time(first), metric_time(last)
        result = {"phase": key[0], "repeat": key[1], "snapshots": len(tagged), "snapshot_selection": basis,
            "first_snapshot_unix": first_time, "last_snapshot_unix": last_time,
            "snapshot_window_s": last_time - first_time if first_time is not None and last_time is not None else None,
            "engine_refresh_warning": "explicit endpoint reads can still lag native engine metric refresh; counters are window observations, not exact request attribution",
            **prometheus_difference(first["text"], last["text"])}
        if number(meta.get("started_unix")) is not None and first_time is not None:
            result["start_snapshot_before_phase_s"] = meta["started_unix"] - first_time
        if number(meta.get("ended_unix")) is not None and last_time is not None:
            result["end_snapshot_after_phase_s"] = last_time - meta["ended_unix"]
        series = defaultdict(list)
        lower, upper = number(meta.get("started_unix")), number(meta.get("ended_unix"))
        for row in valid:
            timestamp = metric_time(row)
            if timestamp is None or lower is None or upper is None or not lower <= timestamp <= upper:
                continue
            parsed = parse_prometheus(row["text"])
            for (name, labels), value in parsed["samples"].items():
                if sample_type(name, parsed["types"]) == "gauge" and any(term in name for term in ("num_requests_running", "num_requests_waiting", "kv_cache_usage", "gpu_cache_usage", "cpu_cache_usage", "eplb", "balancedness")):
                    series[(name, labels)].append({"unix": timestamp, "value": value})
        result["periodic_gauge_observations"] = [{"name": name, "labels": dict(labels),
            "samples": values, "distribution_not_time_weighted": distribution([item["value"] for item in values])}
            for (name, labels), values in sorted(series.items())]
        differences.append(result)
    return differences


def analyze(rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]] | None = None,
            expected_count: int | None = None, event_gap_threshold_s: float = .25,
            completion: dict[str, Any] | None = None) -> dict[str, Any]:
    original_count = len(rows)
    warmup = [row for row in rows if row.get("phase") == "warmup"]
    rows = [row for row in rows if row.get("phase") != "warmup"]
    metadata = {(str(phase["name"]), str(phase.get("repeat", "unspecified"))): phase
                for phase in (completion or {}).get("phases", [])}
    if expected_count is None and metadata:
        expected_count = sum(phase.get("n", 0) for phase in metadata.values())
    grouped = defaultdict(list)
    phases = defaultdict(list)
    for row in rows:
        grouped[group_key(row)].append(row)
        phases[group_key(row)[0]].append(row)
    for key in metadata:
        grouped.setdefault(key, [])
        phases.setdefault(key[0], [])
    per_repeat = [{"phase": key[0], "repeat": key[1], **summarize_requests(value, event_gap_threshold_s, metadata.get(key))} for key, value in sorted(grouped.items())]
    pooled = []
    for phase, values in sorted(phases.items()):
        summary = {"phase": phase, **summarize_requests(values, event_gap_threshold_s)}
        groups = [item for item in per_repeat if item["phase"] == phase]
        window = sum(item["observed_window_s"] or 0 for item in groups)
        rate_window = window if not any(item["throughput_not_reported_for_missing_or_incomplete_work"] for item in groups) else None
        summary.update(observed_window_s=window or None, observed_window_basis="sum_of_separate_repeat_drain_windows",
            successful_requests_per_s=sum(item["request_outcomes"].get("success", 0) for item in groups) / rate_window if rate_window else None,
            successful_output_tokens_per_s=summary["successful_output_tokens"] / rate_window if rate_window else None,
            all_observed_output_tokens_per_s=summary["all_observed_output_tokens"] / rate_window if rate_window else None,
            throughput_not_reported_for_missing_or_incomplete_work=rate_window is None,
            peak_client_inflight=max((item["peak_client_inflight"] for item in groups), default=0))
        pooled.append(summary)
    report: dict[str, Any] = {
        "schema": "ep_serving_observation_analysis_v1",
        "request_record_count_including_warmup": original_count,
        "formal_request_record_count": len(rows), "warmup_request_record_count": len(warmup),
        "warmup_summary_excluded_from_formal": summarize_requests(warmup) if warmup else None,
        "expected_request_count_excluding_warmup": expected_count,
        "client_completion_status": (completion or {}).get("status"),
        "client_mode": (completion or {}).get("mode"),
        "variant": (completion or {}).get("variant"),
        "missing_expected_request_records": max(0, expected_count - len(rows)) if expected_count is not None else None,
        "expected_count_warning": "request record denominator checked" if expected_count is not None else "only observed records known; use --expected-count to expose missing request records",
        "repeat_warning": "repeat groups reported separately; pooled descriptive quantiles are not independent-sample inference or paired speedups",
        "by_phase_repeat": per_repeat,
        "by_phase_pooled_descriptive": pooled,
    }
    # Stable source IDs allow a descriptive, within-source median over repeats.
    # This is intentionally not a CI or causal method comparison.
    paired = []
    for phase, values in sorted(phases.items()):
        sources = defaultdict(list)
        for row in values:
            if row.get("source_id") is not None:
                sources[str(row["source_id"])].append(row)
        ttft, elapsed, missing_success = [], [], 0
        for group in sources.values():
            if any(classify(row)[0] != "success" for row in group):
                missing_success += 1
                continue
            ttft.append(quantile([x for row in group if (x := number(row.get("ttft_s"))) is not None], .5))
            elapsed.append(quantile([x for row in group if (x := number(row.get("e2e_s"))) is not None], .5))
        paired.append({"phase": phase, "source_ids_n": len(sources),
            "observed_repeat_record_count_per_source": dict(Counter(str(len(value)) for value in sources.values())),
            "sources_with_non_success_excluded_from_conditional_latency": missing_success,
            "source_median_ttft_s_success_conditioned": distribution(ttft),
            "source_median_e2e_s_success_conditioned": distribution(elapsed)})
    report["by_phase_source_median_descriptive"] = paired
    report["native_metrics_first_last_by_phase_repeat"] = analyze_metrics(metric_rows or [], metadata)
    report["metric_snapshot_errors_n"] = sum(bool(row.get("error")) or row.get("status", 200) != 200 for row in metric_rows or [])
    return report


def load_completion_and_plans(directory: Path, completion_path: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Plans exist only for reached phases; absent future stages are not 0 failures."""
    completion: dict[str, Any] = {}
    if completion_path is None:
        completion_path = next((directory / name for name in ("completion.json", "progress.json", "manifest.json") if (directory / name).exists()), None)
    if completion_path is not None:
        completion = json.loads(completion_path.read_text())
    completion = {**completion, "phases": [dict(phase) for phase in completion.get("phases", [])]}
    completion["completion_metadata_source"] = str(completion_path) if completion_path else None
    completion["terminal_completion_file_present"] = (directory / "completion.json").exists()
    known = {(str(phase["name"]), str(phase.get("repeat", "unspecified"))): phase for phase in completion["phases"]}
    errors = []
    for path in sorted(directory.glob("plan_*_r*.json")):
        match = re.fullmatch(r"plan_(.+)_r(\d+)\.json", path.name)
        if match is None:
            continue
        try:
            plan = json.loads(path.read_text())
            if not isinstance(plan, list) or not all(isinstance(row, dict) for row in plan):
                raise ValueError("plan is not an object list")
        except (ValueError, json.JSONDecodeError) as error:
            errors.append({"file": str(path), "error_type": type(error).__name__})
            continue
        key = (match.group(1), match.group(2))
        if key not in known:
            phase = {"name": key[0], "repeat": int(key[1]), "n": len(plan), "phase_completion_unconfirmed": True}
            completion["phases"].append(phase)
            known[key] = phase
        phase = known[key]
        if phase.get("n") != len(plan):
            errors.append({"file": str(path), "error_type": "plan_metadata_count_mismatch"})
        phase["n"] = len(plan)
        phase["planned_source_ids"] = [str(row["source_id"]) for row in plan]
        phase["plan_file"] = str(path)
        if plan:
            phase.setdefault("planned_last_s", plan[-1].get("arrival_s"))
    return completion, errors


def request_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row.get("phase")), str(row.get("repeat")), str(row.get("source_id"))


def full_output_ids(row: dict[str, Any]) -> list[int] | None:
    values = []
    for event in row.get("events", []) or []:
        if not isinstance(event, dict):
            return None
        ids = event.get("token_ids")
        if ids is not None:
            if not isinstance(ids, list) or not all(isinstance(value, int) and not isinstance(value, bool) for value in ids):
                return None
            values.extend(ids)
    count = output_tokens(row)
    if count is None or count != len(values):
        return None
    # Empty IDs plus a text fallback are not proof of empty model output.
    if not values and any(event.get("text") for event in row.get("events", []) or []):
        return None
    return values


def trace_violations(row: dict[str, Any]) -> list[str]:
    issues = []
    if row.get("ignore_eos") is True:
        target = row.get("max_tokens")
        if output_tokens(row) != target:
            issues.append("num_tokens_not_requested_max_tokens")
        usage = row.get("usage_completion_tokens")
        if usage is None and isinstance(row.get("usage"), dict):
            usage = row["usage"].get("completion_tokens")
        if usage is not None and usage != target:
            issues.append("usage_not_requested_max_tokens")
        if row.get("trace_shape_matches") is False:
            issues.append("client_trace_shape_mismatch_flag")
    if row.get("token_ids_match_usage") is False:
        issues.append("client_token_ids_usage_mismatch_flag")
    return issues


def compare_requests(left_rows: list[dict[str, Any]], right_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pair exact request IDs; never call differing natural-EOS work speedup."""
    maps, duplicates = [], []
    for rows in (left_rows, right_rows):
        index = {}
        repeated = []
        for row in rows:
            if row.get("phase") == "warmup":
                continue
            key = request_key(row)
            if key in index:
                repeated.append(key)
            index[key] = row
        maps.append(index)
        duplicates.append(repeated)
    left, right = maps
    common = sorted(set(left) & set(right))
    phase_records = defaultdict(list)
    disagreements, violations = [], []
    for side, index in (("left", left), ("right", right)):
        for key, row in sorted(index.items()):
            issues = trace_violations(row)
            if issues:
                violations.append({"phase": key[0], "repeat": key[1], "source_id": key[2], "side": side, "issues": issues})
    for key in common:
        a, b = left[key], right[key]
        a_ids, b_ids = full_output_ids(a), full_output_ids(b)
        known = a_ids is not None and b_ids is not None
        exact = (a_ids == b_ids) if known else None
        both_success = classify(a)[0] == classify(b)[0] == "success"
        a_tokens, b_tokens = output_tokens(a), output_tokens(b)
        differences = b_tokens - a_tokens if a_tokens is not None and b_tokens is not None else None
        phase_records[key[0]].append({"key": key, "both_success": both_success,
            "known_ids": known, "exact": exact, "token_difference": differences,
            "left": a, "right": b})
        if exact is False or differences not in (None, 0):
            disagreements.append({"phase": key[0], "repeat": key[1], "source_id": key[2],
                "token_ids_exact": exact, "left_tokens": a_tokens, "right_tokens": b_tokens,
                "left_finish_reason": a.get("finish_reason"), "right_finish_reason": b.get("finish_reason"),
                "natural_eos_policy": a.get("ignore_eos") is False or b.get("ignore_eos") is False,
                "left_output_ids_sha256": hashlib.sha256(json.dumps(a_ids).encode()).hexdigest() if a_ids is not None else None,
                "right_output_ids_sha256": hashlib.sha256(json.dumps(b_ids).encode()).hexdigest() if b_ids is not None else None})
    phases = []
    for phase, records in sorted(phase_records.items()):
        successful_known = [row for row in records if row["both_success"] and row["known_ids"]]
        exact_records = [row for row in successful_known if row["exact"]]
        sources = defaultdict(list)
        for row in exact_records:
            sources[row["key"][2]].append(row)
        ratios = {}
        for field in ("ttft_s", "e2e_s", "d_delivery_s"):
            per_source = []
            for source_rows in sources.values():
                values = []
                for row in source_rows:
                    a, b = number(row["left"].get(field)), number(row["right"].get(field))
                    if a is not None and b is not None and a >= 0 and b > 0:
                        values.append(a / b)
                if values:
                    per_source.append(quantile(values, .5))
            ratios[field] = distribution(per_source)
        phases.append({"phase": phase, "paired_keys_n": len(records),
            "both_success_n": sum(row["both_success"] for row in records),
            "both_success_complete_ids_n": len(successful_known),
            "exact_output_success_pairs_n": len(exact_records),
            "token_ids_exact_fraction_among_success_known": len(exact_records) / len(successful_known) if successful_known else None,
            "right_minus_left_output_tokens": distribution([row["token_difference"] for row in records]),
            "different_output_length_pairs_n": sum(row["token_difference"] not in (None, 0) for row in records),
            "source_median_left_over_right_latency_ratios_exact_output_only_descriptive": ratios})
    return {"pair_key": ["phase", "repeat", "source_id"], "left_formal_records": len(left), "right_formal_records": len(right),
        "common_keys_n": len(common), "left_only_keys": sorted(set(left) - set(right)), "right_only_keys": sorted(set(right) - set(left)),
        "duplicate_keys_left": duplicates[0], "duplicate_keys_right": duplicates[1],
        "by_phase": phases, "output_disagreements": disagreements, "trace_or_usage_violations": violations,
        "timing_warning": "exact-output subsets are conditional and may be selection-biased; descriptive paired ratios are not full-workload speedup or independent-sample inference. Different natural-EOS output lengths are different work."}


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    values, errors = [], []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("record is not an object")
            values.append(value)
        except (ValueError, json.JSONDecodeError) as error:
            errors.append({"line": line_number, "error_type": type(error).__name__})
    return values, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--completion", type=Path,
                        help="client completion.json or progress.json; provides phase windows and expected counts")
    parser.add_argument("--compare-requests", type=Path,
                        help="optional second variant requests JSONL; paired by phase/repeat/source_id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--event-gap-threshold-s", type=float, default=.25)
    args = parser.parse_args()
    rows, request_errors = load_jsonl(args.requests)
    metrics, metric_errors = load_jsonl(args.metrics) if args.metrics else ([], [])
    completion, plan_errors = load_completion_and_plans(args.requests.parent, args.completion)
    report = analyze(rows, metrics, args.expected_count, args.event_gap_threshold_s, completion)
    report["input_files"] = {"requests": str(args.requests.resolve()), "metrics": str(args.metrics.resolve()) if args.metrics else None,
                             "completion": str(args.completion.resolve()) if args.completion else None}
    report["malformed_request_lines"] = request_errors
    report["malformed_metric_lines"] = metric_errors
    report["plan_errors"] = plan_errors
    report["terminal_completion_file_present"] = completion.get("terminal_completion_file_present")
    report["completion_metadata_source"] = completion.get("completion_metadata_source")
    if args.compare_requests:
        compare_rows, compare_errors = load_jsonl(args.compare_requests)
        report["paired_comparison"] = compare_requests(rows, compare_rows)
        report["comparison_input_file"] = str(args.compare_requests.resolve())
        report["malformed_comparison_lines"] = compare_errors
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"requests": len(rows), "phase_repeat_groups": len(report["by_phase_repeat"]),
        "malformed_request_lines": len(request_errors), "output": str(args.output)}))


if __name__ == "__main__":
    main()
