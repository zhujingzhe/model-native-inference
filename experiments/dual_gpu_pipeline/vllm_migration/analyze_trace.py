"""Summarize CUPTI GPU stage annotations, not CPU enqueue durations."""

import argparse
import json
from pathlib import Path
import statistics


def distribution(values):
    values = sorted(values)
    return {"count": len(values), "mean_ms": statistics.mean(values) / 1000,
            "median_ms": statistics.median(values) / 1000,
            "p05_ms": values[int((len(values) - 1) * .05)] / 1000,
            "p95_ms": values[int((len(values) - 1) * .95)] / 1000}


def overlap(a, b):
    return max(0, min(a["ts"] + a["dur"], b["ts"] + b["dur"]) - max(a["ts"], b["ts"]))


def analyze(trace):
    events = trace["traceEvents"]
    cpu = sorted((e for e in events if e.get("cat") == "user_annotation"
                  and e["name"].startswith("migration/")), key=lambda e: e["ts"])
    gpu = [e for e in events if e.get("cat") == "gpu_user_annotation"
           and e["name"].startswith("migration/")]
    gpu_ids = {e["args"]["External id"]: e for e in gpu}
    assert len(gpu_ids) == len(gpu) == len(cpu)
    stages = {}
    for event in gpu:
        stages.setdefault(event["name"], []).append(event["dur"])
    rows = []
    for index, event in enumerate(cpu):
        if event["name"] != "migration/probe":
            continue
        back_cpu = next(e for e in reversed(cpu[:index]) if e["name"] == "migration/back")
        prefix_cpu = cpu[index + 1]
        assert prefix_cpu["name"] in ("migration/full", "migration/partial")
        back, probe, prefix = [gpu_ids[e["args"]["External id"]]
                               for e in (back_cpu, event, prefix_cpu)]
        assert back["pid"] == 0 and prefix["pid"] == probe["pid"] == 1
        # Between this speculative launch and the next back graph, a full
        # prefix means rejection; a resume means checkpoint acceptance.
        following = cpu[index + 2]
        assert following["name"] in ("migration/full", "migration/resume", "migration/back")
        branch = "reject" if following["name"] == "migration/full" else "accept"
        decision_gap = None
        if following["name"] in ("migration/full", "migration/resume"):
            next_front = gpu_ids[following["args"]["External id"]]
            decision_gap = next_front["ts"] - prefix["ts"] - prefix["dur"]
        rows.append({"back_gpu_start_us": back["ts"], "back_gpu_end_us": back["ts"] + back["dur"],
                     "probe_gpu_start_us": probe["ts"], "probe_gpu_end_us": probe["ts"] + probe["dur"],
                     "prefix_gpu_start_us": prefix["ts"], "prefix_gpu_end_us": prefix["ts"] + prefix["dur"],
                     "prefix_back_overlap_us": overlap(prefix, back),
                     "probe_back_overlap_us": overlap(probe, back),
                     "branch": branch, "front_idle_before_confirmed_work_us": decision_gap,
                     "prefix_beyond_back_us": max(0, prefix["ts"] + prefix["dur"] - back["ts"] - back["dur"])})
    if not rows:
        raise ValueError("no speculative CUDA stage pairs in trace")
    return {"timing_valid": False,
            "note": "instrumented GPU activity; back stage excludes native final logits/sampling; not a speedup measurement",
            "stage_gpu_durations": {name: distribution(values) for name, values in stages.items()},
            "speculative_attempts": len(rows),
            "attempts_with_true_cross_gpu_overlap": sum(r["prefix_back_overlap_us"] > 0 for r in rows),
            "prefix_back_overlap": distribution([r["prefix_back_overlap_us"] for r in rows]),
            "probe_back_overlap": distribution([r["probe_back_overlap_us"] for r in rows]),
            "prefix_beyond_back": distribution([r["prefix_beyond_back_us"] for r in rows]),
            "front_idle_before_confirmed_work": {
                branch: distribution(values) for branch in ("accept", "reject")
                if (values := [r["front_idle_before_confirmed_work_us"] for r in rows
                               if r["branch"] == branch and r["front_idle_before_confirmed_work_us"] is not None])},
            "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    report = {"trace": str(args.trace), **analyze(json.loads(args.trace.read_text()))}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
