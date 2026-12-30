"""Paired native-vLLM comparisons. Reject mismatched inputs and token outputs."""

import argparse
import json
from pathlib import Path
import random


def paired_speedup(baseline, candidate, *, bootstrap_samples=2000):
    if not baseline["completed"] or not candidate["completed"]:
        raise ValueError("both runs must be completed")
    if not baseline.get("timing_valid", True) or not candidate.get("timing_valid", True):
        raise ValueError("diagnostic timing cannot be used for a speedup claim")
    settings = ("model", "dtype", "kv_cache_dtype", "max_model_len",
                "enable_prefix_caching", "generation_config")
    if any(baseline["engine_args"][s] != candidate["engine_args"][s] for s in settings):
        raise ValueError("model/precision/context/cache/sampling settings differ")
    if baseline["versions"] != candidate["versions"]:
        raise ValueError("software versions differ")
    if baseline["split"] != candidate["split"]:
        raise ValueError("dataset splits differ")

    def index(report):
        rows = {}
        for row in report["records"]:
            key = (row["dataset"], row["source_id"], row["round"])
            if key in rows:
                raise ValueError("duplicate prompt/round")
            rows[key] = row
        return rows

    left, right = index(baseline), index(candidate)
    if left.keys() != right.keys() or not left:
        raise ValueError("prompt/round pairs differ or are empty")
    grouped = {}
    for key, a in left.items():
        b = right[key]
        if a["input_ids"] != b["input_ids"] or a["ids"] != b["ids"]:
            raise ValueError(f"input/output tokens differ: {key}")
        if a["decode_tokens"] != len(a["ids"]) - 1 or b["decode_tokens"] != a["decode_tokens"]:
            raise ValueError("D token count must be output count minus one")
        values = grouped.setdefault(key[:2], [0.0, 0.0, 0.0, 0.0])
        for i, value in enumerate((a["decode_seconds"], b["decode_seconds"],
                                   a["total_seconds"], b["total_seconds"])):
            values[i] += value
    result = {}
    for dataset in sorted({key[0] for key in grouped}) + ["all"]:
        values = [v for key, v in grouped.items() if dataset == "all" or key[0] == dataset]
        summed = [sum(v[i] for v in values) for i in range(4)]
        generator = random.Random(20260926)
        ratios = []
        for _ in range(bootstrap_samples):
            sample = generator.choices(values, k=len(values))
            ratios.append(sum(v[0] for v in sample) / sum(v[1] for v in sample))
        ratios.sort()
        result[dataset] = {
            "prompts": len(values), "decode_speedup": summed[0] / summed[1],
            "total_speedup": summed[2] / summed[3],
            "decode_prompt_bootstrap_95ci": (
                [ratios[int(len(ratios) * 0.025)], ratios[int(len(ratios) * 0.975)]]
                if ratios and len(values) > 1 else None),
            "exact_tokens": True,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; do not overwrite")
    report = {"baseline": str(args.baseline), "candidate": str(args.candidate),
              "comparison": paired_speedup(json.loads(args.baseline.read_text()),
                                           json.loads(args.candidate.read_text()))}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
