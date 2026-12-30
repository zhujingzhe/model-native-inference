"""Validation-only layer/checkpoint/gate search, followed by locked test runs."""

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import random
import statistics
import time

import torch
from transformers import AutoTokenizer

from benchmark_dual_gpu import check_equal, configure, gpu_snapshot, timed, timed_phases
from benchmark_early_predictor import predictor_timings
from cuda_graph_inference import CUDAGraphGreedyInference, EagerGreedyInference
from dual_gpu_graph_inference import DualGPUGraphInference
from dual_gpu_inference import MODEL_PATH, sync_devices
from early_predictor import load_predictor
from multidata_predictor import SEED, make_model
from train_early_predictor import save_json


def summarize(records, bootstraps=1000, *, decode=False):
    if decode:
        # Never infer D from old P+D totals or subtract separately averaged P.
        signatures = {}
        converted = []
        for record in records:
            phase = record["phase_timing"]
            if (record["tokens"] < 2 or phase["decode_tokens"] != record["tokens"] - 1
                    or phase["decode_seconds"] <= 0):
                raise ValueError("invalid decode duration or N-1 token count")
            signatures.setdefault(record["name"], []).append(
                (record["prompt_key"], record["round"], record["tokens"]))
            converted.append({**record, "seconds": phase["decode_seconds"],
                              "stats": phase["stats"], "exact_match": phase["exact_match"]})
        baseline = sorted(signatures["single_graph"])
        if any(sorted(rows) != baseline for rows in signatures.values()):
            raise ValueError("decode timing requires paired prompts, rounds and output lengths")
        records = converted
    names = list(dict.fromkeys(r["name"] for r in records))
    datasets = sorted({r["dataset"] for r in records})
    result = {"datasets": {}, "overall": {}}
    for group in datasets + ["all"]:
        subset = [r for r in records if group == "all" or r["dataset"] == group]
        base_time = sum(r["seconds"] for r in subset if r["name"] == "single_graph")
        rows = {}
        for name in names:
            rs = [r for r in subset if r["name"] == name]
            seconds = sum(r["seconds"] for r in rs)
            tokens = sum(r["tokens"] - int(decode) for r in rs)
            positions = sum(max(0, r["tokens"] - 2) for r in rs)
            hits = sum(r["stats"].get("hits", 0) for r in rs)
            attempts = sum(r["stats"].get("attempts", 0) for r in rs)
            per_prompt = {}
            base_prompt = {}
            for record in rs:
                per_prompt.setdefault(record["prompt_key"], []).append(record["seconds"])
            for record in subset:
                if record["name"] == "single_graph":
                    base_prompt.setdefault(record["prompt_key"], []).append(record["seconds"])
            keys = sorted(per_prompt)
            if set(keys) != set(base_prompt):
                raise ValueError("paired benchmark prompts differ")
            median_time = sum(statistics.median(v) for v in per_prompt.values())
            base_median_time = sum(statistics.median(v) for v in base_prompt.values())
            rows[name] = {"tok_s": tokens / seconds, "speedup": base_time / seconds,
                          "speedup_median": base_median_time / median_time,
                          "runs": len(rs), "unique_prompts": len(keys), "tokens": tokens,
                          "hits": hits, "attempts": attempts,
                          "hit_rate": hits / attempts if attempts else None,
                          "coverage": attempts / positions if positions else 0,
                          "effective_hit_rate": hits / positions if positions else 0,
                          "early_stops": sum(r["stats"].get("early_stops", 0) for r in rs),
                          "all_exact": all(r["exact_match"] for r in rs)}
            if decode:
                rows[name].update({"decode_seconds": seconds,
                                   "decode_ms_per_token": seconds * 1000 / tokens,
                                   "prefill_mean_ms": sum(r["phase_timing"]["prefill_seconds"] for r in rs) * 1000 / len(rs)})
            if bootstraps and name != "single_graph":
                # Resample complete prompts, keeping baseline/candidate paired.
                # Repeated timing rounds and correlated tokens are not samples.
                rng = random.Random(SEED)
                groups = [[k for k in keys if k.startswith(d + ":")] for d in datasets]
                samples = []
                for _ in range(bootstraps):
                    selected = [rng.choice(g) for g in groups if g for _ in g]
                    samples.append(sum(statistics.mean(base_prompt[k]) for k in selected) /
                                   sum(statistics.mean(per_prompt[k]) for k in selected))
                samples.sort()
                rows[name]["prompt_bootstrap_95ci"] = [samples[int(0.025 * bootstraps)], samples[int(0.975 * bootstraps)]]
        if group == "all":
            result["overall"] = rows
        else:
            result["datasets"][group] = rows
    for name, row in result["overall"].items():
        row["dataset_macro_speedup"] = statistics.mean(result["datasets"][d][name]["speedup"] for d in datasets)
    return result


def diagnostic_timing(runner, input_ids, count):
    """Separate instrumented prefill/decode wall timing, excluded from speedup."""
    calls = 0
    prefill = None
    is_dual = isinstance(runner, DualGPUGraphInference)
    attr = "_run_front" if is_dual else "replay"
    original = getattr(runner, attr)

    def wrapped(*args, **kwargs):
        nonlocal calls, prefill
        calls += 1
        if calls == (2 if is_dual else 1):
            sync_devices("cuda:0", "cuda:1")
            prefill = time.perf_counter() - start
        return original(*args, **kwargs)

    setattr(runner, attr, wrapped)
    sync_devices("cuda:0", "cuda:1")
    start = time.perf_counter()
    try:
        result = runner.generate_ids(input_ids, count)
        sync_devices("cuda:0", "cuda:1")
        total = time.perf_counter() - start
    finally:
        setattr(runner, attr, original)
    ids = result[0] if isinstance(result, tuple) else result
    return ids.cpu(), {"prefill_ms": (prefill if prefill is not None else total) * 1000,
                       "decode_ms_per_token": (total - prefill) * 1000 / (count - 1) if prefill is not None else None,
                       "total_seconds": total, "instrumented": True}


def execute_block(base, graph, tokenizer, records, cases, rounds, report, block, output,
                  diagnostics=False, measure_decode=False):
    inputs0 = [tokenizer(r["prompt"], return_tensors="pt").input_ids.to("cuda:0") for r in records]
    inputs1 = [ids.to("cuda:1") for ids in inputs0]
    references = [torch.tensor(r["ids"]) for r in records]
    # Captures warm all decode branches. Additionally run one full prompt per
    # dataset per case before timing; every subsequent round rotates order.
    warm_indices = list({r["dataset"]: i for i, r in reversed(list(enumerate(records)))}.values())
    all_cases = [("single_graph", graph, "off", 0.0, 0)] + cases
    for name, runner, mode, threshold, checkpoint in all_cases:
        if runner is not graph:
            configure(runner, mode, threshold, checkpoint)
        for idx in warm_indices:
            ids, _, _ = timed(runner, inputs0[idx] if runner is graph else inputs1[idx], len(references[idx]))
            check_equal(references[idx], ids, f"warm {name}")
    for rnd in range(rounds):
        order = all_cases[rnd % len(all_cases):] + all_cases[:rnd % len(all_cases)]
        if rnd % 2:
            order.reverse()
        for pidx, record in enumerate(records):
            for name, runner, mode, threshold, checkpoint in order:
                if runner is not graph:
                    configure(runner, mode, threshold, checkpoint)
                inputs = inputs0[pidx] if runner is graph else inputs1[pidx]
                modes = ["total", "phases"] if measure_decode else ["total"]
                if (rnd + pidx) % 2:
                    modes.reverse()
                phase_result = {}
                for measurement in modes:
                    if measurement == "total":
                        ids, seconds, stats = timed(runner, inputs, len(references[pidx]))
                    else:
                        ids, phases, phase_stats = timed_phases(runner, inputs, len(references[pidx]))
                        phase_result = {"phase_timing": {**phases, "stats": phase_stats, "exact_match": True}}
                    check_equal(references[pidx], ids, f"{block['phase']} {name} {measurement} {record['source_id']}")
                block["records"].append({"name": name, "round": rnd, "dataset": record["dataset"],
                                          "source_id": record["source_id"], "prompt_key": record["dataset"] + ":" + record["source_id"],
                                          "seconds": seconds, "tokens": len(references[pidx]), "stats": stats,
                                          "mode": mode, "threshold": threshold, "checkpoint": checkpoint,
                                          "exact_match": True, "ids": ids.tolist(), **phase_result})
            if (pidx + 1) % 4 == 0 or pidx + 1 == len(records):
                save_json(output, report)
                print(f"{block['phase']} K={block['layer']} round={rnd + 1}/{rounds} prompt={pidx + 1}/{len(records)}", flush=True)
    block["summary"] = summarize(block["records"], 1000 if block["phase"].endswith("test") else 0)
    if measure_decode:
        block["decode_summary"] = summarize(block["records"], decode=True)
    if diagnostics:
        block["diagnostics"] = []
        for name, runner, mode, threshold, checkpoint in all_cases:
            if runner is not graph:
                configure(runner, mode, threshold, checkpoint)
            for idx in warm_indices:
                ids, timing = diagnostic_timing(runner, inputs0[idx] if runner is graph else inputs1[idx], len(references[idx]))
                check_equal(references[idx], ids, "prefill/decode diagnostic")
                block["diagnostics"].append({"name": name, "dataset": records[idx]["dataset"], **timing})
        # Detailed hit/miss queue diagnostics only on the trained case, outside timing.
        name, runner, mode, threshold, checkpoint = cases[-1]
        configure(runner, mode, threshold, checkpoint)
        runner.profile_speculation = bool(checkpoint)
        runner.speculation_profile = []
        decisions = []
        original_resolve = runner._resolve_speculation

        def observe_resolve(*args):
            started = time.perf_counter()
            result = original_resolve(*args)
            decisions.append({"hit": bool(result[1]), "resolve_host_ms": (time.perf_counter() - started) * 1000})
            return result

        runner._resolve_speculation = observe_resolve
        try:
            ids, _, _ = timed(runner, inputs1[0], len(references[0]))
            check_equal(references[0], ids, "hit/miss diagnostic")
        finally:
            runner.profile_speculation = False
            runner._resolve_speculation = original_resolve
        block["speculation_profile"] = runner.speculation_profile
        block["resolve_profile"] = decisions
        block["predictor_gpu_timings"] = predictor_timings(cases[-1][1])
    save_json(output, report)
    print(json.dumps({"phase": block["phase"], "layer": block["layer"], "summary": block["summary"]["overall"]}), flush=True)


def make_dual(base, tokenizer, directory, layer, max_seq_len, trained=True):
    adapter = load_predictor(directory / f"predictor_layer{layer}.pt", layer, 4096, "cuda:1", torch.bfloat16) if trained else None
    return DualGPUGraphInference(copy.deepcopy(base), tokenizer, layer, 0.0,
                                 "cuda:0", "cuda:1", max_seq_len, "argmax", draft_adapter=adapter)


def choose_records(metadata, per_dataset):
    selected, counts = [], {}
    for record in metadata["records"]:
        name = record["dataset"]
        if counts.get(name, 0) < per_dataset:
            selected.append(record)
            counts[name] = counts.get(name, 0) + 1
    return selected


def select(args, base, graph, tokenizer, report, output):
    training = json.loads((args.directory / "training.json").read_text())
    if not training["completed"]:
        raise ValueError("training incomplete")
    metadata = json.loads((args.directory / "validation_states.json").read_text())
    scan_records = choose_records(metadata, 4)
    tune_records = choose_records(metadata, 8)
    for layer in training["layers"]:
        dual = make_dual(base, tokenizer, args.directory, layer, 512)
        checkpoint = max(1, min(layer - 1, 34 - layer))
        dual.prepare_speculation_checkpoint(checkpoint)
        block = {"phase": "scan", "layer": layer, "records": [], "checkpoint": checkpoint}
        report["blocks"].append(block)
        execute_block(base, graph, tokenizer, scan_records,
                      [("trained", dual, "argmax", 0.0, checkpoint)], 1, report, block, output)
        del dual
        gc.collect()
        sync_devices("cuda:0", "cuda:1")
        torch.cuda.empty_cache()
    ranked = sorted(report["blocks"], key=lambda b: b["summary"]["overall"]["trained"]["dataset_macro_speedup"], reverse=True)
    shortlist = [b["layer"] for b in ranked[:3]]
    report["shortlist"] = shortlist
    save_json(output, report)
    print(f"Validation shortlist: {shortlist}", flush=True)
    for layer in shortlist:
        dual = make_dual(base, tokenizer, args.directory, layer, 512)
        center = max(1, min(layer - 1, 34 - layer))
        checkpoints = sorted({0, max(1, center - 2), center, min(layer - 1, center + 2)})
        cases = []
        for checkpoint in checkpoints:
            if checkpoint:
                dual.prepare_speculation_checkpoint(checkpoint)
            for mode, threshold in (("argmax", 0.0), ("prob", 0.5), ("prob", 0.8)):
                name = f"trained_stop{checkpoint}_{mode}{threshold:g}"
                cases.append((name, dual, mode, threshold, checkpoint))
        block = {"phase": "tune", "layer": layer, "records": []}
        report["blocks"].append(block)
        execute_block(base, graph, tokenizer, tune_records, cases, 1, report, block, output)
        del cases, dual
        gc.collect()
        sync_devices("cuda:0", "cuda:1")
        torch.cuda.empty_cache()
    # Two final validation repeats on the best configuration of each shortlisted
    # layer reduce selection based on a single timing sweep. Test remains unopened.
    finalists = []
    for block in [b for b in report["blocks"] if b["phase"] == "tune"]:
        name = max((n for n in block["summary"]["overall"] if n != "single_graph"),
                   key=lambda n: block["summary"]["overall"][n]["dataset_macro_speedup"])
        example = next(r for r in block["records"] if r["name"] == name)
        finalists.append({"layer": block["layer"], "checkpoint": example["checkpoint"],
                          "mode": example["mode"], "threshold": example["threshold"]})
    for candidate in finalists:
        dual = make_dual(base, tokenizer, args.directory, candidate["layer"], 512)
        if candidate["checkpoint"]:
            dual.prepare_speculation_checkpoint(candidate["checkpoint"])
        block = {"phase": "confirm", **candidate, "records": []}
        report["blocks"].append(block)
        execute_block(base, graph, tokenizer, tune_records,
                      [("trained", dual, candidate["mode"], candidate["threshold"], candidate["checkpoint"])],
                      2, report, block, output)
        del dual
        gc.collect()
        sync_devices("cuda:0", "cuda:1")
        torch.cuda.empty_cache()
    best = max((b for b in report["blocks"] if b["phase"] == "confirm"),
               key=lambda b: b["summary"]["overall"]["trained"]["dataset_macro_speedup"])
    selection = {"locked": True, "layer": best["layer"], "checkpoint": best["checkpoint"],
                 "mode": best["mode"], "threshold": best["threshold"],
                 "validation_macro_speedup": best["summary"]["overall"]["trained"]["dataset_macro_speedup"],
                 "rule": "highest dataset-macro end-to-end speedup in two-round validation confirmation; no test data used"}
    save_json(args.directory / "selection.json", selection)
    report["selection"] = selection
    print(f"LOCKED SELECTION: {selection}", flush=True)


def test(args, base, tokenizer, report, output):
    selection = json.loads((args.directory / "selection.json").read_text())
    if not selection["locked"]:
        raise ValueError("selection not locked")
    report["selection"] = selection
    layer, checkpoint = selection["layer"], selection["checkpoint"]
    for split, max_seq_len, per_dataset, rounds in (("test", 512, 16, 3), ("long_test", 4096, 8, 3)):
        metadata = json.loads((args.directory / f"{split}_states.json").read_text())
        records = choose_records(metadata, per_dataset)
        graph = CUDAGraphGreedyInference(base, "cuda:0", max_seq_len, 64)
        eager = EagerGreedyInference(base, "cuda:0", max_seq_len, 64)
        # Recheck the eager reference on a representative prompt in each dataset.
        for idx in {r["dataset"]: i for i, r in reversed(list(enumerate(records)))}.values():
            r = records[idx]
            ids = tokenizer(r["prompt"], return_tensors="pt").input_ids.to("cuda:0")
            actual = eager.generate_ids(ids, len(r["ids"])).cpu()
            check_equal(torch.tensor(r["ids"]), actual, "eager reference")
        raw = make_dual(base, tokenizer, args.directory, layer, max_seq_len, trained=False)
        trained = make_dual(base, tokenizer, args.directory, layer, max_seq_len)
        for runner in (raw, trained):
            if checkpoint:
                runner.prepare_speculation_checkpoint(checkpoint)
        # Raw/trained use identical runtime policy, isolating predictor training.
        cases = [(name, runner, selection["mode"], selection["threshold"], checkpoint)
                 for name, runner in (("raw", raw), ("trained", trained))]
        block = {"phase": split, "layer": layer, "records": [], "max_seq_len": max_seq_len}
        report["blocks"].append(block)
        execute_block(base, graph, tokenizer, records, cases, rounds, report, block, output, diagnostics=True)
        del graph, eager, raw, trained, cases, runner
        gc.collect()
        sync_devices("cuda:0", "cuda:1")
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "test"))
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    output = args.directory / ("performance_validation.json" if args.phase == "select" else "performance_test.json")
    if output.exists() or torch.cuda.device_count() != 2:
        parser.error("expose two idle GPUs; output must not already exist")
    if args.phase == "select" and (args.directory / "selection.json").exists():
        parser.error("selection already locked")
    torch.set_num_threads(4)
    report = {"phase": args.phase, "gpu_before": gpu_snapshot(),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "reference": "frozen custom CleanQwen3 greedy, seed 20260923; not HF certification",
              "timing": "uninstrumented wall prefill+decode; excludes load/capture/tokenization/CPU output copy",
              "length_policy": "reference EOS-trimmed length, capped at 64, is supplied equally to all methods; does not measure online EOS detection overhead",
              "warmup": "captured decode warmup plus one full prompt per dataset/case, rotated timing order",
              "blocks": [], "completed": False}
    save_json(output, report)
    base = make_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if args.phase == "select":
        graph = CUDAGraphGreedyInference(base, "cuda:0", 512, 64)
        select(args, base, graph, tokenizer, report, output)
    else:
        test(args, base, tokenizer, report, output)
    report["completed"] = True
    report["gpu_after"] = gpu_snapshot()
    save_json(output, report)
    print(f"Completed {output}", flush=True)


if __name__ == "__main__":
    main()
