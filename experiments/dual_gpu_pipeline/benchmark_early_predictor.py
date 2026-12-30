"""Select layer/checkpoint on validation, then benchmark once on held-out prompts.

CUDA_VISIBLE_DEVICES=2,3 python benchmark_early_predictor.py \
  --predictors results/early_predictor_pilot_20260923 \
  --output results/early_predictor_pilot_20260923/benchmark.json
"""

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import statistics

import torch
from transformers import AutoTokenizer

from benchmark_dual_gpu import check_equal, configure, gpu_snapshot, timed
from clean_loader import load_hf_weights
from clean_model import CleanQwen3ForCausalLM
from cuda_graph_inference import CUDAGraphGreedyInference, EagerGreedyInference
from dual_gpu_graph_inference import DualGPUGraphInference
from dual_gpu_inference import MODEL_PATH, build_config, sync_devices
from early_predictor import load_predictor
from train_early_predictor import save_json, validate_prompts


@torch.inference_mode()
def predictor_timings(runner):
    """Separate captured GPU timings, not end-to-end speedup evidence."""
    device, stream = runner.draft_device, runner.draft_stream
    hidden = torch.randn(1, 1, 4096, device=device, dtype=torch.bfloat16)
    values = {}
    for name, fn in (
        ("adapter", lambda: runner.draft_adapter(hidden)),
        ("raw_head_argmax", lambda: runner.draft_lm_head(runner.draft_norm(hidden)).argmax(-1)),
        ("trained_head_argmax", lambda: runner._draft_logits(hidden).argmax(-1)),
    ):
        graph, output = runner._capture(fn, device, stream)
        samples = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.device(device), torch.cuda.stream(stream):
                start.record()
                for _ in range(40):
                    graph.replay()
                end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 40)
        values[name + "_ms"] = statistics.median(samples)
    return values


def summarize(records, prompts, tokens):
    names = list(dict.fromkeys(r["name"] for r in records))
    totals = {name: sum(r["seconds"] for r in records if r["name"] == name) for name in names}
    medians = {name: sum(statistics.median(r["seconds"] for r in records
                                          if r["name"] == name and r["prompt"] == p)
                         for p in range(prompts)) for name in names}
    rows = []
    for name in names:
        rs = [r for r in records if r["name"] == name]
        attempts = sum(r["stats"].get("attempts", 0) for r in rs)
        hits = sum(r["stats"].get("hits", 0) for r in rs)
        rows.append({"name": name, "tok_s_all_runs": len(rs) * tokens / totals[name],
                     "speedup_all_runs": totals["single_graph"] / totals[name],
                     "tok_s_median": prompts * tokens / medians[name],
                     "speedup_median": medians["single_graph"] / medians[name],
                     "hits": hits, "attempts": attempts,
                     "hit_rate": hits / attempts if attempts else None,
                     "early_stops": sum(r["stats"].get("early_stops", 0) for r in rs),
                     "all_exact": all(r["exact_match"] for r in rs)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-rounds", type=int, default=2)
    parser.add_argument("--test-rounds", type=int, default=5)
    args = parser.parse_args()
    if torch.cuda.device_count() != 2 or args.output.exists():
        parser.error("expose exactly two idle GPUs and choose a new result path")
    if min(args.validation_rounds, args.test_rounds) < 1:
        parser.error("round counts must be positive")
    training = json.loads((args.predictors / "training.json").read_text())
    if not training["completed"]:
        parser.error("training has not completed")
    prompts = json.loads((args.predictors / "prompts.json").read_text())
    validate_prompts(prompts)
    tokens, max_seq_len = training["settings"]["tokens"], training["settings"]["max_seq_len"]
    layers = [r["split_layer"] for r in training["layers"]]
    # Predeclared from the existing isolated stage measurements: leave roughly
    # two layer-times for prediction/decision. No tuning on held-out test prompts.
    checkpoints = {layer: max(1, min(layer - 1, 34 - layer)) for layer in layers}
    torch.manual_seed(20260923)
    torch.set_num_threads(4)
    report = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "gpu_before": gpu_snapshot(), "torch": str(torch.__version__),
              "reference": "same frozen custom CleanQwen3 greedy; not HF equivalence certification",
              "timing": "prefill+fixed-length decode; warm runs; no loading/capture/tokenization/CPU output copy",
              "selection_rule": "highest trained speedup_all_runs on validation; checkpoints predeclared",
              "checkpoints": checkpoints, "tokens": tokens, "prompts": prompts,
              "validation": [], "completed": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, report)
    base = CleanQwen3ForCausalLM(build_config()).to(device="cuda:0", dtype=torch.bfloat16)
    load_hf_weights(base, MODEL_PATH)
    base.eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    eager = EagerGreedyInference(base, "cuda:0", max_seq_len, tokens)
    graph = CUDAGraphGreedyInference(base, "cuda:0", max_seq_len, tokens)

    def run_split(layer, split, rounds):
        checkpoint = checkpoints[layer]
        inputs0 = [tokenizer(p, return_tensors="pt").input_ids.to("cuda:0") for p in prompts[split]]
        inputs1 = [x.to("cuda:1") for x in inputs0]
        refs = []
        for inp in inputs0:
            ref, _, _ = timed(eager, inp, tokens)
            actual, _, _ = timed(graph, inp, tokens)
            check_equal(ref, actual, "reference graph")
            refs.append(ref)
        adapter = load_predictor(args.predictors / f"predictor_layer{layer}.pt", layer, 4096,
                                 "cuda:1", torch.bfloat16)
        raw = DualGPUGraphInference(copy.deepcopy(base), tokenizer, layer, 0.0,
                                   "cuda:0", "cuda:1", max_seq_len, "argmax")
        trained = DualGPUGraphInference(copy.deepcopy(base), tokenizer, layer, 0.0,
                                       "cuda:0", "cuda:1", max_seq_len, "argmax", draft_adapter=adapter)
        for runner in (raw, trained):
            runner.prepare_speculation_checkpoint(checkpoint)
            configure(runner, "argmax", 0.0, checkpoint)
        block = {"layer": layer, "checkpoint": checkpoint, "rounds": rounds,
                 "references": [r.tolist() for r in refs], "records": []}
        if split == "validation":
            report[split].append(block)
        else:
            report[split] = block
        cases = [("single_graph", graph), ("raw", raw), ("trained", trained)]
        for name, runner in cases:
            for pidx in range(len(refs)):
                actual, _, _ = timed(runner, inputs0[pidx] if runner is graph else inputs1[pidx], tokens)
                check_equal(refs[pidx], actual, f"warm {split} {name}")
        for rnd in range(rounds):
            order = cases[rnd % len(cases):] + cases[:rnd % len(cases)]
            if rnd % 2:
                order = list(reversed(order))
            for pidx in range(len(refs)):
                for name, runner in order:
                    ids, seconds, stats = timed(runner, inputs0[pidx] if runner is graph else inputs1[pidx], tokens)
                    check_equal(refs[pidx], ids, f"{split} {name} round={rnd} prompt={pidx}")
                    block["records"].append({"name": name, "round": rnd, "prompt": pidx,
                                             "seconds": seconds, "stats": stats,
                                             "exact_match": True, "ids": ids.tolist()})
                save_json(args.output, report)
                print(f"{split} layer={layer} stop={checkpoint} round={rnd + 1}/{rounds} "
                      f"prompt={pidx + 1}/{len(refs)}", flush=True)
        block["summary"] = summarize(block["records"], len(refs), tokens)
        block["predictor_gpu_timings"] = predictor_timings(trained)
        print(json.dumps({"split": split, "layer": layer, "summary": block["summary"],
                          "predictor_gpu_timings": block["predictor_gpu_timings"]}), flush=True)
        save_json(args.output, report)
        return block

    for layer in layers:
        run_split(layer, "validation", args.validation_rounds)
        gc.collect()
        sync_devices("cuda:0", "cuda:1")
        torch.cuda.empty_cache()
    best = max(report["validation"], key=lambda b: next(r["speedup_all_runs"] for r in b["summary"] if r["name"] == "trained"))
    report["selected_layer"] = best["layer"]
    report["selected_checkpoint"] = best["checkpoint"]
    save_json(args.output, report)
    print(f"LOCKED selection: layer={best['layer']} stop={best['checkpoint']}; now opening test evaluation", flush=True)
    run_split(best["layer"], "test", args.test_rounds)
    report["completed"] = True
    report["gpu_after"] = gpu_snapshot()
    save_json(args.output, report)
    print(f"Completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()
