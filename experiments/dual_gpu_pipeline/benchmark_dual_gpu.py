"""Warm, alternating, token-exact benchmark of the two-GPU pipeline.

CUDA_VISIBLE_DEVICES=0,1 python benchmark_dual_gpu.py --output results/dual.json
All methods use the same custom CleanQwen3 weights, fixed-length greedy output,
and cache size. Model loading, graph capture, tokenization and host output copies
are outside timing. The measured wall time includes prefill and decode.
"""

import argparse
import copy
import datetime
import gc
import json
from pathlib import Path
import statistics
import subprocess
import time

import torch
import transformers
from transformers import AutoTokenizer

from clean_loader import load_hf_weights
from clean_model import CleanQwen3ForCausalLM
from cuda_graph_inference import CUDAGraphGreedyInference, EagerGreedyInference
from dual_gpu_inference import DualGPUInference, MODEL_PATH, build_config, sync_devices


PROMPTS = [
    "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。",
    "Write a Python function that merges two sorted lists. Explain its time complexity.",
    "小明有12个苹果，给小红4个，又买了7个。现在有多少个？请逐步解释。",
]


def timed(runner, input_ids, tokens, oracle_ids=None):
    original_probe = None
    if oracle_ids is not None:
        # Diagnostic ceiling: retain the real probe's compute but replace its
        # prediction with a precomputed true token. Not deployable speedup.
        original_probe = runner._probe
        oracle_pos = 1
        confidence = torch.ones(1, device=runner.draft_device)

        def oracle_probe(hidden):
            nonlocal oracle_pos
            original_probe(hidden)
            token = oracle_ids[oracle_pos:oracle_pos + 1]
            oracle_pos += 1
            return token, confidence

        runner._probe = oracle_probe
    sync_devices("cuda:0", "cuda:1")
    start = time.perf_counter()
    try:
        result = runner.generate_ids(input_ids, tokens)
        sync_devices("cuda:0", "cuda:1")
        elapsed = time.perf_counter() - start
    finally:
        if original_probe is not None:
            runner._probe = original_probe
    ids, stats = result if isinstance(result, tuple) else (result, {})
    return ids.detach().cpu().clone(), elapsed, stats


def check_equal(reference, actual, name):
    if not torch.equal(reference, actual):
        first = next((i for i, (a, b) in enumerate(zip(reference.tolist(), actual.tolist())) if a != b), None)
        raise RuntimeError(f"{name}: token mismatch at {first}: {reference.tolist()} != {actual.tolist()}")


def timed_phases(runner, input_ids, tokens):
    """Separate wall-clock P/D run with one synchronized first-token boundary.

    P includes request setup, prefill, first-token selection and preparation of
    that token for decode. D includes all subsequent work through final GPU
    completion, including host scheduling, communication and rejected drafts.
    Loading/capture/tokenization and the final CPU output copy are excluded.
    Keep the original uninstrumented `timed` run as the P+D control.
    """
    if tokens < 2:
        raise ValueError("decode timing requires at least two output tokens")
    boundary = None

    def first_token_ready():
        nonlocal boundary
        if boundary is not None:
            raise RuntimeError("prefill timing boundary called more than once")
        sync_devices("cuda:0", "cuda:1")
        boundary = time.perf_counter()

    sync_devices("cuda:0", "cuda:1")
    start = time.perf_counter()
    result = runner.generate_ids(input_ids, tokens, on_prefill_complete=first_token_ready)
    sync_devices("cuda:0", "cuda:1")
    end = time.perf_counter()
    if boundary is None:
        raise RuntimeError("runner did not report the first-token boundary")
    ids, stats = result if isinstance(result, tuple) else (result, {})
    phases = {"prefill_seconds": boundary - start,
              "decode_seconds": end - boundary,
              "decode_tokens": tokens - 1,
              "decode_ms_per_token": (end - boundary) * 1000 / (tokens - 1),
              "total_seconds": end - start,
              "boundary_synchronized": True}
    return ids.detach().cpu().clone(), phases, stats


def configure(runner, mode, threshold, checkpoint=0):
    runner.probe_mode = "prob" if mode == "oracle" else mode
    runner.threshold = threshold
    runner.auto_disable = False
    runner.predict_interval = 1
    runner.miss_cooldown = 0
    runner.low_margin_cooldown = 0
    if hasattr(runner, "speculation_checkpoint"):
        runner.speculation_checkpoint = checkpoint


def gpu_snapshot():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--splits", default="18,24,28,30")
    parser.add_argument("--modes", default="off:0,prob:0.8,prob:0.99,margin:4")
    parser.add_argument("--prompt-count", type=int, default=3)
    parser.add_argument("--stage-graphs", action="store_true")
    parser.add_argument("--checkpoints", default="0", help="Speculative front stop checkpoints, e.g. 0,4,8,12; 0 is monolithic; requires --stage-graphs")
    parser.add_argument("--oracle", action="store_true", help="Include perfect-prediction diagnostic ceiling; not real acceleration")
    parser.add_argument("--diagnostics", action="store_true", help="After timing, separately record prefix/decision/resume diagnostics on prompt 0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.tokens < 2 or not 1 <= args.prompt_count <= len(PROMPTS):
        parser.error("rounds>=1, tokens>=2, prompt-count in [1,3] required")
    if torch.cuda.device_count() != 2:
        parser.error("Expose exactly two idle GPUs with CUDA_VISIBLE_DEVICES")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose a new result path")
    splits = [int(x) for x in args.splits.split(",")]
    checkpoints = list(dict.fromkeys(int(x) for x in args.checkpoints.split(",")))
    modes = [(m.split(":")[0], float(m.split(":")[1])) for m in args.modes.split(",")]
    if any(k <= 0 or k >= 36 for k in splits):
        parser.error("split must be within 1..35")
    if any(c < 0 or c >= min(splits) for c in checkpoints):
        parser.error("checkpoints must be >=0 and smaller than every split")
    if any(checkpoints) and not args.stage_graphs:
        parser.error("nonzero checkpoints require --stage-graphs")
    if any(m not in ("off", "prob", "margin", "argmax", "fused") for m, _ in modes):
        parser.error("modes must use off, prob, margin, argmax or fused")
    if any(m in ("argmax", "fused") and t != 0 for m, t in modes):
        parser.error("argmax and fused have no confidence gate; use threshold 0")
    if any(m == "fused" for m, _ in modes) and (not args.stage_graphs or 0 in checkpoints):
        parser.error("fused requires --stage-graphs and nonzero checkpoints")
    if args.diagnostics and not args.stage_graphs:
        parser.error("diagnostics require --stage-graphs")
    if args.oracle:
        modes.append(("oracle", 0.5))
    torch.manual_seed(20260923)
    torch.set_num_threads(4)
    data = {
        "started_at": datetime.datetime.now().astimezone().isoformat(),
        "settings": {**vars(args), "output": str(args.output)},
        "torch": torch.__version__, "transformers": transformers.__version__,
        "model": MODEL_PATH, "gpu_before": gpu_snapshot(),
        "peer_access": torch.cuda.can_device_access_peer(0, 1),
        "reference": "Custom CleanQwen3 eager greedy, same copied weights; not HF equivalence certification",
        "timing": "prefill + decode wall time, excludes loading/capture/tokenization/host output copy; fixed token count including prefill's first output; no EOS stopping",
        "prompts": PROMPTS[:args.prompt_count], "references": [], "records": [], "summary": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    save()
    print("Loading reference model", flush=True)
    base = CleanQwen3ForCausalLM(build_config()).to(device="cuda:0", dtype=torch.bfloat16)
    load_hf_weights(base, MODEL_PATH)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    inputs0 = [tokenizer(p, return_tensors="pt").input_ids.to("cuda:0") for p in data["prompts"]]
    inputs1 = [t.to("cuda:1") for t in inputs0]
    eager = EagerGreedyInference(base, "cuda:0", args.max_seq_len, args.tokens)
    graph = CUDAGraphGreedyInference(base, "cuda:0", args.max_seq_len, args.tokens)
    references = []
    for pidx, inp in enumerate(inputs0):
        ids, _, _ = timed(eager, inp, args.tokens)
        references.append(ids)
        graph_ids, _, _ = timed(graph, inp, args.tokens)
        check_equal(ids, graph_ids, "initial single CUDA Graph")
        data["references"].append({"prompt": pidx, "prompt_tokens": inp.shape[1], "ids": ids.tolist(), "text": tokenizer.decode(ids.tolist())})
    save()
    oracle_references = [r.to("cuda:1") for r in references]

    for split in splits:
        print(f"Preparing split={split}", flush=True)
        dual_model = copy.deepcopy(base)
        cls = DualGPUInference
        if args.stage_graphs:
            from dual_gpu_graph_inference import DualGPUGraphInference
            cls = DualGPUGraphInference
        dual = cls(dual_model, tokenizer, split, 0.8, "cuda:0", "cuda:1", args.max_seq_len, "prob")
        for checkpoint in checkpoints:
            if checkpoint:
                dual.prepare_speculation_checkpoint(checkpoint)
                if any(m == "fused" for m, _ in modes):
                    dual.prepare_fused_checkpoint(checkpoint)
        for count in (1, 2):
            ids, _, _ = timed(dual, inputs1[0], count)
            check_equal(references[0][:count], ids, f"split={split} output-count={count}")
        cases = [("single_eager", eager, "off", 0.0, 0), ("single_graph", graph, "off", 0.0, 0)]
        cases += [(f"dual_{m}_{t:g}" + (f"_stop{c}" if c else ""), dual, m, t, c)
                  for m, t in modes for c in checkpoints if m != "off" or c == checkpoints[0]]
        # Warm every case at full output length, including branches later in a prompt.
        for name, runner, mode, threshold, checkpoint in cases:
            if runner is dual:
                configure(dual, mode, threshold, checkpoint)
            for pidx in range(len(inputs0)):
                ids, _, _ = timed(runner, inputs1[pidx] if runner is dual else inputs0[pidx], args.tokens,
                                  oracle_references[pidx] if mode == "oracle" else None)
                check_equal(references[pidx], ids, f"warmup {split} {name} prompt={pidx}")

        for rnd in range(args.rounds):
            # Rotate and reverse order so no case always runs first or last.
            order = cases[rnd % len(cases):] + cases[:rnd % len(cases)]
            if rnd % 2:
                order = list(reversed(order))
            for pidx in range(len(inputs0)):
                for name, runner, mode, threshold, checkpoint in order:
                    if runner is dual:
                        configure(dual, mode, threshold, checkpoint)
                    ids, elapsed, stats = timed(runner, inputs1[pidx] if runner is dual else inputs0[pidx], args.tokens,
                                               oracle_references[pidx] if mode == "oracle" else None)
                    check_equal(references[pidx], ids, f"{split} {name} round={rnd} prompt={pidx}")
                    data["records"].append({"split": split, "checkpoint": checkpoint, "name": name, "round": rnd, "prompt": pidx, "seconds": elapsed, "tok_s": args.tokens / elapsed, "exact_match": True, "stats": stats, "ids": ids.tolist()})
                print(f"split={split} round={rnd + 1}/{args.rounds} prompt={pidx + 1}/{len(inputs0)} done", flush=True)
                save()

        split_records = [r for r in data["records"] if r["split"] == split]
        medians = {}
        for name, _, _, _, _ in cases:
            # Equal-weight prompts: sum of per-prompt median latencies.
            medians[name] = sum(statistics.median(r["seconds"] for r in split_records if r["name"] == name and r["prompt"] == p) for p in range(len(inputs0)))
        for name, _, _, _, checkpoint in cases:
            records = [r for r in split_records if r["name"] == name]
            attempts = sum(r["stats"].get("attempts", 0) for r in records)
            hits = sum(r["stats"].get("hits", 0) for r in records)
            row = {
                "split": split, "checkpoint": checkpoint, "name": name,
                "median_prompt_seconds": medians[name] / len(inputs0),
                "tok_s": args.tokens * len(inputs0) / medians[name],
                "speedup_vs_single_eager": medians["single_eager"] / medians[name],
                "speedup_vs_single_graph": medians["single_graph"] / medians[name],
                "attempts": attempts, "hits": hits,
                "hit_rate": hits / attempts if attempts else 0,
                "coverage": attempts / (len(records) * (args.tokens - 2)) if args.tokens > 2 else 0,
                "all_exact": all(r["exact_match"] for r in records),
                "early_stops": sum(r["stats"].get("early_stops", 0) for r in records),
                "draft_layers_skipped": sum(r["stats"].get("draft_layers_skipped", 0) for r in records),
                "miss_layers_executed": sum(r["stats"].get("miss_layers_executed", 0) for r in records),
            }
            data["summary"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        save()
        if args.stage_graphs:
            data.setdefault("stage_timings_ms", []).append({"split": split, **dual.stage_timings(inputs1[0])})
            print("Stage timings:", data["stage_timings_ms"][-1], flush=True)
            save()
        if args.diagnostics:
            # This instrumentation perturbs execution: never include these
            # runs in the benchmark records or use them to claim a speedup.
            for name, runner, mode, threshold, checkpoint in cases:
                if runner is not dual or not checkpoint or mode in ("off", "oracle"):
                    continue
                configure(dual, mode, threshold, checkpoint)
                dual.speculation_profile = []
                dual.profile_speculation = True
                try:
                    ids, _, _ = timed(dual, inputs1[0], args.tokens)
                finally:
                    dual.profile_speculation = False
                check_equal(references[0], ids, f"diagnostics {name}")
                data.setdefault("diagnostics", []).append({
                    "name": name, "split": split, "checkpoint": checkpoint,
                    "prompt": 0, "steps": dual.speculation_profile,
                })
                print(f"Diagnostics {name} done", flush=True)
            save()
        del dual, dual_model, cases, order, runner
        gc.collect()
        sync_devices("cuda:0", "cuda:1")
        torch.cuda.empty_cache()

    data["gpu_after"] = gpu_snapshot()
    data["finished_at"] = datetime.datetime.now().astimezone().isoformat()
    save()
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
