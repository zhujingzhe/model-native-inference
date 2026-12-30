"""Native vLLM streaming-engine P/D benchmark; no old custom-model execution."""

import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


PROJECT = Path(__file__).resolve().parents[1]
MODEL = "/data1/workspace/jingzhe/models/Qwen3-8B"
DEFAULT_MANIFEST = PROJECT / "results/layer_checkpoint_search_20260923/manifest.json"


def select_prompts(manifest, split, per_dataset):
    counts = {}
    selected = []
    for row in sorted(manifest[split], key=lambda r: (r["dataset"], r["source_id"])):
        dataset = row["dataset"]
        if counts.get(dataset, 0) < per_dataset:
            selected.append(row)
            counts[dataset] = counts.get(dataset, 0) + 1
    return selected


def save(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


async def generate(engine, token_ids, count, request_id):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(
        temperature=0, max_tokens=count, ignore_eos=True, detokenize=False,
        output_kind=RequestOutputKind.DELTA, seed=20260926,
    )
    start = time.perf_counter()
    first = None
    ids, arrivals = [], []
    async for output in engine.generate(
        prompt={"prompt_token_ids": token_ids}, sampling_params=params,
        request_id=request_id,
    ):
        now = time.perf_counter()
        for completion in output.outputs:
            new_ids = list(completion.token_ids)
            if new_ids and first is None:
                if len(new_ids) != 1:
                    raise RuntimeError("first-token boundary not observable in this stream")
                first = now
            ids.extend(new_ids)
            arrivals.extend([now - start] * len(new_ids))
    end = time.perf_counter()
    if len(ids) != count or first is None:
        raise RuntimeError(f"expected {count} output tokens, received {len(ids)}")
    return {
        "ids": ids, "output_tokens": count, "decode_tokens": count - 1,
        "prefill_seconds": first - start, "decode_seconds": end - first,
        "total_seconds": end - start,
        "decode_ms_per_token": (end - first) * 1000 / (count - 1),
        "token_arrival_seconds": arrivals,
    }


def summarize(records):
    result = {}
    datasets = sorted({r["dataset"] for r in records})
    for dataset in datasets + ["all"]:
        rows = [r for r in records if dataset == "all" or r["dataset"] == dataset]
        decode_time = sum(r["decode_seconds"] for r in rows)
        decode_tokens = sum(r["decode_tokens"] for r in rows)
        result[dataset] = {
            "runs": len(rows), "decode_ms_per_token": decode_time * 1000 / decode_tokens,
            "decode_tok_s": decode_tokens / decode_time,
            "prefill_mean_ms": statistics.mean(r["prefill_seconds"] for r in rows) * 1000,
            "total_mean_ms": statistics.mean(r["total_seconds"] for r in rows) * 1000,
            "all_repeat_exact": all(r["repeat_exact"] for r in rows),
        }
    return result


async def run(args):
    import torch
    from transformers import AutoTokenizer
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    manifest = json.loads(args.manifest.read_text())
    prompts = select_prompts(manifest, args.split, args.per_dataset)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prepared = [
        {"dataset": r["dataset"], "source_id": r["source_id"],
         "input_ids": tokenizer.encode(r["prompt"], add_special_tokens=True)}
        for r in prompts
    ]
    if not prepared:
        raise ValueError("no prompts selected")
    for row in prepared:
        if len(row["input_ids"]) + args.tokens > args.max_model_len:
            raise ValueError("prompt plus output exceeds max_model_len; do not truncate")
    engine_kwargs = {
        "model": MODEL, "dtype": "bfloat16", "kv_cache_dtype": "auto",
        "tensor_parallel_size": args.tp, "max_model_len": args.max_model_len,
        "max_num_seqs": 1, "max_num_batched_tokens": args.max_model_len,
        "kv_cache_memory_bytes": 1024 ** 3,
        "enable_prefix_caching": False, "enforce_eager": False,
        "seed": 20260926, "generation_config": "vllm",
        "worker_extension_cls": "vllm_migration.worker_extension.MigrationWorkerExtension",
    }
    report = {
        "completed": False, "mode": args.mode, "engine_args": engine_kwargs,
        "timing_valid": os.environ.get("CUDA_LAUNCH_BLOCKING", "0") != "1",
        "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING", "0"),
        "pipeline_config": {"split_layer": args.layer, "checkpoint": args.checkpoint,
                            "compile_stages": args.compile_stages,
                            "predictor": str(args.predictor) if args.predictor else None},
        "versions": {name: importlib.metadata.version(name) for name in
                     ("vllm", "torch", "transformers", "triton", "flashinfer-python")},
        "installed_packages": {d.metadata["Name"]: d.version
                               for d in importlib.metadata.distributions()},
        "torch_cuda": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True),
        "manifest": str(args.manifest), "split": args.split,
        "per_dataset": args.per_dataset, "rounds": args.rounds,
        "output_tokens": args.tokens, "prompts": prepared, "records": [],
        "timing": "AsyncLLM streaming client wall time without HTTP; includes engine scheduling, IPC and token delivery; excludes startup, warmup and tokenization",
        "reference": "native vLLM Qwen3, NOT old custom CleanQwen3 token trajectories",
    }
    native_references = {}
    if args.reference:
        reference_report = json.loads(args.reference.read_text())
        if not reference_report["completed"] or reference_report["mode"] != "native":
            raise ValueError("reference must be a completed native vLLM run")
        for row in reference_report["records"]:
            key = (row["dataset"], row["source_id"])
            native_references[key] = row
        for row in prepared:
            reference = native_references[(row["dataset"], row["source_id"])]
            if reference["input_ids"] != row["input_ids"] or reference["output_tokens"] != args.tokens:
                raise ValueError("reference inputs/output length do not match")
        report["native_reference_file"] = str(args.reference)
    save(args.output, report)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**engine_kwargs))
    try:
        if args.mode != "native":
            report["installation"] = await engine.collective_rpc(
                "migration_install", kwargs={
                    "split_layer": args.layer, "checkpoint": args.checkpoint,
                    "speculate": args.mode == "pipeline",
                    "compile_stages": args.compile_stages,
                    "predictor": str(args.predictor) if args.predictor else None,
                },
            )
        report["worker_start"] = await engine.collective_rpc("migration_describe")
        # One warm request per domain; no prompt-prefix reuse.
        warmed = set()
        for i, row in enumerate(prepared):
            if row["dataset"] not in warmed:
                await generate(engine, row["input_ids"], args.tokens, f"warm-{i}")
                warmed.add(row["dataset"])
        # Exclude warmup attempts from the reported online acceptance rate.
        # This RPC is outside every request's performance interval.
        report["worker_after_warmup"] = await engine.collective_rpc("migration_describe")
        references = {}
        for rnd in range(args.rounds):
            order = prepared if rnd % 2 == 0 else list(reversed(prepared))
            for index, row in enumerate(order):
                result = await generate(engine, row["input_ids"], args.tokens, f"run-{rnd}-{index}")
                key = (row["dataset"], row["source_id"])
                references.setdefault(key, result["ids"])
                repeat_exact = result["ids"] == references[key]
                native_exact = (result["ids"] == native_references[key]["ids"]
                                if native_references else None)
                worker_state = await engine.collective_rpc("migration_describe")
                report["records"].append({**row, "round": rnd, **result,
                                          "repeat_exact": repeat_exact,
                                          "native_exact": native_exact,
                                          "worker_state": worker_state})
                save(args.output, report)
                if not repeat_exact or native_exact is False:
                    raise RuntimeError(f"greedy output differs from reference: {key}")
                if any(s["pipeline"] and s["pipeline"]["pending"] for s in worker_state):
                    raise RuntimeError("unfinished speculation would fall outside timing")
                print(f"{args.mode} TP={args.tp} round={rnd + 1}/{args.rounds} prompt={index + 1}/{len(order)} D={result['decode_ms_per_token']:.3f} ms/token", flush=True)
        report["worker_end"] = await engine.collective_rpc("migration_describe")
        report["summary"] = summarize(report["records"])
        report["completed"] = True
        save(args.output, report)
        print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--split", choices=("validation", "test", "long_test"), default="validation")
    parser.add_argument("--per-dataset", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--mode", choices=("native", "segmented", "pipeline"), default="native")
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--checkpoint", type=int, default=0)
    parser.add_argument("--compile-stages", action="store_true")
    parser.add_argument("--predictor", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; do not overwrite")
    if args.tokens < 2 or args.rounds < 1 or args.per_dataset < 1:
        parser.error("tokens>=2, rounds>=1 and per-dataset>=1 required")
    if args.mode != "native" and (args.tp != 1 or args.reference is None):
        parser.error("pipeline pilot requires TP=1 and --reference from native vLLM")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
