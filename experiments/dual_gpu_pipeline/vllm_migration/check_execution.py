"""Forced branch/KV checks and an optional real-prediction CUDA trace, untimed."""

import argparse
import asyncio
import json
from pathlib import Path

from vllm_migration.benchmark_native import generate, save


async def run(args):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    native = json.loads(args.reference.read_text())
    assert native["completed"] and native["mode"] == "native"
    assert native["engine_args"]["tensor_parallel_size"] == 1
    selected, seen = [], set()
    for row in native["records"]:
        if row["dataset"] not in seen:
            seen.add(row["dataset"])
            selected.append(row)
    report = {"completed": False, "timing_valid": False, "checkpoint": args.checkpoint,
              "reference": str(args.reference), "predictor": str(args.predictor), "records": []}
    save(args.output, report)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**native["engine_args"]))
    try:
        report["installation"] = await engine.collective_rpc(
            "migration_install", kwargs={"split_layer": 18, "checkpoint": args.checkpoint,
            "speculate": True, "compile_stages": True, "predictor": str(args.predictor)})
        first = selected[0]
        await generate(engine, first["input_ids"], first["output_tokens"], "execution-warm")
        await engine.collective_rpc("migration_execution_start")
        for index, row in enumerate(selected):
            for mode in ("none", "hit", "reject", "alternate", "real"):
                request = f"execution-{index}-{mode}"
                await engine.collective_rpc("migration_execution_configure", kwargs={
                    "mode": mode, "request_id": request, "input_count": len(row["input_ids"]),
                    "expected_ids": row["ids"]})
                tracing = args.trace is not None and index == 0 and mode == "real"
                if tracing:
                    await engine.collective_rpc("migration_profile_start")
                result = await generate(engine, row["input_ids"], row["output_tokens"], request)
                if tracing:
                    report["trace"] = await engine.collective_rpc(
                        "migration_profile_finish", args=(str(args.trace.resolve()),))
                checked = (await engine.collective_rpc(
                    "migration_execution_check", kwargs={"reference": mode == "none"}))[0]
                exact = result["ids"] == row["ids"]
                report["records"].append({"dataset": row["dataset"], "source_id": row["source_id"],
                                          "ids": result["ids"], "native_exact": exact, **checked})
                save(args.output, report)
                print(f"{row['dataset']} mode={mode} output_exact={exact} "
                      f"kv_exact={checked['kv_exact']} stats={checked['stats']}", flush=True)
                if not exact or not checked["kv_exact"] or checked["pending"]:
                    raise RuntimeError("execution/KV correctness check failed")
        report["completed"] = True
        save(args.output, report)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictor", type=Path, default=Path("results/layer_checkpoint_search_20260923/predictor_layer18.pt"))
    parser.add_argument("--checkpoint", type=int, default=0)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.trace and args.trace.exists()):
        parser.error("choose fresh output/trace paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
