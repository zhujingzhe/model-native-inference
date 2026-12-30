"""Compare raw/compiled stages under identical KV. Not a performance benchmark."""

import argparse
import asyncio
import json
from pathlib import Path

from vllm_migration.benchmark_native import generate, save


async def run(args):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    reference = json.loads(args.reference.read_text())
    assert reference["completed"] and reference["engine_args"]["tensor_parallel_size"] == 1
    report = {"completed": False, "timing_valid": False,
              "reference": str(args.reference), "requests": [],
              "mode": "native_compiled_vs_raw" if args.native else "stage_combinations"}
    save(args.output, report)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**reference["engine_args"]))
    try:
        if args.native:
            report["installation"] = await engine.collective_rpc("migration_native_diagnostic_start")
        else:
            report["installation"] = await engine.collective_rpc(
                "migration_install", kwargs={"split_layer": 18, "compile_stages": True},
            )
            await engine.collective_rpc("migration_diagnostic_start")
        seen = set()
        for i, row in enumerate(reference["records"]):
            key = row["dataset"], row["source_id"]
            if key in seen:
                continue
            seen.add(key)
            generated = await generate(engine, row["input_ids"], row["output_tokens"], f"diag-{i}")
            exact = generated["ids"] == row["ids"]
            report["requests"].append({"dataset": key[0], "source_id": key[1],
                                       "ids": generated["ids"], "native_reference_exact": exact})
            print(f"diagnostic {key}: committed output exact={exact}", flush=True)
        report["rows"] = (await engine.collective_rpc(
            "migration_native_diagnostic_finish" if args.native else "migration_diagnostic_finish",
            args=(str(args.output.with_suffix(".pt")),),
        ))[0]
        report["completed"] = True
        save(args.output, report)
        paths = (("native_compiled", "native_raw") if args.native else
                 ("raw_front_raw_back", "compiled_front_compiled_back"))
        mismatches = [r for r in report["rows"] if
                      r["outputs"][paths[0]]["argmax"] != r["outputs"][paths[1]]["argmax"]]
        print(json.dumps({"positions": len(report["rows"]),
                          "argmax_disagreements": mismatches}, ensure_ascii=False), flush=True)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".pt").exists():
        parser.error("output exists; choose fresh paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
