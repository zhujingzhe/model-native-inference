"""Collect native teacher trajectories and boundary features, never performance."""

import argparse
import asyncio
import json
from pathlib import Path

from vllm_migration.benchmark_native import DEFAULT_MANIFEST, MODEL, generate, save, select_prompts


def prepare_records(manifest, tokenizer, train_count, validation_count):
    splits = {"train": select_prompts(manifest, "train", train_count),
              "validation": select_prompts(manifest, "validation", validation_count)}
    # The long Dolly variant and ordinary Dolly come from the same source.
    def source(row):
        family = "dolly" if row["dataset"].startswith("dolly") else row["dataset"]
        return family, row["source_id"]
    train = {source(r) for r in splits["train"]}
    train_prompts = {r["prompt"] for r in splits["train"]}
    for name in ("validation", "test", "long_test"):
        if train.intersection(source(r) for r in manifest[name]):
            raise ValueError(f"train source overlaps {name}")
        if train_prompts.intersection(r["prompt"] for r in manifest[name]):
            raise ValueError(f"train prompt overlaps {name}")
    return [{"split": split, "dataset": r["dataset"], "source_id": r["source_id"],
             "input_ids": tokenizer.encode(r["prompt"], add_special_tokens=True)}
            for split, records in splits.items() for r in records]


async def run(args):
    import torch
    from transformers import AutoTokenizer
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    reference = json.loads(args.reference.read_text())
    assert reference["completed"] and reference["mode"] == "native"
    assert reference["engine_args"]["tensor_parallel_size"] == 1
    assert reference["engine_args"]["model"] == MODEL
    references = {(r["dataset"], r["source_id"]): r for r in reference["records"]}
    if args.smoke:
        prepared = [{"split": "validation", **{k: r[k] for k in
                    ("dataset", "source_id", "input_ids")}} for r in references.values()]
    else:
        manifest = json.loads(args.manifest.read_text())
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        prepared = prepare_records(manifest, tokenizer, args.train_per_dataset,
                                   args.validation_per_dataset)
    if any(len(r["input_ids"]) + args.tokens > reference["engine_args"]["max_model_len"]
           for r in prepared):
        raise ValueError("context exceeds native limit; no silent truncation")
    report = {"completed": False, "timing_valid": False, "layer": args.layer,
              "manifest": str(args.manifest), "reference": str(args.reference),
              "versions": reference["versions"], "engine_args": reference["engine_args"],
              "output_tokens": args.tokens, "prepared": prepared, "records": [],
              "collection": "native compiled target; copy existing output; no target retrace"}
    report_path = args.output / "collection.json"
    save(report_path, report)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**reference["engine_args"]))
    try:
        report["installation"] = await engine.collective_rpc(
            "migration_features_start", kwargs={"layer": args.layer})
        for index, row in enumerate(prepared):
            result = await generate(engine, row["input_ids"], args.tokens, f"features-{index}")
            key = row["dataset"], row["source_id"]
            exact = None
            if key in references and references[key]["output_tokens"] == args.tokens:
                assert row["input_ids"] == references[key]["input_ids"]
                exact = result["ids"] == references[key]["ids"]
                if not exact:
                    report["failure"] = {"dataset": key[0], "source_id": key[1],
                                         "ids": result["ids"],
                                         "expected_ids": references[key]["ids"]}
                    save(report_path, report)
                    raise RuntimeError(f"feature copying changed native output: {key}")
            filename = f"{index:04d}_{row['split']}.pt"
            path = args.output / filename
            await engine.collective_rpc("migration_features_flush", args=(str(path.resolve()),))
            data = torch.load(path, map_location="cpu", weights_only=True)
            n = args.tokens - 1
            assert data["feature"].shape == data["target"].shape == (n, 4096)
            assert data["positions"].tolist() == list(range(len(row["input_ids"]), len(row["input_ids"]) + n))
            assert data["input_tokens"].tolist() == result["ids"][:-1]
            report["records"].append({**row, "ids": result["ids"], "file": filename,
                                       "native_reference_exact": exact,
                                       "feature_rows": n, "training_rows": n - 1})
            save(report_path, report)
            print(f"collect {row['split']} {index + 1}/{len(prepared)} {key} reference={exact}", flush=True)
        report["completed"] = True
        save(report_path, report)
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=18)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--train-per-dataset", type=int, default=64)
    parser.add_argument("--validation-per-dataset", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.tokens < 3:
        parser.error("choose a fresh output directory and tokens>=3")
    args.output.mkdir(parents=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
