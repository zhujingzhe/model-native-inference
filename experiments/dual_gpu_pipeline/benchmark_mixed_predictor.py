"""Paired old/new predictor timings at a fixed layer, checkpoint and precision."""

import argparse
import copy
import gc
import json
from pathlib import Path
import statistics

import torch
from transformers import AutoTokenizer

from benchmark_dual_gpu import check_equal, gpu_snapshot
from benchmark_early_predictor import predictor_timings
from benchmark_multidata_predictor import execute_block
from cuda_graph_inference import CUDAGraphGreedyInference, EagerGreedyInference
from dual_gpu_graph_inference import DualGPUGraphInference
from dual_gpu_inference import MODEL_PATH, sync_devices
from early_predictor import load_predictor
from multidata_predictor import make_model
from train_early_predictor import save_json


def records_for(root, split, group, per_dataset):
    records = []
    for shard in (0, 1):
        path = root / f"{split}_{group}_{shard}.json"
        if path.exists():
            records.extend(json.loads(path.read_text())["records"])
    # Stable source-ID ordering, independent of observed trajectories/accuracy.
    selected, counts = [], {}
    for record in sorted(records, key=lambda r: (r["dataset"], r["source_id"])):
        name = record["dataset"]
        if counts.get(name, 0) < per_dataset:
            selected.append(record)
            counts[name] = counts.get(name, 0) + 1
    if not selected:
        raise ValueError("missing collected records")
    return selected


def make_dual(base, tokenizer, checkpoint, max_seq_len):
    adapter = load_predictor(checkpoint, 17, 4096, "cuda:1", torch.bfloat16)
    return DualGPUGraphInference(copy.deepcopy(base), tokenizer, 17, 0.0,
                                 "cuda:0", "cuda:1", max_seq_len, "argmax", draft_adapter=adapter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "test"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--old-predictor", type=Path,
                        default=Path("results/multidata_predictor_20260923/run/predictor_layer17.pt"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 2:
        parser.error("expose exactly two idle GPUs")
    output = args.directory / f"performance_{args.phase}.json"
    if output.exists():
        parser.error("result already exists")
    torch.set_num_threads(4)
    for rank in (64, 128):
        assert json.loads((args.directory / f"training_rank{rank}.json").read_text())["completed"]
    selection = None
    if args.phase == "test":
        selection = json.loads((args.directory / "selection.json").read_text())
        assert selection["locked"]
        candidates = [selection["name"]]
        groups = [("test", "short", 512, 8, 3), ("long_test", "long", 4096, 4, 3)]
    else:
        candidates = [f"mixed_r{rank}_{objective}" for rank in (64, 128) for objective in ("ce", "ce_kl")]
        groups = [("validation", "short", 512, 4, 1), ("validation", "long", 4096, 4, 1)]
    report = {"phase": args.phase, "layer": 17, "checkpoint": 0, "mode": "argmax",
              "selection": selection, "completed": False, "blocks": [], "gpus_start": gpu_snapshot()}
    save_json(output, report)
    base = make_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    for split, group, max_seq_len, count, rounds in groups:
        records = records_for(args.directory, split, group, count)
        graph = CUDAGraphGreedyInference(base, "cuda:0", max_seq_len, 64)
        if args.phase == "test":
            eager = EagerGreedyInference(base, "cuda:0", max_seq_len, 64)
            seen = set()
            for record in records:
                if record["dataset"] in seen:
                    continue
                seen.add(record["dataset"])
                ids = tokenizer(record["prompt"], return_tensors="pt").input_ids.to("cuda:0")
                check_equal(torch.tensor(record["ids"]), eager.generate_ids(ids, len(record["ids"])).cpu(), "eager test reference")
            del eager
        old = make_dual(base, tokenizer, args.old_predictor, max_seq_len)
        for name in candidates:
            candidate = make_dual(base, tokenizer, args.directory / f"{name}.pt", max_seq_len)
            block = {"phase": split, "group": group, "candidate": name, "layer": 17,
                     "max_seq_len": max_seq_len, "records": []}
            report["blocks"].append(block)
            execute_block(base, graph, tokenizer, records,
                          [("old_r64_ce", old, "argmax", 0.0, 0), (name, candidate, "argmax", 0.0, 0)],
                          rounds, report, block, output)
            if args.phase == "test":
                block["predictor_timings"] = {"old_r64_ce": predictor_timings(old), name: predictor_timings(candidate)}
                save_json(output, report)
            del candidate
            gc.collect()
            sync_devices("cuda:0", "cuda:1")
            torch.cuda.empty_cache()
        del graph, old
        gc.collect()
        sync_devices("cuda:0", "cuda:1")
        torch.cuda.empty_cache()
    if args.phase == "select":
        scores = {}
        for name in candidates:
            ratios = [rows[name]["speedup"] for b in report["blocks"] if b["candidate"] == name
                      for rows in b["summary"]["datasets"].values()]
            scores[name] = statistics.mean(ratios)
        selected = max(scores, key=scores.get)
        selection = {"locked": True, "name": selected, "layer": 17, "checkpoint": 0, "mode": "argmax",
                     "validation_macro_speedups": scores,
                     "rule": "highest unweighted six-dataset macro end-to-end speedup; 4 validation prompts per dataset, one paired round; no layer/checkpoint tuning"}
        save_json(args.directory / "selection.json", selection)
        report["selection"] = selection
        print(f"LOCKED {selection}", flush=True)
    report["completed"], report["gpus_end"] = True, gpu_snapshot()
    save_json(output, report)


if __name__ == "__main__":
    main()
