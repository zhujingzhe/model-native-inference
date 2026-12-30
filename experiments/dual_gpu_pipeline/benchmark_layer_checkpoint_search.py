"""Joint validation search over layers 14--20 and speculative stop checkpoints."""

import argparse
import copy
import gc
import json
from pathlib import Path
import statistics

import torch
from transformers import AutoTokenizer

from benchmark_dual_gpu import check_equal, gpu_snapshot
from benchmark_mixed_predictor import records_for
from benchmark_multidata_predictor import execute_block
from cuda_graph_inference import CUDAGraphGreedyInference, EagerGreedyInference
from dual_gpu_graph_inference import DualGPUGraphInference
from dual_gpu_inference import MODEL_PATH, sync_devices
from early_predictor import load_predictor
from layer_checkpoint_search import LAYERS, predictor_path
from multidata_predictor import make_model
from train_early_predictor import save_json


def name_for(layer, checkpoint):
    return f"L{layer}_C{checkpoint}"


def spec_for(name):
    layer, checkpoint = name.split("_")
    return {"layer": int(layer[1:]), "checkpoint": int(checkpoint[1:])}


def macro_scores(blocks):
    scores = {}
    for block in blocks:
        for rows in block["summary"]["datasets"].values():
            for name, row in rows.items():
                if name != "single_graph":
                    scores.setdefault(name, []).append(row["speedup"])
    return {name: statistics.mean(values) for name, values in scores.items()}


def make_dual(base, tokenizer, root, layer, size):
    adapter = load_predictor(predictor_path(root, layer), layer, 4096, "cuda:1", torch.bfloat16)
    return DualGPUGraphInference(copy.deepcopy(base), tokenizer, layer, 0.0,
                                 "cuda:0", "cuda:1", size, "argmax", draft_adapter=adapter)


def release():
    gc.collect()
    sync_devices("cuda:0", "cuda:1")
    torch.cuda.empty_cache()


def search(root, manifest, base, tokenizer, report, output):
    for group, size in manifest["cache_sizes"].items():
        records = records_for(root, "validation", group, 2)
        graph = CUDAGraphGreedyInference(base, "cuda:0", size, 64)
        for layer in LAYERS:
            runner = make_dual(base, tokenizer, root, layer, size)
            cases = []
            for checkpoint in manifest["checkpoints"][str(layer)]:
                if checkpoint:
                    runner.prepare_speculation_checkpoint(checkpoint)
                cases.append((name_for(layer, checkpoint), runner, "argmax", 0.0, checkpoint))
            block = {"phase": "scan", "layer": layer, "group": group, "records": [], "max_seq_len": size}
            report["blocks"].append(block)
            execute_block(base, graph, tokenizer, records, cases, 1, report, block, output)
            del cases, runner
            release()
        del graph
        release()
    scores = macro_scores(report["blocks"])
    ranked = sorted(scores, key=scores.get, reverse=True)
    finalists = list(dict.fromkeys(ranked[:3] + ["L17_C0"]))
    report["scan_macro_speedups"], report["finalists"] = scores, finalists
    save_json(output, report)
    print(f"FINALISTS {finalists}", flush=True)
    for group, size in manifest["cache_sizes"].items():
        records = records_for(root, "validation", group, 8)
        graph = CUDAGraphGreedyInference(base, "cuda:0", size, 64)
        runners, cases = {}, []
        for name in finalists:
            spec = spec_for(name)
            layer, checkpoint = spec["layer"], spec["checkpoint"]
            if layer not in runners:
                runners[layer] = make_dual(base, tokenizer, root, layer, size)
            runner = runners[layer]
            if checkpoint:
                runner.prepare_speculation_checkpoint(checkpoint)
            cases.append((name, runner, "argmax", 0.0, checkpoint))
        block = {"phase": "confirm", "layer": "finalists", "group": group, "records": [], "max_seq_len": size}
        report["blocks"].append(block)
        execute_block(base, graph, tokenizer, records, cases, 2, report, block, output)
        del cases, runners, runner, graph
        release()
    scores = macro_scores([b for b in report["blocks"] if b["phase"] == "confirm"])
    chosen = max(scores, key=scores.get)
    selection = {"locked": True, "name": chosen, **spec_for(chosen), "mode": "argmax",
                 "rank": 128, "objective": "ce_kl", "validation_macro_speedups": scores,
                 "reference": "L17_C0", "rule": manifest["search"]}
    report["selection"] = selection
    save_json(root / "selection.json", selection)
    print(f"LOCKED {selection}", flush=True)


def test(root, manifest, base, tokenizer, report, output, *, measure_decode=False):
    selection = json.loads((root / "selection.json").read_text())
    assert selection["locked"]
    report["selection"] = selection
    for split, group, size, per_dataset in (("test", "short", 512, 8), ("long_test", "long", 4096, 4)):
        records = records_for(root, split, group, per_dataset)
        graph = CUDAGraphGreedyInference(base, "cuda:0", size, 64)
        eager = EagerGreedyInference(base, "cuda:0", size, 64)
        seen = set()
        for record in records:
            if record["dataset"] not in seen:
                seen.add(record["dataset"])
                ids = tokenizer(record["prompt"], return_tensors="pt").input_ids.to("cuda:0")
                check_equal(torch.tensor(record["ids"]), eager.generate_ids(ids, len(record["ids"])).cpu(), "eager test reference")
        del eager
        reference = make_dual(base, tokenizer, root, 17, size)
        selected = reference if selection["layer"] == 17 else make_dual(base, tokenizer, root, selection["layer"], size)
        if selection["checkpoint"]:
            selected.prepare_speculation_checkpoint(selection["checkpoint"])
        cases = [("reference17", reference, "argmax", 0.0, 0),
                 ("selected", selected, "argmax", 0.0, selection["checkpoint"])]
        if selection["checkpoint"]:
            cases.append(("selected_full_front", selected, "argmax", 0.0, 0))
        block = {"phase": split, "layer": selection["layer"], "checkpoint": selection["checkpoint"],
                 "group": group, "max_seq_len": size, "records": []}
        report["blocks"].append(block)
        execute_block(base, graph, tokenizer, records, cases, 3, report, block, output,
                      measure_decode=measure_decode)
        del cases, selected, reference, graph
        release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "test", "decode"),
                        help="decode repeats the locked test with separate P/D timing, without re-selection")
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 2:
        parser.error("expose exactly two idle GPUs")
    output = args.directory / f"performance_{args.phase}.json"
    if output.exists():
        parser.error("result exists; do not overwrite")
    manifest = json.loads((args.directory / "manifest.json").read_text())
    for layer in LAYERS:
        assert json.loads((args.directory / f"training_layer{layer}.json").read_text())["completed"]
    torch.set_num_threads(4)
    report = {"completed": False, "blocks": [], "gpus_start": gpu_snapshot(), "phase": args.phase}
    if args.phase == "decode":
        report["timing"] = {"total": "separate uninstrumented wall P+D run",
                            "phases": "wall P/D run with one synchronized first-token boundary",
                            "decode_tokens": "output_tokens - 1",
                            "speedup": "sum(single_graph decode seconds) / sum(candidate decode seconds)",
                            "selection": "reuse locked selection and original test prompts; no new tuning",
                            "reference": "custom CleanQwen3 BF16 greedy, not vLLM or official-model equivalence"}
    save_json(output, report)
    base = make_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if args.phase == "select":
        search(args.directory, manifest, base, tokenizer, report, output)
    else:
        test(args.directory, manifest, base, tokenizer, report, output, measure_decode=args.phase == "decode")
    report["completed"], report["gpus_end"] = True, gpu_snapshot()
    save_json(output, report)


if __name__ == "__main__":
    main()
