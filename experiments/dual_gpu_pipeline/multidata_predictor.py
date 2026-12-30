"""Frozen-target layer scan on fixed public-dataset splits.

Train collects only train/validation. Evaluate is run after benchmark selection
is locked and never updates weights. All data collection is outside timing.
"""

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from clean_loader import load_hf_weights
from clean_model import CleanQwen3ForCausalLM
from cuda_graph_inference import CUDAGraphGreedyInference
from dual_gpu_inference import MODEL_PATH, build_config
from early_predictor import LowRankPredictor, load_predictor
from train_early_predictor import save_json


SEED = 20260923
THRESHOLDS = (0.0, 0.3, 0.5, 0.7, 0.9)


def make_model():
    torch.manual_seed(SEED)
    model = CleanQwen3ForCausalLM(build_config()).to(device="cuda:0", dtype=torch.bfloat16)
    load_hf_weights(model, MODEL_PATH)
    return model.eval().requires_grad_(False)


def eos_tokens(tokenizer):
    config = json.loads((Path(MODEL_PATH) / "generation_config.json").read_text())
    ids = config.get("eos_token_id", tokenizer.eos_token_id)
    return set(ids if isinstance(ids, list) else [ids])


@torch.inference_mode()
def collect(model, tokenizer, records, layers, max_seq_len, tokens, output):
    if output.exists():
        print(f"reuse collected {output}", flush=True)
        return torch.load(output, map_location="cpu", weights_only=True)
    buffers = torch.empty(len(layers), 4096, dtype=torch.bfloat16, device="cuda:0")
    hooks = []
    for idx, layer in enumerate(layers):
        def capture(module, args, result, index=idx):
            buffers[index].copy_(result[0, -1])
        hooks.append(model.model.layers[layer - 1].register_forward_hook(capture))
    features, labels, prompt_ids, metadata = [], [], [], []
    eos = eos_tokens(tokenizer)
    try:
        runner = CUDAGraphGreedyInference(model, "cuda:0", max_seq_len, tokens)
        for pidx, record in enumerate(records):
            ids = tokenizer(record["prompt"], return_tensors="pt").input_ids.to("cuda:0")
            runner._validate(ids, tokens)
            plen = ids.shape[1]
            logits = model(ids, runner.positions[:plen].view(1, -1), runner.cache)
            token = logits[:, -1].argmax(-1)
            first = int(token.item())
            states = torch.empty(tokens - 1, len(layers), 4096, dtype=torch.bfloat16, device="cuda:0")
            output_ids = [first]
            # Stop at EOS; never use padding or post-EOS positions as examples.
            for idx in range(1, tokens):
                if output_ids[-1] in eos:
                    break
                token = runner.replay(token.view(1, 1), runner.positions[plen + idx - 1:plen + idx], idx)
                states[idx - 1].copy_(buffers)
                output_ids.append(int(token.item()))
            eligible = max(0, len(output_ids) - 2)
            features.append(states[:eligible].cpu())
            labels.extend(output_ids[1:1 + eligible])
            prompt_ids.extend([pidx] * eligible)
            metadata.append({**record, "ids": output_ids, "positions": eligible,
                             "terminated_eos": output_ids[-1] in eos, "prompt_index": pidx})
            if (pidx + 1) % 8 == 0 or pidx + 1 == len(records):
                print(f"collect {output.stem}: {pidx + 1}/{len(records)}", flush=True)
        result = {"layers": layers, "max_seq_len": max_seq_len, "tokens": tokens,
                  "hidden": torch.cat(features), "labels": torch.tensor(labels),
                  "prompt_ids": torch.tensor(prompt_ids), "records": metadata}
        torch.save(result, output)
        save_json(output.with_suffix(".json"), {k: v for k, v in result.items() if k not in ("hidden", "labels", "prompt_ids")})
        return result
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def evaluate(adapter, norm, head, hidden, labels, data, batch_size=64):
    deployed = copy.deepcopy(adapter).to(device=hidden.device, dtype=torch.bfloat16).eval()
    predictions, confidences = [], []
    loss = 0.0
    for start in range(0, len(labels), batch_size):
        x, y = hidden[start:start + batch_size], labels[start:start + batch_size]
        logits = head(norm(deployed(x)))
        confidence, predicted = logits.softmax(-1).max(-1)
        predictions.append(predicted.cpu())
        confidences.append(confidence.float().cpu())
        loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
    predicted, confidence = torch.cat(predictions), torch.cat(confidences)
    correct = predicted.eq(labels.cpu())
    rows = []
    for pidx, record in enumerate(data["records"]):
        mask = data["prompt_ids"] == pidx
        count = int(mask.sum())
        row = {"dataset": record["dataset"], "source_id": record["source_id"],
               "positions": count, "correct": int(correct[mask].sum()), "gates": []}
        for threshold in THRESHOLDS:
            accepted = mask & (confidence >= threshold)
            row["gates"].append({"threshold": threshold, "attempts": int(accepted.sum()),
                                  "hits": int((correct & accepted).sum())})
        rows.append(row)
    datasets = {}
    for name in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == name]
        count = sum(r["positions"] for r in subset)
        hits = sum(r["correct"] for r in subset)
        datasets[name] = {"prompts": len(subset), "positions": count, "correct": hits,
                          "accuracy": hits / count if count else None, "gates": []}
        for idx, threshold in enumerate(THRESHOLDS):
            attempts = sum(r["gates"][idx]["attempts"] for r in subset)
            accepted_hits = sum(r["gates"][idx]["hits"] for r in subset)
            datasets[name]["gates"].append({"threshold": threshold, "coverage": attempts / count if count else 0,
                                           "accuracy": accepted_hits / attempts if attempts else None,
                                           "effective_hit_rate": accepted_hits / count if count else 0})
    valid = [r["accuracy"] for r in datasets.values() if r["accuracy"] is not None]
    return {"macro_accuracy": sum(valid) / len(valid), "cross_entropy": loss / len(labels),
            "datasets": datasets, "per_prompt": rows}


def train(args, manifest):
    report_path = args.output / "training.json"
    if report_path.exists():
        raise ValueError("training report exists; use a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    layers = list(range(16, 33))
    report = {"layers": layers, "rank": 64, "epochs": args.epochs, "batch_size": 64,
              "lr": 0.001, "seed": SEED, "model": MODEL_PATH, "manifest": str(args.manifest),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "selection": "best validation dataset-macro token agreement, then lower pooled CE",
              "results": [], "completed": False}
    save_json(report_path, report)
    started = time.perf_counter()
    model = make_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    train_data = collect(model, tokenizer, manifest["train"], layers, 512, 64, args.output / "train_states.pt")
    val_data = collect(model, tokenizer, manifest["validation"], layers, 512, 64, args.output / "validation_states.pt")
    norm, head = model.model.norm, model.lm_head
    del model
    gc.collect()
    torch.cuda.empty_cache()
    # Move all features once; fit one independent, equally sized adapter per layer.
    train_hidden = train_data.pop("hidden").to("cuda:0").clone()
    val_hidden = val_data.pop("hidden").to("cuda:0").clone()
    train_y = train_data["labels"].to("cuda:0").clone()
    val_y = val_data["labels"].to("cuda:0").clone()
    report["positions"] = {"train": len(train_y), "validation": len(val_y)}
    report["collection_seconds_including_load"] = time.perf_counter() - started
    for lidx, layer in enumerate(layers):
        torch.manual_seed(SEED + layer)
        x, vx = train_hidden[:, lidx].contiguous(), val_hidden[:, lidx].contiguous()
        adapter = LowRankPredictor(4096, 64).to("cuda:0")
        row = {"layer": layer, "raw": evaluate(torch.nn.Identity(), norm, head, vx, val_y, val_data), "epochs": []}
        report["results"].append(row)
        best_key = (-1, float("-inf"))
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.001, weight_decay=0.01)
        for epoch in range(1, args.epochs + 1):
            train_loss = 0.0
            order = torch.randperm(len(train_y), device="cuda:0")
            for indices in order.split(64):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = head(norm(adapter(x[indices])))
                    loss = F.cross_entropy(logits.float(), train_y[indices])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(indices)
            metrics = evaluate(adapter, norm, head, vx, val_y, val_data)
            row["epochs"].append({"epoch": epoch, "train_ce": train_loss / len(train_y),
                                   **{k: v for k, v in metrics.items() if k != "per_prompt"}})
            key = (metrics["macro_accuracy"], -metrics["cross_entropy"])
            if key > best_key:
                best_key = key
                row["best_epoch"], row["trained"] = epoch, metrics
                torch.save({"split_layer": layer, "hidden_size": 4096, "rank": 64,
                            "model": MODEL_PATH, "epoch": epoch,
                            "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}},
                           args.output / f"predictor_layer{layer}.pt")
            save_json(report_path, report)
            print(f"train layer={layer} epoch={epoch}/{args.epochs} "
                  f"macro={metrics['macro_accuracy']:.4f} raw={row['raw']['macro_accuracy']:.4f}", flush=True)
        del adapter, optimizer, x, vx
    report["completed"], report["seconds"] = True, time.perf_counter() - started
    save_json(report_path, report)


def evaluate_test(args, manifest):
    selection = json.loads((args.output / "selection.json").read_text())
    if not selection["locked"]:
        raise ValueError("must lock validation selection before test evaluation")
    path = args.output / "accuracy_test.json"
    if path.exists():
        raise ValueError("test report already exists")
    layers = list(range(16, 33))
    model = make_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    report = {"selection": selection, "results": [], "completed": False}
    for split, max_seq_len in (("test", 512), ("long_test", 4096)):
        data = collect(model, tokenizer, manifest[split], layers, max_seq_len, 64,
                       args.output / f"{split}_states.pt")
        hidden = data.pop("hidden").to("cuda:0")
        labels = data["labels"].to("cuda:0")
        for idx, layer in enumerate(layers):
            adapter = load_predictor(args.output / f"predictor_layer{layer}.pt", layer, 4096, "cuda:0", torch.bfloat16)
            x = hidden[:, idx].contiguous()
            row = {"split": split, "layer": layer,
                   "raw": evaluate(torch.nn.Identity(), model.model.norm, model.lm_head, x, labels, data),
                   "trained": evaluate(adapter, model.model.norm, model.lm_head, x, labels, data)}
            report["results"].append(row)
            save_json(path, report)
            print(f"test accuracy split={split} layer={layer} macro={row['trained']['macro_accuracy']:.4f}", flush=True)
        del hidden, labels, data, x, adapter
        gc.collect()
        torch.cuda.empty_cache()
    report["completed"] = True
    save_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("expose one idle GPU")
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text())
    (train if args.phase == "train" else evaluate_test)(args, manifest)


if __name__ == "__main__":
    main()
