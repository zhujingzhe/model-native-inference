"""Collect frozen-target trajectories and train proposal-only low-rank heads.

CUDA_VISIBLE_DEVICES=2 python train_early_predictor.py --output results/predictor_pilot
Only train/validation prompts are read by collection; test trajectories are not
used to fit parameters or choose epochs. Target weights are never optimized.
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
from early_predictor import LowRankPredictor


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def validate_prompts(prompts):
    groups = [prompts[key] for key in ("train", "validation", "test")]
    flat = [p for group in groups for p in group]
    if any(not group for group in groups) or len(set(flat)) != len(flat):
        raise ValueError("prompt splits must be nonempty and disjoint")


@torch.inference_mode()
def collect(model, tokenizer, prompts, layers, tokens, max_seq_len):
    width = model.model.config["hidden_size"]
    buffers = torch.empty(len(layers), width, device="cuda:0", dtype=torch.bfloat16)
    hooks = []
    for i, layer in enumerate(layers):
        def capture(module, args, output, index=i):
            buffers[index].copy_(output[0, -1])
        hooks.append(model.model.layers[layer - 1].register_forward_hook(capture))
    try:
        runner = CUDAGraphGreedyInference(model, "cuda:0", max_seq_len, tokens)
        dataset = {}
        for split in ("train", "validation"):
            features, targets, prompt_ids = [], [], []
            for pidx, prompt in enumerate(prompts[split]):
                ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
                runner._validate(ids, tokens)
                plen = ids.shape[1]
                logits = model(ids, runner.positions[:plen].view(1, -1), runner.cache)
                token = logits[:, -1].argmax(-1)
                states = torch.empty(tokens - 2, len(layers), width,
                                     device="cuda:0", dtype=torch.bfloat16)
                labels = torch.empty(tokens - 2, device="cuda:0", dtype=torch.long)
                # Exactly the positions where the online decoder may speculate:
                # exclude prefill's output and the last output (no reuse after it).
                for idx in range(1, tokens - 1):
                    pos = runner.positions[plen + idx - 1:plen + idx]
                    token = runner.replay(token.view(1, 1), pos, idx)
                    states[idx - 1].copy_(buffers)
                    labels[idx - 1].copy_(token[0])
                features.append(states.cpu())
                targets.append(labels.cpu())
                prompt_ids.extend([pidx] * len(labels))
                print(f"collect {split} {pidx + 1}/{len(prompts[split])}", flush=True)
            dataset[split] = {"hidden": torch.cat(features), "labels": torch.cat(targets),
                              "prompt_ids": torch.tensor(prompt_ids)}
        return dataset
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def evaluate(adapter, norm, head, hidden, labels, batch_size):
    deployed = copy.deepcopy(adapter).to(dtype=torch.bfloat16).eval()
    correct, loss_sum = 0, 0.0
    for start in range(0, len(labels), batch_size):
        x, y = hidden[start:start + batch_size], labels[start:start + batch_size]
        logits = head(norm(deployed(x)))
        correct += logits.argmax(-1).eq(y).sum().item()
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
    return {"accuracy": correct / len(labels), "correct": correct,
            "positions": len(labels), "cross_entropy": loss_sum / len(labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("predictor_pilot_prompts.json"))
    parser.add_argument("--layers", default="18,20,24")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory; existing results are not overwritten")
    if torch.cuda.device_count() != 1:
        parser.error("expose one idle GPU for collection/training")
    layers = [int(k) for k in args.layers.split(",")]
    if any(k < 1 or k >= 36 for k in layers) or args.tokens < 3:
        parser.error("layers must be within 1..35 and tokens >=3")
    prompts = json.loads(args.prompts.read_text())
    validate_prompts(prompts)
    torch.manual_seed(20260923)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    save_json(args.output / "prompts.json", prompts)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = {"settings": settings, "model": MODEL_PATH,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "reference": "frozen custom CleanQwen3 greedy; not a claim of HF equivalence",
              "training": "cross entropy against target greedy token; FP32 adapter parameters, BF16 autocast; best epoch by validation accuracy then CE",
              "layers": [], "completed": False}
    save_json(args.output / "training.json", report)
    started = time.perf_counter()
    model = CleanQwen3ForCausalLM(build_config()).to(device="cuda:0", dtype=torch.bfloat16)
    load_hf_weights(model, MODEL_PATH)
    model.eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    dataset = collect(model, tokenizer, prompts, layers, args.tokens, args.max_seq_len)
    # Save offline states for reproducibility; no full-vocabulary teacher logits.
    torch.save({"layers": layers, "data": dataset}, args.output / "states.pt")
    norm, head = model.model.norm, model.lm_head
    del model
    gc.collect()
    torch.cuda.empty_cache()
    report["collection_and_load_seconds"] = time.perf_counter() - started
    report["positions"] = {s: len(d["labels"]) for s, d in dataset.items()}
    for lidx, layer in enumerate(layers):
        torch.manual_seed(20260923 + layer)
        # Clone outside inference_mode so autograd may save input features.
        train_x = dataset["train"]["hidden"][:, lidx].to("cuda:0").clone()
        train_y = dataset["train"]["labels"].to("cuda:0").clone()
        val_x = dataset["validation"]["hidden"][:, lidx].to("cuda:0").clone()
        val_y = dataset["validation"]["labels"].to("cuda:0").clone()
        adapter = LowRankPredictor(train_x.shape[-1], args.rank).to("cuda:0")
        raw = evaluate(torch.nn.Identity(), norm, head, val_x, val_y, args.batch_size)
        row = {"split_layer": layer, "parameters": sum(p.numel() for p in adapter.parameters()),
               "raw_validation": raw, "epochs": []}
        report["layers"].append(row)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.01)
        best_key = (-1, float("-inf"))
        for epoch in range(1, args.epochs + 1):
            adapter.train()
            total_loss = 0.0
            order = torch.randperm(len(train_y), device="cuda:0")
            for indices in order.split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predicted = head(norm(adapter(train_x[indices])))
                    loss = F.cross_entropy(predicted.float(), train_y[indices])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(indices)
            metrics = evaluate(adapter, norm, head, val_x, val_y, args.batch_size)
            row["epochs"].append({"epoch": epoch, "train_ce": total_loss / len(train_y), **metrics})
            key = (metrics["accuracy"], -metrics["cross_entropy"])
            if key > best_key:
                best_key = key
                row["best_epoch"], row["best_validation"] = epoch, metrics
                torch.save({"split_layer": layer, "hidden_size": train_x.shape[-1],
                            "rank": args.rank, "model": MODEL_PATH, "epoch": epoch,
                            "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}},
                           args.output / f"predictor_layer{layer}.pt")
            save_json(args.output / "training.json", report)
            print(f"layer={layer} epoch={epoch}/{args.epochs} train_ce={total_loss / len(train_y):.4f} "
                  f"val={metrics['accuracy']:.4%} raw={raw['accuracy']:.4%}", flush=True)
        del adapter, optimizer, train_x, train_y, val_x, val_y
    report["seconds"] = time.perf_counter() - started
    report["completed"] = True
    save_json(args.output / "training.json", report)
    print(f"Completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()
