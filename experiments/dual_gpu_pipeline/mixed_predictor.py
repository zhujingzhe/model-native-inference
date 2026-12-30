"""Fixed-layer bilingual predictor ablation; target and inference engines untouched."""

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

from dual_gpu_inference import MODEL_PATH
from early_predictor import LowRankPredictor, load_predictor
from multidata_predictor import collect, make_model, SEED
from train_early_predictor import save_json


def state_path(root, split, group, shard):
    return root / f"{split}_{group}_{shard}.pt"


def selected_records(manifest, split, group, shard):
    return [r for i, r in enumerate(manifest[split]) if i % 2 == shard and r["length_group"] == group]


def collect_phase(args, manifest):
    if args.phase == "collect_test":
        assert json.loads((args.output / "selection.json").read_text())["locked"]
        splits = ("test", "long_test")
    else:
        splits = ("train", "validation")
    model = make_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    for split in splits:
        for group, size in manifest["cache_sizes"].items():
            records = selected_records(manifest, split, group, args.shard)
            if records:
                collect(model, tokenizer, records, [17, 36], size, 64,
                        state_path(args.output, split, group, args.shard))
                gc.collect()
                torch.cuda.empty_cache()


def load_split(root, split, device="cpu"):
    hidden, labels, prompt_ids, records = [], [], [], []
    for group in ("short", "long"):
        for shard in (0, 1):
            path = state_path(root, split, group, shard)
            if not path.exists():
                continue
            data = torch.load(path, map_location="cpu", weights_only=True)
            assert data["layers"] == [17, 36]
            hidden.append(data["hidden"])
            labels.append(data["labels"])
            prompt_ids.append(data["prompt_ids"] + len(records))
            records.extend(data["records"])
    if not records:
        raise ValueError(f"missing collection for {split}")
    return {"hidden": torch.cat(hidden).to(device), "labels": torch.cat(labels).to(device),
            "prompt_ids": torch.cat(prompt_ids), "records": records}


@torch.inference_mode()
def evaluate(adapter, norm, head, data):
    deployed = copy.deepcopy(adapter).to(device="cuda:0", dtype=torch.bfloat16).eval()
    predictions, ce = [], 0.0
    for start in range(0, len(data["labels"]), 64):
        x, y = data["hidden"][start:start + 64, 0], data["labels"][start:start + 64]
        logits = head(norm(deployed(x)))
        predictions.append(logits.argmax(-1).cpu())
        ce += F.cross_entropy(logits.float(), y, reduction="sum").item()
    correct = torch.cat(predictions).eq(data["labels"].cpu())
    rows, datasets = [], {}
    for pidx, record in enumerate(data["records"]):
        mask = data["prompt_ids"] == pidx
        row = {"dataset": record["dataset"], "source_id": record["source_id"],
               "positions": int(mask.sum()), "correct": int(correct[mask].sum())}
        rows.append(row)
        aggregate = datasets.setdefault(record["dataset"], {"prompts": 0, "positions": 0, "correct": 0})
        aggregate["prompts"] += 1
        aggregate["positions"] += row["positions"]
        aggregate["correct"] += row["correct"]
    for aggregate in datasets.values():
        aggregate["accuracy"] = aggregate["correct"] / aggregate["positions"]
    return {"macro_accuracy": sum(r["accuracy"] for r in datasets.values()) / len(datasets),
            "cross_entropy": ce / len(correct), "datasets": datasets, "per_prompt": rows}


def distillation_loss(logits, labels, teacher_logits=None):
    ce = F.cross_entropy(logits.float(), labels)
    if teacher_logits is None:
        return ce, ce.detach(), ce.detach() * 0
    kl = F.kl_div(logits.float().log_softmax(-1), teacher_logits.float().log_softmax(-1),
                  reduction="batchmean", log_target=True)
    return 0.5 * ce + 0.5 * kl, ce.detach(), kl.detach()


def train_phase(args, manifest):
    report_path = args.output / f"training_rank{args.rank}.json"
    if report_path.exists():
        raise ValueError("training report exists; use a fresh run")
    for split in ("train", "validation"):
        expected = len(manifest[split])
        actual = sum(len(json.loads(p.read_text())["records"]) for p in args.output.glob(f"{split}_*.json"))
        if expected != actual:
            raise ValueError(f"collection incomplete: {split} {actual}/{expected}")
    started = time.perf_counter()
    model = make_model()
    norm, head = model.model.norm, model.lm_head
    del model
    gc.collect()
    torch.cuda.empty_cache()
    train_data = load_split(args.output, "train", "cuda:0")
    val_data = load_split(args.output, "validation", "cuda:0")
    report = {"rank": args.rank, "layer": 17, "manifest": str(args.manifest),
              "seed": SEED + 17, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "settings": manifest["training_grid"], "results": [], "completed": False,
              "positions": {"train": len(train_data["labels"]), "validation": len(val_data["labels"])}}
    save_json(report_path, report)
    for objective in ("ce", "ce_kl"):
        name = f"mixed_r{args.rank}_{objective}"
        # Same initialization and minibatch order for both objectives at each rank.
        torch.manual_seed(SEED + 17)
        adapter = LowRankPredictor(4096, args.rank).to("cuda:0")
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.001, weight_decay=0.01)
        row = {"name": name, "rank": args.rank, "objective": objective, "epochs": []}
        report["results"].append(row)
        best_key = (-1, float("-inf"))
        for epoch in range(1, manifest["training_grid"]["epochs"] + 1):
            generator = torch.Generator(device="cuda:0").manual_seed(SEED + epoch)
            order = torch.randperm(len(train_data["labels"]), device="cuda:0", generator=generator)
            total_ce, total_kl = 0.0, 0.0
            for indices in order.split(64):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = head(norm(adapter(train_data["hidden"][indices, 0])))
                    teacher = None
                    if objective == "ce_kl":
                        with torch.no_grad():
                            teacher = head(norm(train_data["hidden"][indices, 1]))
                    loss, ce, kl = distillation_loss(logits, train_data["labels"][indices], teacher)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                total_ce += ce.item() * len(indices)
                total_kl += kl.item() * len(indices)
            metrics = evaluate(adapter, norm, head, val_data)
            row["epochs"].append({"epoch": epoch, "train_ce": total_ce / len(order), "train_kl": total_kl / len(order),
                                   **{k: v for k, v in metrics.items() if k != "per_prompt"}})
            key = (metrics["macro_accuracy"], -metrics["cross_entropy"])
            if key > best_key:
                best_key = key
                row["best_epoch"], row["validation"] = epoch, metrics
                torch.save({"split_layer": 17, "hidden_size": 4096, "rank": args.rank,
                            "model": MODEL_PATH, "epoch": epoch, "objective": objective,
                            "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}}, args.output / f"{name}.pt")
            save_json(report_path, report)
            print(f"{name} epoch={epoch} macro={metrics['macro_accuracy']:.4f} "
                  f"datasets={ {k: round(v['accuracy'], 4) for k, v in metrics['datasets'].items()} }", flush=True)
        del adapter, optimizer
    report["completed"], report["seconds"] = True, time.perf_counter() - started
    save_json(report_path, report)


def test_phase(args, manifest):
    selection = json.loads((args.output / "selection.json").read_text())
    assert selection["locked"]
    path = args.output / "accuracy_test.json"
    if path.exists():
        raise ValueError("test report exists")
    model = make_model()
    report = {"selection": selection, "completed": False, "results": []}
    candidates = {"old_r64_ce": args.old_predictor}
    candidates.update({f"mixed_r{rank}_{objective}": args.output / f"mixed_r{rank}_{objective}.pt"
                       for rank in (64, 128) for objective in ("ce", "ce_kl")})
    for split in ("test", "long_test"):
        data = load_split(args.output, split, "cuda:0")
        assert len(data["records"]) == len(manifest[split])
        for name, checkpoint in candidates.items():
            adapter = load_predictor(checkpoint, 17, 4096, "cuda:0", torch.bfloat16)
            metrics = evaluate(adapter, model.model.norm, model.lm_head, data)
            report["results"].append({"split": split, "name": name, **metrics})
            save_json(path, report)
            print(f"test {split} {name}: {metrics['macro_accuracy']:.4f}", flush=True)
        del data
        gc.collect()
        torch.cuda.empty_cache()
    report["completed"] = True
    save_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "collect_test", "train", "evaluate"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--rank", type=int, choices=(64, 128))
    parser.add_argument("--old-predictor", type=Path,
                        default=Path("results/multidata_predictor_20260923/run/predictor_layer17.pt"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one GPU")
    if args.phase.startswith("collect") and args.shard is None:
        parser.error("collection requires a shard")
    if args.phase == "train" and args.rank is None:
        parser.error("training requires a rank")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    if args.phase.startswith("collect"):
        collect_phase(args, manifest)
    elif args.phase == "train":
        train_phase(args, manifest)
    else:
        test_phase(args, manifest)


if __name__ == "__main__":
    main()
