"""Fixed-layer native-teacher adaptation; validation selects, no test access.

The collected target is already final-normalized. Applying RMSNorm to it again
would change the teacher. Offline batched logits are NOT online hit-rate claims.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from early_predictor import LowRankPredictor
from vllm_migration.benchmark_native import MODEL, save


SEED = 20260926


def training_rows(record, data, layer):
    ids = record["ids"]
    n = len(ids) - 1
    if data["layer"] != layer or data["target"].shape != data["feature"].shape:
        raise ValueError("feature/target shape or layer mismatch")
    if data["feature"].shape != (n, 4096):
        raise ValueError("missing decode positions")
    if data["input_tokens"].tolist() != ids[:-1]:
        raise ValueError("decode input token alignment differs")
    start = len(record["input_ids"])
    if data["positions"].tolist() != list(range(start, start + n)):
        raise ValueError("decode position alignment differs")
    # Decode feature i consumes output[i] and predicts output[i+1]. The last
    # output cannot launch useful future work; exclude that final feature.
    return data["feature"][:-1], data["target"][:-1], torch.tensor(ids[1:-1])


def load_data(root, collection, split, device):
    records = [r for r in collection["records"] if r["split"] == split]
    expected = [r for r in collection["prepared"] if r["split"] == split]
    keys = lambda rows: [(r["dataset"], r["source_id"]) for r in rows]
    if not records or keys(records) != keys(expected):
        raise ValueError(f"incomplete {split} collection")
    features, targets, labels, prompt_ids = [], [], [], []
    for index, record in enumerate(records):
        data = torch.load(root / record["file"], map_location="cpu", weights_only=True)
        feature, target, y = training_rows(record, data, collection["layer"])
        features.append(feature)
        targets.append(target)
        labels.append(y)
        prompt_ids.extend([index] * len(y))
    return {"feature": torch.cat(features).to(device),
            "target": torch.cat(targets).to(device),
            "labels": torch.cat(labels).to(device),
            "prompt_ids": torch.tensor(prompt_ids), "records": records}


def load_output_weights(device):
    from safetensors import safe_open

    root = Path(MODEL)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((root / "config.json").read_text())
    weights = []
    for name in ("model.norm.weight", "lm_head.weight"):
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            weights.append(shard.get_tensor(name).to(device, dtype=torch.bfloat16))
    return *weights, config["rms_norm_eps"]


def norm(hidden, weight, eps):
    # Matches the installed vLLM IR's differentiable PyTorch RMSNorm definition.
    x = hidden.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return (x.to(weight.dtype) * weight).to(hidden.dtype)


def teacher_logits(normalized_target, head):
    return F.linear(normalized_target, head)


def loss_fn(logits, labels, teacher):
    ce = F.cross_entropy(logits.float(), labels)
    kl = F.kl_div(logits.float().log_softmax(-1),
                  teacher.float().log_softmax(-1), reduction="batchmean", log_target=True)
    return (ce + kl) * 0.5, ce.detach(), kl.detach()


@torch.inference_mode()
def evaluate(adapter, norm_weight, head, eps, data, batch_size):
    deployed = copy.deepcopy(adapter).to(dtype=torch.bfloat16).eval()
    predictions, teacher_ids, ce = [], [], 0.0
    for start in range(0, len(data["labels"]), batch_size):
        x = data["feature"][start:start + batch_size]
        y = data["labels"][start:start + batch_size]
        logits = F.linear(norm(deployed(x), norm_weight, eps), head)
        predictions.append(logits.argmax(-1).cpu())
        ce += F.cross_entropy(logits.float(), y, reduction="sum").item()
        teacher_ids.append(teacher_logits(data["target"][start:start + batch_size], head).argmax(-1).cpu())
    labels = data["labels"].cpu()
    correct = torch.cat(predictions).eq(labels)
    datasets, per_prompt = {}, []
    for index, record in enumerate(data["records"]):
        mask = data["prompt_ids"] == index
        row = {"dataset": record["dataset"], "source_id": record["source_id"],
               "positions": int(mask.sum()), "correct": int(correct[mask].sum())}
        per_prompt.append(row)
        aggregate = datasets.setdefault(record["dataset"], {"prompts": 0, "positions": 0, "correct": 0})
        aggregate["prompts"] += 1
        aggregate["positions"] += row["positions"]
        aggregate["correct"] += row["correct"]
    for row in datasets.values():
        row["accuracy"] = row["correct"] / row["positions"]
    return {"macro_accuracy": sum(r["accuracy"] for r in datasets.values()) / len(datasets),
            "cross_entropy": ce / len(labels), "datasets": datasets, "per_prompt": per_prompt,
            "offline_teacher_argmax_agreement": torch.cat(teacher_ids).eq(labels).float().mean().item()}


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    collection = json.loads((args.data / "collection.json").read_text())
    if not collection["completed"] or collection["layer"] != 18:
        raise ValueError("requires completed native layer-18 collection")
    if {r["split"] for r in collection["records"]} != {"train", "validation"}:
        raise ValueError("training accepts only train and validation")
    train = load_data(args.data, collection, "train", device)
    val = load_data(args.data, collection, "validation", device)
    norm_weight, head, eps = load_output_weights(device)
    checkpoint = torch.load(args.initial, map_location="cpu", weights_only=True)
    if (checkpoint["split_layer"], checkpoint["hidden_size"], checkpoint["rank"]) != (18, 4096, 128):
        raise ValueError("fixed layer/rank initial checkpoint required")
    adapter = LowRankPredictor(4096, 128).to(device)
    adapter.load_state_dict(checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.001, weight_decay=0.01)
    started = time.perf_counter()
    report = {"completed": False, "model": MODEL, "layer": 18, "rank": 128,
              "initial": str(args.initial), "collection": str(args.data), "seed": SEED,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "objective": "0.5 CE(native greedy labels) + 0.5 KL(native normalized teacher)",
              "epochs": args.epochs, "batch_size": args.batch_size, "lr": 0.001,
              "weight_decay": 0.01, "grad_clip": 1.0,
              "selection": "validation macro accuracy, then lower cross entropy; initial checkpoint eligible",
              "positions": {"train": len(train["labels"]), "validation": len(val["labels"])},
              "note": "offline BF16 batched prediction accuracy is not measured online pipeline hit rate",
              "results": []}
    path = args.output / "training.json"
    best_key, selected = None, None
    for epoch in range(args.epochs + 1):
        train_ce, train_kl = 0.0, 0.0
        if epoch:
            adapter.train()
            generator = torch.Generator(device=device).manual_seed(SEED + epoch)
            order = torch.randperm(len(train["labels"]), device=device, generator=generator)
            for indices in order.split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = F.linear(norm(adapter(train["feature"][indices]), norm_weight, eps), head)
                    with torch.no_grad():
                        teacher = teacher_logits(train["target"][indices], head)
                    loss, ce, kl = loss_fn(logits, train["labels"][indices], teacher)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                train_ce += ce.item() * len(indices)
                train_kl += kl.item() * len(indices)
        metrics = evaluate(adapter, norm_weight, head, eps, val, args.batch_size)
        row = {"epoch": epoch, "train_ce": train_ce / len(train["labels"]),
               "train_kl": train_kl / len(train["labels"]), "validation": metrics}
        report["results"].append(row)
        key = metrics["macro_accuracy"], -metrics["cross_entropy"]
        if best_key is None or key > best_key:
            best_key = key
            filename = f"predictor_epoch{epoch:02d}.pt"
            torch.save({"split_layer": 18, "hidden_size": 4096, "rank": 128,
                        "model": MODEL, "epoch": epoch, "objective": report["objective"],
                        "initial": str(args.initial), "native_collection": str(args.data),
                        "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}},
                       args.output / filename)
            selected = {"epoch": epoch, "checkpoint": str(args.output / filename),
                        "validation_macro_accuracy": key[0], "validation_cross_entropy": -key[1]}
            report["best"] = selected
        save(path, report)
        print(f"epoch={epoch} val_macro={key[0]:.5f} ce={-key[1]:.4f} "
              f"datasets={ {k: round(v['accuracy'], 4) for k,v in metrics['datasets'].items()} }", flush=True)
    report["completed"] = True
    report["seconds"] = time.perf_counter() - started
    save(path, report)
    save(args.output / "selection.json", {"locked": True, **selected,
                                         "criterion": report["selection"], "test_used": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path, default=Path("results/layer_checkpoint_search_20260923/predictor_layer18.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1 or args.batch_size < 1:
        parser.error("choose fresh output, epochs>=1 and batch-size>=1")
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one GPU")
    args.output.mkdir(parents=True)
    run(args)


if __name__ == "__main__":
    main()
