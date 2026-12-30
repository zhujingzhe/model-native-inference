"""Train layer-specific bilingual predictors and freeze fresh search holdouts."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random
import time
import zipfile

import torch
from transformers import AutoTokenizer

from cuda_graph_inference import build_cache
from dual_gpu_inference import MODEL_PATH
from early_predictor import LowRankPredictor, load_predictor
from mixed_predictor import distillation_loss, evaluate, selected_records, state_path
from multidata_predictor import SEED, collect, make_model
from prepare_mixed_predictor import normalized
from prepare_predictor_datasets import read_jsonl
from train_early_predictor import save_json

LAYERS = list(range(14, 21))
CAPTURE_LAYERS = LAYERS + [36]
PREVIOUS = Path("results/mixed_predictor_20260923")
ORIGINAL = Path("results/multidata_predictor_20260923")


def checkpoint_candidates(layer):
    # Coarse checkpoints plus a dense scan near the expected validation window.
    center = max(1, min(layer - 1, 34 - layer))
    return sorted({0, 4, 8, 12, max(1, center - 2), center, min(layer - 1, center + 2)})


def predictor_path(root, layer):
    return PREVIOUS / "run/mixed_r128_ce_kl.pt" if layer == 17 else root / f"predictor_layer{layer}.pt"


def prepare(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError("choose a fresh experiment directory")
    root.mkdir(parents=True, exist_ok=True)
    old = json.loads((PREVIOUS / "data/manifest.json").read_text())
    original = json.loads((ORIGINAL / "data/manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    manifest = {"layers": LAYERS, "rank": 128, "objective": "0.5 CE + 0.5 full-vocabulary KL(target || predictor), T=1",
                "epochs": 6, "batch_size": 64, "lr": 0.001, "seed": SEED,
                "tokens": 64, "cache_sizes": old["cache_sizes"], "sources": old["sources"],
                "previous": str(PREVIOUS), "train": old["train"], "validation": old["validation"],
                "test": [], "long_test": [], "eligible_counts": {},
                "checkpoints": {str(layer): checkpoint_candidates(layer) for layer in LAYERS},
                "search": "7 layers, checkpoint grid, 2 validation prompts per dataset; top 3 configurations plus K17/C0 confirmed on 8 validation prompts per dataset for 2 rounds; lock highest six-dataset macro speedup",
                "test_policy": "new source IDs, prompts and available instruction/context groups disjoint from both preceding runs; GSM8K/MBPP official test boundaries; test performance 8 short or 4 long prompts per dataset, 3 paired rounds",
                "collection": "replay previously generated target token IDs through prefix 0:20; capture 14:20; assert every layer17 hidden value equals old cache; reuse final-layer teacher states",
                "reference": "frozen custom CleanQwen3 greedy BF16; unchanged inference engines"}
    blocked_keys, blocked_prompts = set(), set()
    for prior in (original, old):
        for split in ("train", "validation", "test", "long_test"):
            for r in prior[split]:
                source = "dolly" if r["dataset"] == "dolly_long_en" else r["dataset"]
                blocked_keys.add((source, r["source_id"]))
                blocked_prompts.add(normalized(r["prompt"]))
    seen_groups, seen_contexts = set(), set()

    def pick(name, rows, count, split, lo=1, hi=448):
        rows = list(rows)
        source = "dolly" if name == "dolly_long_en" else name
        # Reserve complete groups/contexts of old examples before taking new IDs.
        for sid, prompt, group, context in rows:
            if (source, str(sid)) in blocked_keys:
                seen_groups.add(normalized(group))
                if context.strip():
                    seen_contexts.add(normalized(context))
        pool = []
        for sid, prompt, group, context in rows:
            key, text, group, context = (source, str(sid)), normalized(prompt), normalized(group), normalized(context)
            if key in blocked_keys or text in blocked_prompts or group in seen_groups or (context and context in seen_contexts):
                continue
            length = len(tokenizer.encode(prompt))
            if not lo <= length <= hi:
                continue
            blocked_keys.add(key)
            blocked_prompts.add(text)
            seen_groups.add(group)
            if context:
                seen_contexts.add(context)
            pool.append({"dataset": name, "source_id": str(sid), "prompt": prompt,
                         "prompt_tokens": length, "category": name,
                         "length_group": "short" if hi == 448 else "long", "origin": "fresh_layer_search_test"})
        random.Random(SEED + 2 + len(pool)).shuffle(pool)
        manifest["eligible_counts"][name] = len(pool)
        if name == "multifieldqa_en":
            count = min(count, len(pool))  # Small finite pool; report actual count.
            if count < 4:
                manifest["excluded_test_datasets"] = {name: {"fresh_document_groups": count,
                    "reason": "fewer than 4 unseen eligible context groups remain after both previous runs; omitted, not replaced with old tests"}}
                return
        if len(pool) < count or count < 4:
            raise ValueError(f"insufficient fresh {name}: {len(pool)}, requested {count}")
        manifest[split].extend(pool[:count])

    data = ORIGINAL / "data"
    gsm = read_jsonl((data / "gsm_test.jsonl").read_bytes())
    pick("gsm8k", ((f"test:{i}", r["question"], r["question"], "") for i, r in enumerate(gsm)), 64, "test")
    mbpp = read_jsonl((data / "mbpp.jsonl").read_bytes())
    pick("mbpp", ((r["task_id"], r["text"], r["text"], "") for r in mbpp if 11 <= r["task_id"] <= 510), 64, "test")
    dolly = read_jsonl((data / "dolly.jsonl").read_bytes())
    def dolly_rows():
        for i, r in enumerate(dolly):
            yield i, r["instruction"] + ("\n\nContext:\n" + r["context"] if r["context"].strip() else ""), r["instruction"], r["context"]
    pick("dolly", dolly_rows(), 64, "test")
    pick("dolly_long_en", dolly_rows(), 32, "long_test", 512, 4032)
    alpaca = json.loads((PREVIOUS / "data/alpaca_zh.json").read_text())
    pick("alpaca_zh", ((i, r["instruction"] + ("\n\n输入：\n" + r["input"] if r.get("input", "").strip() else ""), r["instruction"], r.get("input", "")) for i, r in enumerate(alpaca)), 64, "test")
    cmrc = json.loads((PREVIOUS / "data/cmrc_zh.json").read_text())
    def cmrc_rows():
        for article in cmrc["data"]:
            for paragraph in article["paragraphs"]:
                for qa in paragraph["qas"]:
                    yield qa["id"], "请根据以下材料回答问题。\n\n" + paragraph["context"] + "\n\n" + qa["question"], paragraph["context"], paragraph["context"]
    pick("cmrc_long_zh", cmrc_rows(), 32, "long_test", 512, 4032)
    with zipfile.ZipFile(data / "longbench.zip") as archive:
        for name in ("multifieldqa_en", "multifieldqa_zh"):
            member = next(n for n in archive.namelist() if n.endswith("/" + name + ".jsonl") or n == name + ".jsonl")
            rows = []
            for i, r in enumerate(read_jsonl(archive.read(member))):
                prefix = "请根据以下材料回答问题。\n\n" if name.endswith("zh") else "Answer the question using the following material.\n\n"
                rows.append((r.get("_id", i), prefix + r["context"] + "\n\n" + r["input"], r["context"], r["context"]))
            pick(name, rows, 8 if name.endswith("en") else 16, "long_test", 512, 4032)
    manifest["counts"] = {s: dict(Counter(r["dataset"] for r in manifest[s])) for s in ("train", "validation", "test", "long_test")}
    save_json(root / "manifest.json", manifest)
    prior_training = json.loads((PREVIOUS / "run/training_rank128.json").read_text())
    row = next(r for r in prior_training["results"] if r["objective"] == "ce_kl")
    save_json(root / "training_layer17.json", {"completed": True, "layer": 17, "rank": 128, "reused": True,
                                               "checkpoint": str(predictor_path(root, 17)), "result": row})
    print(json.dumps(manifest["counts"], ensure_ascii=False), flush=True)


@torch.inference_mode()
def collect_prefix(model, tokenizer, previous, output):
    """Exact sequential decode on cached target IDs, never batched teacher forcing."""
    if output.exists():
        print(f"reuse {output}", flush=True)
        return
    source = torch.load(previous, map_location="cpu", weights_only=True)
    assert source["layers"] == [17, 36]
    cache = build_cache(model, "cuda:0", source["max_seq_len"])
    positions = torch.arange(source["max_seq_len"], device="cuda:0").view(-1, 1)
    buffers = torch.empty(len(LAYERS), 4096, dtype=torch.bfloat16, device="cuda:0")
    static_ids = torch.zeros(1, 1, dtype=torch.long, device="cuda:0")
    static_pos = torch.zeros(1, 1, dtype=torch.long, device="cuda:0")
    hooks = []
    for idx, layer in enumerate(LAYERS):
        def capture(module, args, result, index=idx):
            buffers[index].copy_(result[0, -1])
        hooks.append(model.model.layers[layer - 1].register_forward_hook(capture))
    features, offset = [], 0
    try:
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                model(static_ids, static_pos, cache, end_layer=20)
        torch.cuda.current_stream().wait_stream(warm)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            model(static_ids, static_pos, cache, end_layer=20)
        for pidx, record in enumerate(source["records"]):
            ids = tokenizer(record["prompt"], return_tensors="pt").input_ids.to("cuda:0")
            plen, count = ids.shape[1], record["positions"]
            model(ids, positions[:plen].view(1, -1), cache, end_layer=20)
            tokens = torch.tensor(record["ids"], device="cuda:0")
            states = torch.empty(count, len(LAYERS), 4096, dtype=torch.bfloat16, device="cuda:0")
            for index in range(count):
                static_ids.copy_(tokens[index:index + 1].view(1, 1))
                static_pos.copy_(positions[plen + index:plen + index + 1])
                graph.replay()
                states[index].copy_(buffers)
            states = states.cpu()
            reference = source["hidden"][offset:offset + count]
            if not torch.equal(states[:, LAYERS.index(17)], reference[:, 0]):
                raise RuntimeError(f"layer17 hidden differs from original full-model decode: {record['source_id']}")
            if source["labels"][offset:offset + count].tolist() != record["ids"][1:1 + count]:
                raise RuntimeError("cached label alignment differs")
            features.append(torch.cat((states, reference[:, 1:2]), dim=1))
            offset += count
            if (pidx + 1) % 32 == 0 or pidx + 1 == len(source["records"]):
                print(f"prefix {output.stem}: {pidx + 1}/{len(source['records'])}, layer17 exact", flush=True)
        assert offset == len(source["labels"])
        result = {**source, "hidden": torch.cat(features), "layers": CAPTURE_LAYERS,
                  "reused_target_trajectory": str(previous), "layer17_hidden_exact": True}
        torch.save(result, output)
        save_json(output.with_suffix(".json"), {k: v for k, v in result.items() if k not in ("hidden", "labels", "prompt_ids")})
    finally:
        for hook in hooks:
            hook.remove()


def collect_phase(args, manifest):
    model = make_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if args.phase == "collect_test":
        assert json.loads((args.output / "selection.json").read_text())["locked"]
        for split in ("test", "long_test"):
            for group, size in manifest["cache_sizes"].items():
                records = selected_records(manifest, split, group, args.shard)
                if records:
                    collect(model, tokenizer, records, CAPTURE_LAYERS, size, 64, state_path(args.output, split, group, args.shard))
                    gc.collect()
                    torch.cuda.empty_cache()
    else:
        for split in ("train", "validation"):
            for group in ("short", "long"):
                collect_prefix(model, tokenizer, state_path(PREVIOUS / "run", split, group, args.shard),
                               state_path(args.output, split, group, args.shard))
                gc.collect()
                torch.cuda.empty_cache()


def load_data(root, split, device="cuda:0"):
    hidden, labels, prompt_ids, records = [], [], [], []
    for group in ("short", "long"):
        for shard in (0, 1):
            path = state_path(root, split, group, shard)
            if not path.exists():
                continue
            data = torch.load(path, map_location="cpu", weights_only=True)
            assert data["layers"] == CAPTURE_LAYERS
            hidden.append(data["hidden"])
            labels.append(data["labels"])
            prompt_ids.append(data["prompt_ids"] + len(records))
            records.extend(data["records"])
    return {"hidden": torch.cat(hidden).to(device), "labels": torch.cat(labels).to(device),
            "prompt_ids": torch.cat(prompt_ids), "records": records}


def layer_view(data, layer):
    # evaluate() expects the proposal feature in column 0.
    return {**data, "hidden": data["hidden"][:, LAYERS.index(layer):LAYERS.index(layer) + 1]}


def train(args, manifest):
    model = make_model()
    norm, head = model.model.norm, model.lm_head
    del model
    gc.collect()
    torch.cuda.empty_cache()
    data = load_data(args.output, "train")
    validation = load_data(args.output, "validation")
    assert len(data["records"]) == len(manifest["train"])
    assert len(validation["records"]) == len(manifest["validation"])
    for layer in args.layers:
        if layer == 17:
            continue
        path = args.output / f"training_layer{layer}.json"
        if path.exists():
            raise ValueError(f"training report exists: {path}")
        torch.manual_seed(SEED + layer)
        adapter = LowRankPredictor(4096, 128).to("cuda:0")
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.001, weight_decay=0.01)
        row = {"epochs": [], "objective": "ce_kl"}
        report = {"completed": False, "layer": layer, "rank": 128, "reused": False, "result": row}
        best, started = (-1, float("-inf")), time.perf_counter()
        x = data["hidden"][:, LAYERS.index(layer)]
        for epoch in range(1, 7):
            generator = torch.Generator(device="cuda:0").manual_seed(SEED + epoch)
            order = torch.randperm(len(data["labels"]), device="cuda:0", generator=generator)
            total_ce, total_kl = 0.0, 0.0
            for indices in order.split(64):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = head(norm(adapter(x[indices])))
                    with torch.no_grad():
                        teacher = head(norm(data["hidden"][indices, -1]))
                    loss, ce, kl = distillation_loss(logits, data["labels"][indices], teacher)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                optimizer.step()
                total_ce += ce.item() * len(indices)
                total_kl += kl.item() * len(indices)
            metrics = evaluate(adapter, norm, head, layer_view(validation, layer))
            row["epochs"].append({"epoch": epoch, "train_ce": total_ce / len(order), "train_kl": total_kl / len(order),
                                   **{k: v for k, v in metrics.items() if k != "per_prompt"}})
            key = (metrics["macro_accuracy"], -metrics["cross_entropy"])
            if key > best:
                best = key
                row["best_epoch"], row["validation"] = epoch, metrics
                torch.save({"split_layer": layer, "hidden_size": 4096, "rank": 128,
                            "epoch": epoch, "model": MODEL_PATH, "objective": "ce_kl",
                            "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}}, predictor_path(args.output, layer))
            save_json(path, report)
            print(f"layer={layer} epoch={epoch} validation_macro={metrics['macro_accuracy']:.4f}", flush=True)
        report["completed"], report["seconds"] = True, time.perf_counter() - started
        save_json(path, report)
        del adapter, optimizer


def evaluate_test(args, manifest):
    selection = json.loads((args.output / "selection.json").read_text())
    assert selection["locked"]
    path = args.output / "accuracy_test.json"
    if path.exists():
        raise ValueError("test already evaluated")
    model = make_model()
    report = {"completed": False, "selection": selection, "results": []}
    for split in ("test", "long_test"):
        data = load_data(args.output, split)
        assert len(data["records"]) == len(manifest[split])
        for layer in LAYERS:
            adapter = load_predictor(predictor_path(args.output, layer), layer, 4096, "cuda:0", torch.bfloat16)
            metrics = evaluate(adapter, model.model.norm, model.lm_head, layer_view(data, layer))
            report["results"].append({"split": split, "layer": layer, **metrics})
            save_json(path, report)
            print(f"test {split} layer={layer} macro={metrics['macro_accuracy']:.4f}", flush=True)
        del data, adapter
        gc.collect()
        torch.cuda.empty_cache()
    report["completed"] = True
    save_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "collect", "train", "collect_test", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--layers", type=int, nargs="+", choices=LAYERS)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.output)
        return
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one GPU")
    if args.phase.startswith("collect") and args.shard is None:
        parser.error("collection requires shard")
    if args.phase == "train" and not args.layers:
        parser.error("training requires layers")
    torch.set_num_threads(4)
    manifest = json.loads((args.output / "manifest.json").read_text())
    if args.phase.startswith("collect"):
        collect_phase(args, manifest)
    elif args.phase == "train":
        train(args, manifest)
    else:
        evaluate_test(args, manifest)


if __name__ == "__main__":
    main()
