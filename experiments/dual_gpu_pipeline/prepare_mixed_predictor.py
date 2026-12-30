"""Freeze expanded bilingual splits without reusing previously inspected tests."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import zipfile

from transformers import AutoTokenizer

from dual_gpu_inference import MODEL_PATH
from prepare_predictor_datasets import fetch, read_jsonl
from train_early_predictor import save_json

SEED = 20260924


def normalized(text):
    return " ".join(text.split()).casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output directory")
    args.output.mkdir(parents=True)
    old = json.loads((args.previous / "manifest.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    sources = dict(old["sources"])
    metadata = json.loads(fetch("https://huggingface.co/api/datasets/hfl/alpaca_zh_51k")[0])
    urls = {
        "alpaca_zh": f"https://huggingface.co/datasets/hfl/alpaca_zh_51k/resolve/{metadata['sha']}/alpaca_data_51k.json",
        "cmrc_zh": "https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_train.json",
    }
    downloaded = {}
    for name, url in urls.items():
        raw, source = fetch(url)
        (args.output / f"{name}.json").write_bytes(raw)
        downloaded[name] = json.loads(raw)
        sources[name] = source
        print(f"downloaded {name}: {len(raw)} bytes", flush=True)
    manifest = {
        "seed": SEED, "model": MODEL_PATH, "sources": sources,
        "previous_manifest": str(args.previous / "manifest.json"),
        "layer": 17, "checkpoint": 0, "mode": "argmax", "tokens": 64,
        "cache_sizes": {"short": 512, "long": 4096},
        "training_grid": {"rank": [64, 128], "objective": ["ce", "ce_kl"],
                          "ce_kl": "0.5 hard CE + 0.5 full-vocabulary KL(target || predictor), T=1",
                          "epochs": 6, "lr": 0.001, "batch_size": 64},
        "selection": "best epoch by validation dataset-macro agreement; rank/objective selected by validation end-to-end macro speedup; test opened only after lock",
        "policy": "old train/validation retained, all old tests excluded; source IDs, normalized instructions/prompts and available contexts grouped; no gold answers used; no truncation or chat template",
        "train": [], "validation": [], "test": [], "long_test": [], "eligible_counts": {},
    }
    seen_ids, seen_prompts, seen_groups, seen_contexts = set(), set(), set(), set()
    # Reserve every old example, including previously inspected tests.
    for split in ("train", "validation", "test", "long_test"):
        for record in old[split]:
            seen_ids.add((record["dataset"], record["source_id"]))
            seen_prompts.add(normalized(record["prompt"]))
            seen_groups.add(normalized(record["prompt"].split("\n\nContext:\n")[0]))
            if "\n\nContext:\n" in record["prompt"]:
                seen_contexts.add(normalized(record["prompt"].split("\n\nContext:\n", 1)[1]))
            if split in ("train", "validation"):
                manifest[split].append({**record, "length_group": "short", "origin": "previous_" + split})

    def eligible(name, records, lo=1, hi=448):
        pool = []
        for source_id, prompt, group, context in records:
            key, text, group, context = (name, str(source_id)), normalized(prompt), normalized(group), normalized(context)
            if key in seen_ids or text in seen_prompts or group in seen_groups or (context and context in seen_contexts):
                continue
            count = len(tokenizer.encode(prompt))
            if not lo <= count <= hi:
                continue
            seen_ids.add(key)
            seen_prompts.add(text)
            seen_groups.add(group)
            if context:
                seen_contexts.add(context)
            pool.append({"dataset": name, "source_id": str(source_id), "prompt": prompt,
                         "prompt_tokens": count, "category": name,
                         "length_group": "short" if hi == 448 else "long", "origin": "new"})
        random.Random(SEED + len(pool)).shuffle(pool)
        manifest["eligible_counts"][name + f":{lo}-{hi}"] = len(pool)
        return pool

    def assign(pool, counts):
        if len(pool) < sum(counts.values()):
            raise ValueError(f"insufficient pool: {len(pool)} for {counts}")
        start = 0
        for split, count in counts.items():
            manifest[split].extend(pool[start:start + count])
            start += count

    gsm_train = read_jsonl((args.previous / "gsm_train.jsonl").read_bytes())
    gsm_test = read_jsonl((args.previous / "gsm_test.jsonl").read_bytes())
    assign(eligible("gsm8k", ((f"train:{i}", r["question"], r["question"], "") for i, r in enumerate(gsm_train))), {"train": 192})
    assign(eligible("gsm8k", ((f"test:{i}", r["question"], r["question"], "") for i, r in enumerate(gsm_test))), {"test": 64})
    mbpp = read_jsonl((args.previous / "mbpp.jsonl").read_bytes())
    assign(eligible("mbpp", ((r["task_id"], r["text"], r["text"], "") for r in mbpp if 601 <= r["task_id"] <= 974)), {"train": 128})
    assign(eligible("mbpp", ((r["task_id"], r["text"], r["text"], "") for r in mbpp if 11 <= r["task_id"] <= 510)), {"test": 64})
    dolly = read_jsonl((args.previous / "dolly.jsonl").read_bytes())
    def dolly_rows():
        for i, r in enumerate(dolly):
            yield i, r["instruction"] + ("\n\nContext:\n" + r["context"] if r["context"].strip() else ""), r["instruction"], r["context"]
    assign(eligible("dolly", dolly_rows()), {"train": 192, "test": 64})
    # Same source namespace for Dolly prevents cross-length source reuse.
    pool = eligible("dolly", dolly_rows(), 512, 4032)
    for r in pool:
        r["dataset"] = "dolly_long_en"
    assign(pool, {"train": 128, "validation": 32, "long_test": 32})
    assign(eligible("alpaca_zh", ((i, r["instruction"] + ("\n\n输入：\n" + r["input"] if r.get("input", "").strip() else ""), r["instruction"], r.get("input", ""))
                                 for i, r in enumerate(downloaded["alpaca_zh"]))), {"train": 512, "validation": 64, "test": 64})
    def cmrc_rows():
        for article in downloaded["cmrc_zh"]["data"]:
            for paragraph in article["paragraphs"]:
                for qa in paragraph["qas"]:
                    prompt = "请根据以下材料回答问题。\n\n" + paragraph["context"] + "\n\n" + qa["question"]
                    yield qa["id"], prompt, paragraph["context"], paragraph["context"]
    assign(eligible("cmrc_long_zh", cmrc_rows(), 512, 4032), {"train": 128, "validation": 32, "long_test": 32})
    with zipfile.ZipFile(args.previous / "longbench.zip") as archive:
        for name in ("multifieldqa_en", "multifieldqa_zh"):
            member = next(n for n in archive.namelist() if n.endswith("/" + name + ".jsonl") or n == name + ".jsonl")
            rows = []
            for i, r in enumerate(read_jsonl(archive.read(member))):
                prompt = ("请根据以下材料回答问题。\n\n" if name.endswith("zh") else "Answer the question using the following material.\n\n") + r["context"] + "\n\n" + r["input"]
                rows.append((r.get("_id", i), prompt, r["context"], r["context"]))
            assign(eligible(name, rows, 512, 4032), {"long_test": 8 if name.endswith("en") else 16})
    keys = [(r["dataset"], r["source_id"]) for s in ("train", "validation", "test", "long_test") for r in manifest[s]]
    prompts = [normalized(r["prompt"]) for s in ("train", "validation", "test", "long_test") for r in manifest[s]]
    assert len(keys) == len(set(keys)) and len(prompts) == len(set(prompts))
    manifest["counts"] = {s: dict(Counter(r["dataset"] for r in manifest[s])) for s in ("train", "validation", "test", "long_test")}
    save_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest["counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
