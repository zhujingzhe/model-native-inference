"""Download public source data and freeze prompt-level experimental splits."""

import argparse
import concurrent.futures
import datetime
import io
import json
from pathlib import Path
import random
import urllib.request
import zipfile

from transformers import AutoTokenizer

from dual_gpu_inference import MODEL_PATH
from train_early_predictor import save_json


SEED = 20260923


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "inference1-predictor-experiment"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read(), {"url": url, "resolved_url": response.url,
                                "etag": response.headers.get("ETag"),
                                "last_modified": response.headers.get("Last-Modified")}


def read_jsonl(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    args.output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    sources = {
        "gsm_train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
        "gsm_test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "mbpp": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
    }
    for label, repo, filename in (
        ("dolly", "databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl"),
        ("longbench", "zai-org/LongBench", "data.zip"),
    ):
        metadata = json.loads(fetch(f"https://huggingface.co/api/datasets/{repo}")[0])
        sources[label] = f"https://huggingface.co/datasets/{repo}/resolve/{metadata['sha']}/{filename}"
    downloaded = {}
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        futures = {pool.submit(fetch, url): name for name, url in sources.items()}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            data, metadata = future.result()
            downloaded[name] = (data, metadata)
            (args.output / (name + (".zip" if name == "longbench" else ".jsonl"))).write_bytes(data)
            print(f"downloaded {name}: {len(data)} bytes", flush=True)
    manifest = {
        "seed": SEED, "created_at": datetime.datetime.now().astimezone().isoformat(),
        "model": MODEL_PATH, "sources": {k: v[1] for k, v in downloaded.items()},
        "prompt_format": "raw task text, no chat template, same format for every layer and method",
        "short_max_prompt_tokens": 448, "tokens": 64, "max_seq_len": 512,
        "split_policy": "official GSM8K/MBPP test held out; MBPP official validation; other validation drawn only from training pool; Dolly grouped by normalized instruction; no test-based tuning",
        "training_per_dataset": 192, "validation_per_dataset": 64, "test_per_dataset": 128,
        "performance_validation_per_dataset": 8, "performance_test_per_dataset": 16,
        "train": [], "validation": [], "test": [], "long_test": [], "filter_counts": {},
    }
    seen = set()

    def rows(name, records, formatter, id_fn):
        output = []
        filtered = 0
        for idx, record in enumerate(records):
            prompt = formatter(record)
            count = len(tokenizer.encode(prompt))
            group = " ".join((record["instruction"] if name == "dolly" else prompt).split()).casefold()
            # Group duplicate instructions before assigning any split.
            if not prompt.strip() or count > 448 or group in seen:
                filtered += 1
                continue
            seen.add(group)
            output.append({"dataset": name, "source_id": str(id_fn(record, idx)),
                           "prompt": prompt, "prompt_tokens": count,
                           "category": record.get("category", name)})
        random.Random(SEED + len(output)).shuffle(output)
        manifest["filter_counts"][name + ":" + str(len(records))] = filtered
        return output

    gsm_train = rows("gsm8k", read_jsonl(downloaded["gsm_train"][0]), lambda r: r["question"], lambda r, i: f"train:{i}")
    gsm_test = rows("gsm8k", read_jsonl(downloaded["gsm_test"][0]), lambda r: r["question"], lambda r, i: f"test:{i}")
    mbpp = read_jsonl(downloaded["mbpp"][0])
    mbpp_train = rows("mbpp", [r for r in mbpp if 601 <= r["task_id"] <= 974], lambda r: r["text"], lambda r, i: r["task_id"])
    mbpp_val = rows("mbpp", [r for r in mbpp if 511 <= r["task_id"] <= 600], lambda r: r["text"], lambda r, i: r["task_id"])
    mbpp_test = rows("mbpp", [r for r in mbpp if 11 <= r["task_id"] <= 510], lambda r: r["text"], lambda r, i: r["task_id"])
    dolly = rows("dolly", read_jsonl(downloaded["dolly"][0]),
                 lambda r: r["instruction"] + ("\n\nContext:\n" + r["context"] if r["context"].strip() else ""),
                 lambda r, i: i)
    # Round-robin categories so the Dolly subsets cover all task types.
    by_category = {}
    for record in dolly:
        by_category.setdefault(record["category"], []).append(record)
    balanced = []
    while any(by_category.values()):
        for category in sorted(by_category):
            if by_category[category]:
                balanced.append(by_category[category].pop())
    pools = {
        "gsm8k": (gsm_train[:192], gsm_train[192:256], gsm_test[:128]),
        "mbpp": (mbpp_train[:192], mbpp_val[:64], mbpp_test[:128]),
        "dolly": (balanced[:192], balanced[192:256], balanced[256:384]),
    }
    for name, parts in pools.items():
        if tuple(map(len, parts)) != (192, 64, 128):
            raise ValueError(f"insufficient eligible data for {name}: {tuple(map(len, parts))}")
        for split, records in zip(("train", "validation", "test"), parts):
            for idx, record in enumerate(records):
                record["performance_subset"] = idx < (8 if split == "validation" else 16) if split != "train" else False
                manifest[split].append(record)

    # An out-of-domain bilingual long-context check. Keep whole prompts only;
    # do not silently truncate the task or mix these results into short-context selection.
    with zipfile.ZipFile(io.BytesIO(downloaded["longbench"][0])) as archive:
        for dataset in ("multifieldqa_en", "multifieldqa_zh"):
            member = next(n for n in archive.namelist() if n.endswith("/" + dataset + ".jsonl") or n == dataset + ".jsonl")
            records = read_jsonl(archive.read(member))
            eligible = []
            for idx, record in enumerate(records):
                prompt = ("请根据以下材料回答问题。\n\n" if dataset.endswith("zh") else "Answer the question using the following material.\n\n")
                prompt += record["context"] + "\n\n" + record["input"]
                count = len(tokenizer.encode(prompt))
                if 512 <= count <= 4032:
                    eligible.append({"dataset": dataset, "source_id": str(record.get("_id", idx)),
                                     "prompt": prompt, "prompt_tokens": count,
                                     "category": "long_zh" if dataset.endswith("zh") else "long_en"})
            random.Random(SEED).shuffle(eligible)
            chosen = eligible[:24]
            for idx, record in enumerate(chosen):
                record["performance_subset"] = idx < 8
            manifest["long_test"].extend(chosen)
            manifest["filter_counts"][dataset] = {"total": len(records), "eligible_512_to_4032": len(eligible), "chosen": len(chosen)}
    keys = [(r["dataset"], r["source_id"]) for split in ("train", "validation", "test", "long_test") for r in manifest[split]]
    if len(keys) != len(set(keys)):
        raise ValueError("source IDs overlap across splits")
    save_json(args.output / "manifest.json", manifest)
    print({s: len(manifest[s]) for s in ("train", "validation", "test", "long_test")}, flush=True)
    print(f"Frozen manifest: {args.output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
