#!/usr/bin/env python3
"""Bounded, pinned Bailian trace download and deterministic token-ID inflation.

Production arrival/length/hash metadata, SYNTHETIC prompt token content. No chat
template is applied. This is a small adaptation, not the upstream Rust replayer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
TRACE_REV = "5f7439c51ec248a0c585f7d90a41a6f57773b912"
REPLAYER_REV = "84c9193ac67ebbf0e08db161bc9b048d597c2f80"
TRACE_REPO = "alibaba-edu/qwen-bailian-usagetraces-anon"
REPLAYER_REPO = "blitz-serving/trace-replayer"
FILES = {"toc": "qwen_traceA_blksz_16.jsonl", "tob": "qwen_traceB_blksz_16.jsonl"}
DEFAULT_MODEL = "/data1/hf_models/Qwen3-30B-A3B-Instruct-2507"
NETWORK_LIMIT = 50 * 1024 * 1024
BLOCK_SIZE = 16


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_new(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(content)


def dump_new(path: Path, value) -> None:
    save_new(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


class BoundedReader:
    def __init__(self, limit=NETWORK_LIMIT):
        self.limit = limit
        self.bytes_read = 0

    def get(self, url: str, lines: int | None = None) -> bytes:
        chunks = []
        line_count = 0
        req = urllib.request.Request(url, headers={"User-Agent": "ep-trace-research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as response:
            while lines is None or line_count < lines:
                remaining = self.limit - self.bytes_read
                if remaining <= 0:
                    raise RuntimeError("50 MiB aggregate response-byte limit reached")
                chunk = response.read(min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                self.bytes_read += len(chunk)
                line_count += chunk.count(b"\n")
        result = b"".join(chunks)
        if lines is not None:
            rows = result.splitlines(keepends=True)
            if len(rows) < lines or not rows[lines - 1].endswith(b"\n"):
                raise ValueError(f"fewer than {lines} complete source records")
            result = b"".join(rows[:lines])
        return result


def fetch(args) -> None:
    reader = BoundedReader()
    snapshots = [
        (TRACE_REPO, TRACE_REV, "qwen-bailian", ["README.md", "LICENSE", "docs/qa-context-growth-pattern.md"]),
        (REPLAYER_REPO, REPLAYER_REV, "trace-replayer", ["README.md", "LICENSE", "Cargo.toml", "docs/arguments.md", "src/dataset.rs", "src/token_sampler.rs", "src/apis/openai_api.rs", "src/requester.rs"]),
    ]
    provenance = {"trace_revision": TRACE_REV, "replayer_revision": REPLAYER_REV,
                  "network_response_byte_limit": NETWORK_LIMIT, "snapshots": [], "traces": []}
    for repo, rev, name, paths in snapshots:
        for rel in paths:
            dest = ROOT / "upstream" / name / rel
            url = f"https://raw.githubusercontent.com/{repo}/{rev}/{rel}"
            if dest.exists():
                data = dest.read_bytes()
            else:
                data = reader.get(url)
                save_new(dest, data)
            provenance["snapshots"].append({"path": str(dest.relative_to(ROOT)), "url": url,
                                             "sha256": sha(data)})
    for kind in args.kinds:
        name = FILES[kind]
        raw_url = f"https://raw.githubusercontent.com/{TRACE_REPO}/{TRACE_REV}/{name}"
        pointer = reader.get(raw_url)
        if not pointer.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            raise ValueError("expected pinned LFS metadata")
        lfs = dict(line.split(" ", 1) for line in pointer.decode().splitlines()[1:])
        save_new(ROOT / "upstream" / "qwen-bailian" / (name + ".lfs"), pointer)
        media_url = f"https://media.githubusercontent.com/media/{TRACE_REPO}/{TRACE_REV}/{name}"
        prefix = reader.get(media_url, lines=args.lines)
        dest = ROOT / "data" / f"bailian_{kind}_first{args.lines}.raw.jsonl"
        save_new(dest, prefix)
        parsed = [json.loads(row) for row in prefix.splitlines()]
        provenance["traces"].append({"kind": kind, "source_name": name, "url": media_url,
                                     "lfs_metadata": lfs, "path": str(dest.relative_to(ROOT)),
                                     "sha256": sha(prefix), "source_lines": args.lines,
                                     "timestamp_first_s": parsed[0]["timestamp"],
                                     "timestamp_last_s": parsed[-1]["timestamp"]})
    provenance["network_response_bytes_read"] = reader.bytes_read
    dump_new(ROOT / "data" / args.manifest, provenance)
    print(json.dumps(provenance, ensure_ascii=False, indent=2))


def ordinary_ids(model: Path):
    raw = (model / "tokenizer.json").read_bytes()
    tokenizer = json.loads(raw)
    excluded = {row["id"] for row in tokenizer.get("added_tokens", [])}
    ids = sorted(set(tokenizer["model"]["vocab"].values()) - excluded)
    if not ids:
        raise ValueError("empty ordinary-token vocabulary")
    return ids, sha(raw)


def block_tokens(hash_id, seed: int, vocab: list[int]) -> list[int]:
    # Fixed per-hash blocks preserve matching full-block prefix relationships.
    # SHAKE avoids Python/Rust process RNG nondeterminism; byte chunks index the
    # ordinary vocabulary. These are not original Bailian prompt tokens.
    key = f"bailian-synthetic-token-block-v1\0{seed}\0{hash_id}".encode()
    payload = hashlib.shake_256(key).digest(4 * BLOCK_SIZE)
    return [vocab[int.from_bytes(payload[4*i:4*i+4], "little") % len(vocab)]
            for i in range(BLOCK_SIZE)]


def reject_reason(row, max_context=32768, max_output=2048):
    ilen, olen = row.get("input_length"), row.get("output_length")
    if not isinstance(ilen, int) or not isinstance(olen, int) or ilen <= 0 or olen <= 0:
        return "nonpositive_or_noninteger_length"
    if olen > max_output:
        return "output_exceeds_limit_no_truncation"
    if ilen + olen > max_context:
        return "context_exceeds_limit_no_truncation"
    if not isinstance(row.get("hash_ids"), list) or len(row["hash_ids"]) != math.ceil(ilen / BLOCK_SIZE):
        return "hash_count_not_ceil_input_div16"
    if not isinstance(row.get("timestamp"), (int, float)) or not math.isfinite(row["timestamp"]):
        return "invalid_timestamp"
    return None


def inflate(rows, vocab, seed=1234, max_context=32768, max_output=2048, source_name="trace"):
    outputs, rejects = [], []
    origin = float(rows[0]["timestamp"]) if rows else 0.0
    cache = {}
    for line, row in enumerate(rows, 1):
        source_id = f"{source_name}:{line}"
        reason = reject_reason(row, max_context, max_output)
        if reason:
            rejects.append({"source_id": source_id, "reason": reason, "source_record": row})
            continue
        tokens = []
        for hid in row["hash_ids"]:
            if str(hid) not in cache:
                cache[str(hid)] = block_tokens(hid, seed, vocab)
            tokens.extend(cache[str(hid)])
        tokens = tokens[:row["input_length"]]
        # Keep arrival origin of entire source window even if early rows rejected.
        outputs.append({"source_id": source_id, "source_line": line,
                        "source_timestamp_s": row["timestamp"], "arrival_s": float(row["timestamp"]) - origin,
                        "input_length": row["input_length"], "target_output_tokens": row["output_length"],
                        "prompt_token_ids": tokens, "hash_ids": row["hash_ids"],
                        "chat_id": row.get("chat_id"), "parent_chat_id": row.get("parent_chat_id"),
                        "turn": row.get("turn"), "type": row.get("type"),
                        "content_origin": "synthetic_per_hash_token_ids_not_original_text"})
    return outputs, rejects, cache


def prepare(args):
    source = Path(args.source)
    raw = source.read_bytes()
    rows = [json.loads(row) for row in raw.splitlines()]
    vocab, tokenizer_sha = ordinary_ids(Path(args.model))
    outputs, rejects, _ = inflate(rows, vocab, args.seed, args.max_context, args.max_output,
                                   source.name)
    out = Path(args.out)
    save_new(out, b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in outputs))
    save_new(out.with_suffix(".excluded.jsonl"), b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rejects))
    manifest = {"source_path": str(source), "source_sha256": sha(raw), "source_records": len(rows),
                "accepted_records": len(outputs), "excluded_records": len(rejects), "seed": args.seed,
                "algorithm": "bailian-synthetic-token-block-v1; SHAKE256(seed,hash); 16 IDs/block; ragged tail prefix",
                "content_origin": "SYNTHETIC; production metadata only", "template_applied": False,
                "trace_revision": TRACE_REV, "model_path": args.model, "tokenizer_sha256": tokenizer_sha,
                "ordinary_vocabulary_size": len(vocab), "max_context": args.max_context,
                "max_output": args.max_output, "no_length_truncation": True,
                "arrival_origin_s": rows[0]["timestamp"] if rows else None,
                "output_path": str(out), "output_sha256": sha(out.read_bytes()),
                "request_endpoint": "/v1/completions", "request_prompt_field": "prompt (integer ID array)",
                "excluded_reason_counts": {r: sum(x["reason"] == r for x in rejects) for r in sorted({x["reason"] for x in rejects})}}
    dump_new(out.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_parser = sub.add_parser("fetch")
    fetch_parser.add_argument("--kinds", nargs="+", choices=list(FILES), default=["toc", "tob"])
    fetch_parser.add_argument("--lines", type=int, choices=[128, 256], default=256)
    fetch_parser.add_argument("--manifest", default="bailian_fetch_manifest.json")
    fetch_parser.set_defaults(func=fetch)
    p = sub.add_parser("prepare")
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-context", type=int, default=32768)
    p.add_argument("--max-output", type=int, default=2048)
    p.set_defaults(func=prepare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
