#!/usr/bin/env python3
"""Freeze a small, sanitized WildChat content cohort, never an arrival trace.

Only stdlib is needed except for the installed local model tokenizer in the CLI.
The dataset-server API serves the current dataset: revision-before/after checks
and response hashes pin the observed snapshot without pretending that the API
accepts an immutable revision parameter. No original demographic fields are saved.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable
import urllib.parse
import urllib.request

DATASET = "allenai/WildChat-1M"
CARD_URL = f"https://huggingface.co/datasets/{DATASET}/raw/main/README.md"
API_URL = f"https://huggingface.co/api/datasets/{DATASET}"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
SELECTION_RULE = (
    "Inspect source rows [0,256) in source order. For each complete, non-toxic "
    "conversation choose the last user turn among its first three user turns, "
    "retain the unmodified user/assistant history through that user, and select "
    "the first 128 eligible rows. Drop empty/malformed/truncated rows and rows "
    "whose local Qwen3 no-thinking chat template exceeds 16384 tokens; never "
    "truncate or fall back to an earlier turn. Retain duplicates and all languages."
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def template_token_count(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    tokens = tokenizer.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False)
    if not isinstance(tokens, list) or (tokens and not isinstance(tokens[0], int)):
        raise TypeError("Expected one flat input-ID list from the local chat template")
    return len(tokens)


def get_json(url: str) -> tuple[Any, dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "ep-workload-observation/1"})
    with urllib.request.urlopen(req, timeout=60) as response:
        data = response.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise RuntimeError("API response exceeds the 16 MiB per-request safety limit")
        info = {"url": url, "bytes": len(data), "sha256": sha256(data),
                "etag": response.headers.get("ETag")}
    return json.loads(data), info


def select_request(
    source_entry: dict[str, Any],
    revision: str,
    token_counter: Callable[[list[dict[str, str]]], int],
    max_prompt_tokens: int = 16384,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Select only by source contents; never inspect any local-model output."""
    row_index = source_entry["row_idx"]
    row = source_entry["row"]
    ledger: dict[str, Any] = {
        "source_row_index": row_index,
        "source_conversation_hash": row.get("conversation_hash"),
        "language": row.get("language"),
        "source_conversation_turns": row.get("turn"),
    }

    def reject(reason: str):
        ledger["status"] = "rejected"
        ledger["reason"] = reason
        return None, ledger

    if source_entry.get("truncated_cells"):
        return reject("dataset_server_truncated_cells")
    if row.get("toxic") is not False:
        return reject("toxic_or_missing_toxic_flag")
    conversation = row.get("conversation")
    if not isinstance(conversation, list):
        return reject("malformed_conversation")
    user_positions = [i for i, turn in enumerate(conversation) if turn.get("role") == "user"]
    if not user_positions:
        return reject("no_user_turn")
    chosen_pos = user_positions[min(2, len(user_positions) - 1)]
    chosen = conversation[chosen_pos]
    ledger["selected_user_ordinal"] = min(3, len(user_positions))
    ledger["source_turn_identifier"] = chosen.get("turn_identifier")
    messages: list[dict[str, str]] = []
    for i, turn in enumerate(conversation[:chosen_pos + 1]):
        role, content = turn.get("role"), turn.get("content")
        expected = "user" if i % 2 == 0 else "assistant"
        if role != expected or not isinstance(content, str):
            return reject("malformed_roles_or_content")
        if not content.strip():
            return reject("empty_history_content")
        messages.append({"role": role, "content": content})
    prompt_tokens = token_counter(messages)
    ledger["prompt_tokens"] = prompt_tokens
    if prompt_tokens > max_prompt_tokens:
        return reject("prompt_exceeds_token_limit_no_truncation")
    following = conversation[chosen_pos + 1] if chosen_pos + 1 < len(conversation) else {}
    if following.get("role") != "assistant":
        return reject("no_observed_assistant_response")
    # The user timestamp is recorded if present for audit but never used as the
    # benchmark arrival. The published card documents only assistant completions.
    ledger["user_timestamp_present"] = chosen.get("timestamp") is not None
    request = {
        "request_id": f"wildchat_row{row_index}_turn{chosen.get('turn_identifier')}",
        "source_dataset": DATASET,
        "source_revision": revision,
        "source_row_index": row_index,
        "source_conversation_hash": row.get("conversation_hash"),
        "source_turn_identifier": chosen.get("turn_identifier"),
        "source_conversation_turns": row.get("turn"),
        "selected_user_ordinal": ledger["selected_user_ordinal"],
        "language": chosen.get("language") or row.get("language"),
        "messages": messages,
        "prompt_tokens": prompt_tokens,
        "messages_sha256": sha256(canonical_bytes(messages)),
        "source_assistant_completion_timestamp": following.get("timestamp"),
        "source_top_level_final_completion_timestamp": row.get("timestamp"),
        "source_user_timestamp": chosen.get("timestamp"),
        "arrival_timestamp": None,
        "arrival_kind": "externally_controlled_not_original_trace",
    }
    ledger["status"] = "eligible"
    return request, ledger


def write_private(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
    path.chmod(0o600)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=Path("/data1/hf_models/Qwen3-30B-A3B-Instruct-2507"))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {args.output}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    def count_tokens(messages):
        return template_token_count(tokenizer, messages)

    before, revision_info_before = get_json(API_URL)
    revision = before["sha"]
    candidates: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    for offset, length in ((0, 100), (100, 100), (200, 56)):
        url = ROWS_URL + "?" + urllib.parse.urlencode({
            "dataset": DATASET, "config": "default", "split": "train",
            "offset": offset, "length": length})
        page, page_info = get_json(url)
        if page.get("partial"):
            raise RuntimeError("Dataset API reports a partial page")
        expected = list(range(offset, offset + length))
        if [entry["row_idx"] for entry in page["rows"]] != expected:
            raise RuntimeError("Source rows are missing or reordered")
        candidates.extend(page["rows"])
        pages.append(page_info)
    after, revision_info_after = get_json(API_URL)
    if after["sha"] != revision:
        raise RuntimeError("Dataset changed during download; nothing was frozen")
    requests, ledger = [], []
    timestamp_audit: Counter[str] = Counter()
    for entry in candidates:
        for turn in entry["row"].get("conversation", []):
            timestamp_audit[f"{turn.get('role')}_{'present' if turn.get('timestamp') else 'missing'}"] += 1
        request, record = select_request(entry, revision, count_tokens)
        if request is not None:
            if len(requests) < 128:
                requests.append(request)
                record["status"] = "selected"
            else:
                record["status"] = "eligible_not_selected_quota"
        ledger.append(record)
    if len(requests) < 128:
        raise RuntimeError(f"Only {len(requests)} eligible requests: do not expand the frozen cohort")
    request_bytes = b"".join(canonical_bytes(item) + b"\n" for item in requests)
    if len(request_bytes) > 50 * 1024 * 1024:
        raise RuntimeError("Sanitized dataset exceeds 50 MiB bound")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET, "license": "ODC-BY-1.0", "source_card": CARD_URL,
        "source_revision": revision,
        "source_total_rows": before.get("cardData", {}).get("dataset_info", {}).get("splits"),
        "selection_rule": SELECTION_RULE,
        "inspected_source_rows": [0, 256], "selected_count": len(requests),
        "status_counts": dict(Counter(record["status"] for record in ledger)),
        "rejection_reasons": dict(Counter(record.get("reason") for record in ledger if record["status"] == "rejected")),
        "selected_language_counts": dict(Counter(item["language"] for item in requests)),
        "timestamp_audit_all_256_rows": dict(timestamp_audit),
        "arrival_warning": "No original request arrival is inferred. Assistant timestamps are completions, not arrivals. Root runner must explicitly label externally controlled schedules.",
        "privacy": "IP/hashIP/header/state/country/moderation payload not saved. Prompt contents remain local and are supplied only to the local model.",
        "model_tokenizer": str(args.model.resolve()),
        "chat_template": {"enable_thinking": False, "add_generation_prompt": True},
        "max_prompt_tokens": 16384, "tokenization": "drop_over_limit_no_truncation",
        "prompt_token_range": [min(x["prompt_tokens"] for x in requests), max(x["prompt_tokens"] for x in requests)],
        "requests_sha256": sha256(request_bytes),
        "download_responses": pages,
        "revision_responses": [revision_info_before, revision_info_after],
        "downloaded_total_bytes": sum(x["bytes"] for x in pages + [revision_info_before, revision_info_after]),
    }
    args.output.mkdir(parents=True)
    args.output.chmod(0o700)
    write_private(args.output / "requests.jsonl", request_bytes)
    write_private(args.output / "selection_ledger.json", json.dumps(ledger, ensure_ascii=False, indent=2).encode())
    write_private(args.output / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode())
    print(json.dumps({k: manifest[k] for k in ("selected_count", "status_counts", "selected_language_counts", "prompt_token_range", "timestamp_audit_all_256_rows", "downloaded_total_bytes", "requests_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
