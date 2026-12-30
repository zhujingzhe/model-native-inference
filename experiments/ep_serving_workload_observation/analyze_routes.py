"""CPU-only counts of captured logical expert IDs, not GPU execution timing.

This analysis is valid for this experiment's static linear placement:
128 logical experts, two ranks, 64 experts/rank, 48 layers, top-8 routing.
Do not apply ID//64 to an EPLB-remapped physical placement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


NUM_EXPERTS = 128
NUM_LAYERS = 48
TOP_K = 8


def rank_statistics(counts):
    rank0 = int(np.sum(counts[:64]))
    rank1 = int(np.sum(counts[64:]))
    total = rank0 + rank1
    return {
        "rank_assignment_counts": [rank0, rank1],
        "rank0_share": rank0 / total if total else None,
        "rank1_share": rank1 / total if total else None,
        # JSON has no Infinity. Counts preserve the distinction between
        # an empty scope and positive rank0 demand with no rank1 demand.
        "rank0_over_rank1": rank0 / rank1 if rank1 else None,
        "balancedness_mean_over_max": total / (2 * max(rank0, rank1)) if total else None,
    }


def validate_array(routes):
    if routes.ndim != 3 or routes.shape[1:] != (NUM_LAYERS, TOP_K):
        raise ValueError(f"Expected (N,{NUM_LAYERS},{TOP_K}), got {routes.shape}")
    if not np.issubdtype(routes.dtype, np.integer):
        raise ValueError(f"Expert IDs must have integer dtype, got {routes.dtype}")


def count_layers(routes):
    """Exclude whole invalid token-layer rows; never partially repair top-8."""
    validate_array(routes)
    layers = []
    for layer in range(NUM_LAYERS):
        values = routes[:, layer, :]
        outside = (values < 0) | (values >= NUM_EXPERTS)
        invalid_rows = outside.any(axis=1)
        # Top-k selection cannot repeat an expert in the same token/layer.
        # In particular, all-zero slot-buffer initialization is not evidence
        # for eight assignments to expert 0. Zero itself remains a valid ID.
        sorted_values = np.sort(values, axis=1)
        duplicate_rows = (sorted_values[:, 1:] == sorted_values[:, :-1]).any(axis=1)
        all_zero_rows = (values == 0).all(axis=1)
        valid = ~(invalid_rows | duplicate_rows)
        accepted = values[valid].astype(np.int64)
        counts = np.bincount(accepted.ravel(), minlength=NUM_EXPERTS)
        slot_counts = np.stack([
            np.bincount(accepted[:, slot], minlength=NUM_EXPERTS)
            for slot in range(TOP_K)
        ])
        invalid_ids, invalid_multiplicities = np.unique(values[outside], return_counts=True)
        entry = {
            "layer": layer, "token_rows": int(len(values)),
            "valid_token_rows": int(valid.sum()), "excluded_token_rows": int((~valid).sum()),
            "invalid_id_rows": int(invalid_rows.sum()),
            "duplicate_id_rows": int(duplicate_rows.sum()),
            "all_zero_rows": int(all_zero_rows.sum()),
            "invalid_id_entries": int(outside.sum()),
            "invalid_ids": {str(int(key)): int(value) for key, value in zip(invalid_ids, invalid_multiplicities)},
            "expert_assignment_counts": counts.tolist(),
            "slot_expert_assignment_counts": slot_counts.tolist(),
            "slot_assignment_totals": slot_counts.sum(axis=1).tolist(),
            **rank_statistics(counts),
        }
        layers.append(entry)
    return layers


def nonnegative_integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def split_validation(record, routes):
    prompt = record.get("prompt_tokens")
    generated = record.get("num_tokens")
    if not nonnegative_integer(prompt) or prompt < 1:
        return {"matched": False, "reason": "missing_or_invalid_prompt_tokens"}
    if not nonnegative_integer(generated) or generated < 1:
        return {"matched": False, "reason": "missing_or_invalid_generated_token_ids_count"}
    usage = record.get("usage_completion_tokens")
    if usage is None and isinstance(record.get("usage"), dict):
        usage = record["usage"].get("completion_tokens")
    if usage is not None and (not nonnegative_integer(usage) or usage != generated):
        return {"matched": False, "reason": "generated_token_ids_disagree_with_usage",
                "generated": generated, "usage_completion_tokens": usage}
    expected = prompt + generated - 1
    if routes.shape[0] != expected:
        return {"matched": False, "reason": "forwarded_length_mismatch",
                "actual_rows": routes.shape[0], "expected_rows": expected,
                "prompt_tokens": prompt, "generated_tokens": generated}
    declared = record.get("routes_shape")
    if declared is not None and declared != list(routes.shape):
        return {"matched": False, "reason": "declared_shape_disagrees_with_array",
                "declared_shape": declared, "actual_shape": list(routes.shape)}
    return {"matched": True, "reason": "exact_prompt_plus_generated_minus_one",
            "prompt_rows": prompt, "decode_rows": generated - 1,
            "last_sampled_token_has_no_forward_route": True}


def counts_across_layers(layers):
    counts = np.sum([entry["expert_assignment_counts"] for entry in layers], axis=0)
    return {
        "token_layer_rows": sum(entry["token_rows"] for entry in layers),
        "valid_token_layer_rows": sum(entry["valid_token_rows"] for entry in layers),
        "excluded_token_layer_rows": sum(entry["excluded_token_rows"] for entry in layers),
        "expert_assignment_counts": counts.tolist(), **rank_statistics(counts),
    }


def analyze_array(record, routes):
    validate_array(routes)
    split = split_validation(record, routes)
    scopes = {"all": count_layers(routes)}
    if split["matched"]:
        prompt = split["prompt_rows"]
        scopes["prefill"] = count_layers(routes[:prompt])
        scopes["decode"] = count_layers(routes[prompt:])
    return {
        "source_id": record.get("source_id"), "phase": record.get("phase"),
        "repeat": record.get("repeat"), "routes_file": record.get("routes_file"),
        "actual_shape": list(routes.shape), "dtype": str(routes.dtype),
        "split_validation": split,
        "fully_valid_route_rows": all(layer["excluded_token_rows"] == 0 for layer in scopes["all"]),
        "scopes": {name: {"layers": layers, "totals": counts_across_layers(layers)}
                   for name, layers in scopes.items()},
    }


def average_stat(entries, key):
    values = [entry[key] for entry in entries if entry[key] is not None]
    return float(np.mean(values)) if values else None


def summarize_scope(requests, scope):
    included = [request["scopes"][scope] for request in requests if scope in request["scopes"]]
    layers = []
    for layer in range(NUM_LAYERS):
        entries = [scope_entry["layers"][layer] for scope_entry in included]
        counts = np.sum([entry["expert_assignment_counts"] for entry in entries], axis=0, dtype=np.int64)
        slots = np.sum([entry["slot_expert_assignment_counts"] for entry in entries], axis=0, dtype=np.int64)
        if not entries:
            counts = np.zeros(NUM_EXPERTS, dtype=np.int64)
            slots = np.zeros((TOP_K, NUM_EXPERTS), dtype=np.int64)
        layers.append({
            "layer": layer, "included_requests": len(entries),
            "requests_with_valid_rows": sum(entry["valid_token_rows"] > 0 for entry in entries),
            "token_rows": sum(entry["token_rows"] for entry in entries),
            "valid_token_rows": sum(entry["valid_token_rows"] for entry in entries),
            "excluded_token_rows": sum(entry["excluded_token_rows"] for entry in entries),
            "expert_assignment_counts": counts.tolist(),
            "slot_expert_assignment_counts": slots.tolist(),
            "slot_assignment_totals": slots.sum(axis=1).tolist(),
            "valid_token_weighted": rank_statistics(counts),
            "request_equal_weight": {
                "mean_rank0_share": average_stat(entries, "rank0_share"),
                "mean_balancedness": average_stat(entries, "balancedness_mean_over_max"),
            },
        })
    totals = [scope_entry["totals"] for scope_entry in included]
    pooled = np.sum([entry["expert_assignment_counts"] for entry in totals], axis=0, dtype=np.int64)
    if not totals:
        pooled = np.zeros(NUM_EXPERTS, dtype=np.int64)
    return {
        "included_requests": len(included),
        "requests_with_valid_rows": sum(entry["valid_token_layer_rows"] > 0 for entry in totals),
        "token_layer_rows": sum(entry["token_layer_rows"] for entry in totals),
        "valid_token_layer_rows": sum(entry["valid_token_layer_rows"] for entry in totals),
        "excluded_token_layer_rows": sum(entry["excluded_token_layer_rows"] for entry in totals),
        "expert_assignment_counts": pooled.tolist(),
        "valid_token_layer_weighted": rank_statistics(pooled),
        "request_equal_weight": {
            "mean_rank0_share": average_stat(totals, "rank0_share"),
            "mean_balancedness": average_stat(totals, "balancedness_mean_over_max"),
        },
        "layers": layers,
    }


def analyze_requests(path):
    path = Path(path).resolve()
    requests = []
    errors = []
    skipped_without_routes = 0
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            route_file = record.get("routes_file")
            if not route_file:
                skipped_without_routes += 1
                continue
            if record.get("error"):
                errors.append({"line": line_number, "source_id": record.get("source_id"),
                               "reason": "request_failed", "error": record["error"]})
                continue
            try:
                route_path = Path(route_file)
                if not route_path.is_absolute():
                    route_path = path.parent / route_path
                routes = np.load(route_path, allow_pickle=False)
                result = analyze_array(record, routes)
                result["requests_jsonl_line"] = line_number
                result["resolved_routes_file"] = str(route_path.resolve())
                requests.append(result)
            except Exception as exc:
                errors.append({"line": line_number, "source_id": record.get("source_id"),
                               "routes_file": route_file, "reason": "array_load_or_validation_failed",
                               "error": f"{type(exc).__name__}: {exc}"})
    return {
        "input_requests": str(path), "loaded_route_requests": len(requests),
        "fully_valid_route_requests": sum(request["fully_valid_route_rows"] for request in requests),
        "skipped_without_routes": skipped_without_routes, "errors": errors,
        "phase_split_matches": sum(request["split_validation"]["matched"] for request in requests),
        "phase_split_unavailable_reasons": dict(Counter(
            request["split_validation"]["reason"] for request in requests
            if not request["split_validation"]["matched"])),
        "mapping": "static linear logical expert ID // 64; not valid after EPLB remapping",
        "limitations": [
            "Logical routing assignment counts are not GPU execution time or measured rank critical paths.",
            "All-zero/duplicate top-8 rows and out-of-range IDs are excluded whole, with coverage reported.",
            "Request-equal averages and pooled valid-token(-layer)-weighted demand are distinct estimands.",
            "Prefill/decode refer to token positions, not per-iteration scheduler phase or wall-clock overlap.",
            "Missing phase alignment is never inferred from lengths alone when exact checks fail.",
        ],
        "summary": {scope: summarize_scope(requests, scope) for scope in ("all", "prefill", "decode")},
        "requests": requests,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True, help="client/requests.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="New JSON output; existing files are refused")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    result = analyze_requests(args.requests)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({key: result[key] for key in (
        "loaded_route_requests", "fully_valid_route_requests", "phase_split_matches",
        "phase_split_unavailable_reasons", "errors")}, indent=2))
    return 0 if result["loaded_route_requests"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
