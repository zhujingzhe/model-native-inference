"""Read-only H2 result validation and draw-paired stage statistics.

Inputs must be explicit run directories. Incomplete/smoke runs are listed as
excluded, never silently promoted to formal evidence. Results are written only
to a NEW output directory. This module has no CUDA or model dependencies.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import statistics


METHODS = ("no_migration", "serial_all", "frozen_reference_guard",
           "paper_same_shape_guard", "shape_overlap_guard")


def read_json(path):
    return json.loads(path.read_text())


def quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def geomean(values):
    return math.exp(statistics.mean(math.log(value) for value in values))


def paired_ratio(pairs, bootstrap=10000):
    """Each pair is one independent draw's baseline/candidate median time."""
    ratios = [baseline / candidate for baseline, candidate in pairs]
    result = dict(draws=len(pairs), geometric_mean_speedup=geomean(ratios),
                  per_draw_speedup=ratios,
                  all_draws_faster=all(value > 1 for value in ratios), ci95=None)
    if len(pairs) >= 2:
        rng = random.Random(20261024)
        draws = [geomean(ratios[rng.randrange(len(ratios))] for _ in ratios)
                 for _ in range(bootstrap)]
        result["ci95"] = [quantile(draws, .025), quantile(draws, .975)]
    return result


def load_run(path, minimum_repeats=9):
    required = ["metadata.json", "completion.json", "records.json", "copy_calibration.json"]
    for name in required:
        if not (path / name).is_file():
            raise ValueError(f"missing {name}; incomplete run")
    metadata = read_json(path / "metadata.json")
    completion = read_json(path / "completion.json")
    records = read_json(path / "records.json")
    args = metadata["command_args"]
    if args["repeats"] < minimum_repeats:
        raise ValueError(f"technical/smoke repeats={args['repeats']} < {minimum_repeats}")
    if completion.get("timed_out"):
        raise ValueError("timed out")
    if not records or len(records) != completion.get("expected_records"):
        raise ValueError("formal matrix incomplete")
    if not completion.get("output_allclose") or not completion.get("transfer_bytes_all_equal"):
        raise ValueError("stage output tolerance or transferred bytes failed")
    for record in records:
        if not record.get("transfer_bytes_equal"):
            raise ValueError("record has failed byte verification")
        check = record["output_check"]
        if not check["finite"] or not check["allclose_rtol_0.04_atol_0.01"]:
            raise ValueError("record has failed output tolerance verification")
    shapes = {row["shape_name"] for row in records}
    if len(shapes) != len(args["shapes"]):
        raise ValueError("missing formal shapes")
    for shape in shapes:
        for method in METHODS:
            rr = [row for row in records if row["shape_name"] == shape and row["method"] == method]
            if len(rr) != args["repeats"] or len({row["repeat"] for row in rr}) != args["repeats"]:
                raise ValueError(f"incomplete repeats: {shape}/{method}")
    calibration = {shape: read_json(path / f"calibration_{shape}.json") for shape in shapes}
    copy = read_json(path / "copy_calibration.json")
    return dict(path=str(path.resolve()), metadata=metadata, completion=completion,
                records=records, calibration=calibration, copy=copy)


def summarize_draw(run):
    args, records = run["metadata"]["command_args"], run["records"]
    result = []
    for shape in sorted(run["calibration"]):
        calibration = run["calibration"][shape]
        for method in METHODS:
            rows = [r for r in records if r["shape_name"] == shape and r["method"] == method]
            counts = {row["swaps"] for row in rows}
            if len(counts) != 1:
                raise ValueError(f"non-frozen count in {shape}/{method}")
            count = next(iter(counts))
            scalar = dict(
                run=run["path"], seed=args["seed"], margin_ms=args["margin_ms"],
                timing=args.get("timing_components", "diagnostic"), shape=shape,
                method=method, repeats=len(rows), swaps=count,
                transfer_bytes_total=rows[0]["transfer_bytes_total"],
                wall_ms=statistics.median(r["wall_ms"] for r in rows),
                segment_gpu_ms=statistics.median(r["segment_gpu0_join_ms"] for r in rows),
                count0_attention_ms_by_rank=calibration["attention_solo_ms_by_rank"],
                estimated_copy_ms=run["copy"]["cumulative_bidirectional_cost_ms"][count],
                same_shape_budget_ms=calibration["paper_same_shape_budget_ms"],
                rank_routed_rows_after_swap=rows[0]["rank_routed_rows_after_swap"],
                output_bitwise_all=all(r["output_check"]["bitwise_equal"] for r in rows),
                output_max_abs=max(r["output_check"]["max_abs"] for r in rows),
            )
            scalar["predicted_fits_same_shape_budget"] = (
                scalar["estimated_copy_ms"] <= scalar["same_shape_budget_ms"] + 1e-9)
            loads = scalar["rank_routed_rows_after_swap"]
            scalar["rank_routed_rows_max_mean"] = max(loads) / statistics.mean(loads)
            if "attention_ms_by_rank" in rows[0]:
                scalar.update(
                    window_gpu_ms=statistics.median(r["window_gpu0_join_ms"] for r in rows),
                    attention_concurrent_ms_by_rank=[statistics.median(
                        r["attention_ms_by_rank"][rank] for r in rows) for rank in (0, 1)],
                    attention_slowdown_by_rank=[statistics.median(
                        r["attention_slowdown_by_rank"][rank] for r in rows) for rank in (0, 1)],
                    copy_start_ms_by_rank=[statistics.median(
                        r["copy_start_ms_from_local_start_by_rank"][rank] for r in rows)
                        for rank in (0, 1)],
                    local_copy_tail_ms=statistics.median(max(
                        r["migration_exposed_local_ms_by_rank"]) for r in rows) if count else 0.0,
                    joint_window_increment_ms=statistics.median(
                        r["migration_exposed_window_ms"] for r in rows),
                    copy_stream_attention_overlap_ms_by_rank=[statistics.median(
                        r["copy_attention_overlap_ms_by_rank"][rank] for r in rows)
                        for rank in (0, 1)],
                    payload_trials=len(rows) if count else 0,
                    payload_trials_local_tail_gt_margin=sum(
                        max(r["migration_exposed_local_ms_by_rank"]) > args["margin_ms"]
                        for r in rows) if count else 0,
                    payload_trials_no_local_overlap=sum(
                        min(r["copy_attention_overlap_ms_by_rank"]) <= 0
                        for r in rows) if count else 0,
                )
            result.append(scalar)
    return result


def analyze(runs):
    summaries = [row for run in runs for row in summarize_draw(run)]
    groups = defaultdict(list)
    for row in summaries:
        groups[(row["margin_ms"], row["timing"])].append(row)
    comparisons, accounting = [], []
    for (margin, timing), group in sorted(groups.items()):
        lookup = {(row["seed"], row["shape"], row["method"]): row for row in group}
        seeds = sorted({row["seed"] for row in group})
        shapes = sorted({row["shape"] for row in group})
        for metric in ("wall_ms", "segment_gpu_ms"):
            for baseline in ("no_migration", "paper_same_shape_guard"):
                for method in METHODS:
                    if method == baseline:
                        continue
                    overall = defaultdict(list)
                    for shape in shapes:
                        pairs, changed, matched = [], [], []
                        for seed in seeds:
                            first, second = lookup[seed, shape, baseline], lookup[seed, shape, method]
                            pairs.append((first[metric], second[metric]))
                            changed.append(first["swaps"] != second["swaps"])
                            if not changed[-1]:
                                matched.append((first[metric], second[metric]))
                            overall[seed].append(first[metric] / second[metric])
                        comparisons.append(dict(
                            margin_ms=margin, timing=timing, metric=metric, shape=shape,
                            baseline=baseline, method=method, swaps_differ_by_draw=changed,
                            statistics=paired_ratio(pairs),
                            same_count_only_statistics=paired_ratio(matched) if matched else None))
                    # Equal shape weight inside each draw; draws remain sampling units.
                    overall_pairs = [(geomean(overall[seed]), 1.0) for seed in seeds]
                    comparisons.append(dict(
                        margin_ms=margin, timing=timing, metric=metric, shape="all_shapes_equal_weight",
                        baseline=baseline, method=method, statistics=paired_ratio(overall_pairs)))
    for run in runs:
        args = run["metadata"]["command_args"]
        accounted_calibration = run["copy"]["calibration_wall_seconds"] + sum(
            value["shape_calibration_wall_seconds"] for value in run["calibration"].values())
        accounting.append(dict(
            run=run["path"], seed=args["seed"], margin_ms=args["margin_ms"],
            timing=args.get("timing_components", "diagnostic"),
            elapsed_post_import_seconds=run["completion"]["elapsed_seconds"],
            recorded_calibration_wall_seconds=accounted_calibration,
            calibration_fraction_of_post_import_wall=accounted_calibration /
                run["completion"]["elapsed_seconds"],
            calibration_scope="copy/reference + shape calibration; excludes later graph setup",
            bitwise_equal=run["completion"]["output_bitwise"],
        ))
    return dict(draw_summaries=summaries, comparisons=comparisons, resource_accounting=accounting)


def markdown_report(result):
    lines = ["# H2 阶段回放结果核对", "", "此报告仅分析明确指定、完成且正确性门槛通过的运行。",
             "先在每个 draw/形状/方法内取重复中位数，再按 draw 配对；CI 使用 10,000 次 draw 级 bootstrap。",
             "三个 draw 只支持机制初测；阶段容差通过不等于完整模型逐 token 无损。", ""]
    if result["excluded_runs"]:
        lines.extend(["## 未纳入的运行", ""])
        lines.extend(f"- `{row['run']}`：{row['reason']}" for row in result["excluded_runs"])
        lines.append("")
    lines.extend(["## 记录的校准和运行成本", "",
                  "校准不免费；下表仅统计显式计时的 copy/reference/shape 校准，完整资源以外层守护进程为准。", "",
                  "| seed | δ(ms) | 计时 | 记录校准(s) | 导入后运行(s) | 逐位相同 |",
                  "|---|---:|---|---:|---:|---|"])
    for row in result["resource_accounting"]:
        lines.append(f"| {row['seed']} | {row['margin_ms']:.3f} | {row['timing']} | "
                     f"{row['recorded_calibration_wall_seconds']:.3f} | "
                     f"{row['elapsed_post_import_seconds']:.3f} | {row['bitwise_equal']} |")
    lines.extend(["", "## 等权形状的配对阶段时间", "",
                  "speedup=基线/候选；这些比较允许交换数不同。额外 guard 若搬运更少，只能解释为不同准入，不能声称均衡算法更好。", "",
                  "| δ(ms) | 计时 | 指标 | 基线 | 候选 | draws | speedup | 95% CI |",
                  "|---:|---|---|---|---|---:|---:|---|"])
    for row in result["comparisons"]:
        if row["shape"] != "all_shapes_equal_weight":
            continue
        stats = row["statistics"]
        interval = "未估计" if stats["ci95"] is None else f"[{stats['ci95'][0]:.4f}, {stats['ci95'][1]:.4f}]"
        lines.append(f"| {row['margin_ms']:.3f} | {row['timing']} | {row['metric']} | "
                     f"{row['baseline']} | {row['method']} | {stats['draws']} | "
                     f"{stats['geometric_mean_speedup']:.4f} | {interval} |")
    lines.extend(["", "## 解释约束", "",
                  "- 固定旧窗口的外推失效，只回答跨形状复用的风险，不能当 FreeBalance 论文缺陷。",
                  "- 同形状 guard 使用逐 rank 保守准入，仍须查看 Attention 并发拖慢和实际 copy 尾部。",
                  "- 比较额外 guard 时，同时查看交换数、搬运字节、rank 路由负载和同 count 配对结果。",
                  "- copy stream 与 Attention 区间相交只提供执行区间证据，不代替 NVLink 硬件流量采样。",
                  "- minimal 结果没有内部窗口事件，只用于阶段总时间复测，不能补造 Attention 分解。",
                  "- δ=0.05 只有预定主 seed 时只作控制；不能把它混入 δ=0.02 的三个独立 draw。",
                  "- 这不是完整 FreeBalance planner 或完整服务 E2E 复现，没有新研究空白的结论。", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum-repeats", type=int, default=9)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    valid, excluded = [], []
    seen = set()
    for path in args.runs:
        try:
            run = load_run(path, args.minimum_repeats)
            config = run["metadata"]["command_args"]
            key = (config["seed"], config["margin_ms"], config.get("timing_components", "diagnostic"))
            if key in seen:
                raise ValueError(f"duplicate seed/margin/timing group {key}")
            seen.add(key)
            valid.append(run)
        except (ValueError, KeyError, OSError, json.JSONDecodeError) as error:
            excluded.append(dict(run=str(path), reason=str(error)))
    result = analyze(valid)
    result["excluded_runs"] = excluded
    result["scope"] = "controlled real-layer stage replay, not full model/official planner"
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (args.out / "REPORT.md").write_text(markdown_report(result))
    if result["draw_summaries"]:
        with (args.out / "draw_medians.csv").open("w", newline="") as handle:
            keys = sorted({key for row in result["draw_summaries"] for key in row})
            writer = csv.DictWriter(handle, keys)
            writer.writeheader()
            writer.writerows(result["draw_summaries"])
    print(json.dumps(dict(included_runs=len(valid), excluded_runs=len(excluded), out=str(args.out))))


if __name__ == "__main__":
    main()
