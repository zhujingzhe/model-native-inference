"""Confirm H2 total-stage timing without internal timestamps, with plans frozen.

Reuse one completed formal run's exact count for every shape/method. Do not
reprofile or select plans from source or confirmation performance measurements.
Only the root resource coordinator should launch this GPU helper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from h2_overlap import (AttentionReplay, StageReplay, load_cpu_weights,
                        output_diagnostics, parse_shape, save_json)
from h2_results_stats import METHODS, load_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=1100)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    source = load_run(args.source_run)
    original = source["metadata"]["command_args"]
    if original.get("timing_components", "diagnostic") != "diagnostic":
        raise ValueError("Source must be a diagnostic formal run")
    plans = {}
    for shape in source["calibration"]:
        counts = source["calibration"][shape]["selected_swaps"]
        if set(counts) != set(METHODS):
            raise ValueError(f"Incomplete source plan for {shape}")
        for method in METHODS:
            actual = {row["swaps"] for row in source["records"]
                      if row["shape_name"] == shape and row["method"] == method}
            if actual != {counts[method]}:
                raise ValueError(f"Source calibration/actual plan disagree: {shape}/{method}")
        plans[shape] = counts

    import torch
    from transformers import AutoConfig
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose exactly two reserved GPUs")
    if not all(torch.cuda.can_device_access_peer(a, b) for a, b in [(0, 1), (1, 0)]):
        raise RuntimeError("Bidirectional CUDA peer access required")
    args.out.mkdir(parents=True)
    began = time.monotonic()
    deadline = began + args.seconds
    config = AutoConfig.from_pretrained(original["model"])
    config._attn_implementation = "sdpa"
    metadata = dict(source["metadata"])
    metadata.update(
        plans_frozen_from=str(args.source_run.resolve()),
        fresh_calibration=False,
        timing_components="minimal",
        confirmation_helper=str(Path(__file__).resolve()),
        started_unix=time.time(),
        gpus=[torch.cuda.get_device_name(r) for r in (0, 1)],
        physical_visibility=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        command_args={**original, "out": str(args.out), "seconds": args.seconds,
                      "timing_components": "minimal", "window_execution": "graph"},
    )
    save_json(args.out / "metadata.json", metadata)
    save_json(args.out / "frozen_plans.json", dict(
        source=str(args.source_run.resolve()), plans=plans,
        rule="exact source count, no recalibration or timing-dependent selection"))
    copy_calibration = dict(source["copy"])
    copy_calibration.update(calibration_wall_seconds=0,
                            reused_calibration_from=str(args.source_run.resolve()))
    save_json(args.out / "copy_calibration.json", copy_calibration)
    for shape, calibration in source["calibration"].items():
        copied = dict(calibration)
        copied.update(shape_calibration_wall_seconds=0,
                      reused_calibration_from=str(args.source_run.resolve()))
        save_json(args.out / f"calibration_{shape}.json", copied)

    attention, banks = load_cpu_weights(torch, Path(original["model"]),
                                       original["layer"], original["experts_per_rank"])
    rows = []
    setup_started = time.monotonic()
    with torch.inference_mode():
        stage = StageReplay(torch, config, banks, original["experts_per_rank"], "graph")
        setup_seconds = time.monotonic() - setup_started
        for shape_index, text in enumerate(original["shapes"]):
            if time.monotonic() >= deadline:
                break
            shape = parse_shape(text)
            runners = [AttentionReplay(torch, config, attention, shape, rank,
                                       original["seed"] * 100 + rank, original["execution"])
                       for rank in (0, 1)]
            stage.prepare_tail(shape, seed=original["seed"] + 1000)
            counts = plans[shape.name]
            expected = stage.window_minimal(runners, 0).pop("output")
            # Warm every EXACT chosen operation graph; does not choose a plan.
            for method in METHODS:
                for _ in range(3):
                    stage.window_minimal(runners, counts[method], serial=(method == "serial_all"))
            for repeat in range(original["repeats"]):
                methods = list(METHODS)
                random.Random(original["seed"] + 2000 + shape_index * 100 + repeat).shuffle(methods)
                for method in methods:
                    if time.monotonic() >= deadline:
                        break
                    row = stage.window_minimal(runners, counts[method], serial=(method == "serial_all"))
                    output = row.pop("output")
                    row.update(method=method, repeat=repeat,
                               shape_name=shape.name,
                               shape=dict(batch=shape.batch, query=shape.query, prefix=shape.prefix),
                               count_frozen_from=str(args.source_run.resolve()))
                    row["output_check"] = output_diagnostics(torch, output, expected)
                    row["transfer_bytes_equal"] = stage.check_transfer(counts[method])
                    rows.append(row)
                    save_json(args.out / "records.json", rows)
                    if (not row["transfer_bytes_equal"] or not row["output_check"]["finite"]
                            or not row["output_check"]["allclose_rtol_0.04_atol_0.01"]):
                        raise AssertionError("Correctness gate failed; confirmation stopped")
                if time.monotonic() >= deadline:
                    break
            stage.release_window_graphs()
            del runners, expected
            stage.sync()
    save_json(args.out / "completion.json", dict(
        elapsed_seconds=time.monotonic() - began,
        gpu_hours_upper_bound=2 * (time.monotonic() - began) / 3600,
        setup_seconds=setup_seconds, fresh_calibration_seconds=0,
        plans_frozen_from=str(args.source_run.resolve()),
        timed_out=time.monotonic() >= deadline,
        measured_records=len(rows),
        expected_records=len(original["shapes"]) * original["repeats"] * len(METHODS),
        output_allclose=all(row["output_check"]["allclose_rtol_0.04_atol_0.01"] for row in rows),
        output_bitwise=all(row["output_check"]["bitwise_equal"] for row in rows),
        transfer_bytes_all_equal=all(row["transfer_bytes_equal"] for row in rows)))


if __name__ == "__main__":
    main()
