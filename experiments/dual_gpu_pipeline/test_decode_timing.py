"""CPU checks for the first-token timing boundary and paired decode metrics."""

import csv
import asyncio
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from benchmark_dual_gpu import timed_phases
from benchmark_multidata_predictor import summarize
from cuda_graph_inference import CUDAGraphGreedyInference, EagerGreedyInference
from report_layer_checkpoint_search import report_decode


class DecodeTimingTests(unittest.TestCase):
    def test_timer_counts_n_minus_one_and_synchronizes(self):
        def generate(inputs, tokens, *, on_prefill_complete):
            on_prefill_complete()
            return torch.arange(tokens), {"hits": 1}

        runner = SimpleNamespace(generate_ids=generate)
        with patch("benchmark_dual_gpu.sync_devices") as sync, patch(
                "benchmark_dual_gpu.time.perf_counter", side_effect=[10.0, 12.0, 15.0]):
            ids, timing, stats = timed_phases(runner, None, 4)
        self.assertEqual(sync.call_count, 3)
        self.assertEqual(ids.tolist(), [0, 1, 2, 3])
        self.assertEqual(stats, {"hits": 1})
        self.assertEqual(timing["prefill_seconds"], 2.0)
        self.assertEqual(timing["decode_seconds"], 3.0)
        self.assertEqual(timing["total_seconds"], 5.0)
        self.assertEqual(timing["decode_tokens"], 3)
        self.assertEqual(timing["decode_ms_per_token"], 1000.0)

    def test_timer_rejects_no_decode_and_missing_or_duplicate_boundary(self):
        with self.assertRaises(ValueError):
            timed_phases(None, None, 1)
        for count in (0, 2):
            def generate(inputs, tokens, *, on_prefill_complete):
                for _ in range(count):
                    on_prefill_complete()
                return torch.arange(tokens)
            with self.subTest(boundaries=count), patch("benchmark_dual_gpu.sync_devices"):
                with self.assertRaises(RuntimeError):
                    timed_phases(SimpleNamespace(generate_ids=generate), None, 3)

    def test_single_gpu_hook_is_after_first_token_before_decode(self):
        for cls in (EagerGreedyInference, CUDAGraphGreedyInference):
            with self.subTest(runner=cls.__name__):
                runner = cls.__new__(cls)
                runner.device, runner.cache = torch.device("cpu"), None
                runner.max_seq_len, runner.max_new_tokens = 16, 3
                runner.positions = torch.arange(16).view(-1, 1)
                runner.output_ids = torch.full((3,), -1, dtype=torch.long)
                events = []

                def model(ids, positions, cache):
                    events.append("prefill" if not events else "decode")
                    logits = torch.zeros(1, ids.shape[1], 4)
                    logits[..., 2] = 1
                    return logits

                def replay(ids, positions, output_index):
                    events.append("decode")
                    runner.output_ids[output_index] = 2
                    return torch.tensor([2])

                def boundary():
                    self.assertEqual(events, ["prefill"])
                    self.assertEqual(runner.output_ids.tolist(), [2, -1, -1])
                    events.append("boundary")

                runner.model, runner.replay = model, replay
                result = runner.generate_ids(torch.tensor([[1, 0]]), 3, on_prefill_complete=boundary)
                self.assertEqual(events, ["prefill", "boundary", "decode", "decode"])
                self.assertEqual(result.tolist(), [2, 2, 2])

    @staticmethod
    def records():
        records = []
        for prompt, tokens, duration in ((0, 3, 2.0), (1, 5, 8.0)):
            for rnd in range(2):
                for name, scale, prefill in (("single_graph", 1, 20), ("selected", 0.5, 40)):
                    seconds = duration * scale
                    records.append({"dataset": "math", "prompt_key": f"math:{prompt}",
                                    "round": rnd, "name": name, "seconds": prefill + seconds,
                                    "tokens": tokens, "stats": {}, "exact_match": True,
                                    "phase_timing": {"decode_seconds": seconds,
                                                     "decode_tokens": tokens - 1,
                                                     "prefill_seconds": prefill,
                                                     "total_seconds": prefill + seconds,
                                                     "stats": {}, "exact_match": True}})
        return records

    def test_decode_speedup_excludes_prefill_and_uses_weighted_tokens(self):
        records = self.records()
        total = summarize(records, bootstraps=0)
        self.assertLess(total["overall"]["selected"]["speedup"], 1)
        decoded = summarize(records, bootstraps=100, decode=True)
        row = decoded["overall"]["selected"]
        self.assertEqual(row["speedup"], 2)
        self.assertEqual(row["prompt_bootstrap_95ci"], [2, 2])
        self.assertEqual(row["tokens"], 12)
        self.assertAlmostEqual(row["decode_ms_per_token"], 10000 / 12)
        self.assertAlmostEqual(row["tok_s"], 12 / 10)
        self.assertEqual(row["prefill_mean_ms"], 40000)

    def test_decode_requires_matching_rounds_and_lengths(self):
        records = self.records()
        with self.assertRaises(ValueError):
            summarize(records[:-1], decode=True)
        records[-1]["tokens"] += 1
        records[-1]["phase_timing"]["decode_tokens"] += 1
        with self.assertRaises(ValueError):
            summarize(records, decode=True)

    def test_decode_cannot_be_reconstructed_from_old_totals(self):
        records = self.records()
        for record in records:
            del record["phase_timing"]
        summarize(records, bootstraps=0)
        with self.assertRaises(KeyError):
            summarize(records, decode=True)

    def test_decode_rejects_counting_first_token(self):
        records = self.records()
        records[-1]["phase_timing"]["decode_tokens"] = records[-1]["tokens"]
        with self.assertRaises(ValueError):
            summarize(records, decode=True)

    def test_report_keeps_decode_and_total_separate_without_overwriting(self):
        records = self.records()
        records += [{**r, "name": "reference17"} for r in records if r["name"] == "selected"]
        for record in records:
            record["dataset"] = "gsm8k"
            record["prompt_key"] = record["prompt_key"].replace("math:", "gsm8k:")
        measured = {"completed": True, "selection": {"layer": 18, "checkpoint": 0},
                    "blocks": [{"phase": "test", "records": records}]}
        with tempfile.TemporaryDirectory(prefix="decode-timing-test-") as directory:
            root = Path(directory)
            (root / "performance_decode.json").write_text(json.dumps(measured))
            (root / "REPORT.md").write_text("original report")
            report_decode(root)
            with (root / "decode_speed.csv").open() as f:
                rows = list(csv.DictReader(f))
            row = next(r for r in rows if r["scope"] == "短任务汇总" and r["name"] == "selected")
            self.assertEqual(float(row["decode_speedup"]), 2)
            self.assertLess(float(row["total_speedup"]), 1)
            self.assertIn("N-1", (root / "DECODE_REPORT.md").read_text())
            self.assertEqual((root / "REPORT.md").read_text(), "original report")
            with self.assertRaises(FileExistsError):
                report_decode(root)


class NativeEngineTimingTests(unittest.TestCase):
    @staticmethod
    def fake_modules():
        return {
            "vllm": SimpleNamespace(SamplingParams=lambda **kwargs: kwargs),
            "vllm.sampling_params": SimpleNamespace(
                RequestOutputKind=SimpleNamespace(DELTA="delta")),
        }

    def test_stream_timing_excludes_first_token_and_counts_coalesced_deltas(self):
        from vllm_migration.benchmark_native import generate

        async def stream(**kwargs):
            self.assertEqual(kwargs["sampling_params"]["output_kind"], "delta")
            for ids in ([4], [5, 6]):
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids)])

        with patch.dict(sys.modules, self.fake_modules()), patch(
                "vllm_migration.benchmark_native.time.perf_counter",
                side_effect=[10, 12, 14, 15]):
            row = asyncio.run(generate(SimpleNamespace(generate=stream), [1], 3, "req"))
        self.assertEqual(row["ids"], [4, 5, 6])
        self.assertEqual(row["prefill_seconds"], 2)
        self.assertEqual(row["decode_seconds"], 3)
        self.assertEqual(row["total_seconds"], 5)
        self.assertEqual(row["decode_tokens"], 2)
        self.assertEqual(row["decode_ms_per_token"], 1500)

    def test_stream_rejects_unobservable_first_token_boundary(self):
        from vllm_migration.benchmark_native import generate

        async def stream(**kwargs):
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[4, 5])])

        with patch.dict(sys.modules, self.fake_modules()), self.assertRaises(RuntimeError):
            asyncio.run(generate(SimpleNamespace(generate=stream), [1], 2, "req"))

    def test_stream_rejects_incomplete_output(self):
        from vllm_migration.benchmark_native import generate

        async def stream(**kwargs):
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[4])])

        with patch.dict(sys.modules, self.fake_modules()), self.assertRaises(RuntimeError):
            asyncio.run(generate(SimpleNamespace(generate=stream), [1], 3, "req"))

    def test_native_summary_uses_total_decode_tokens_over_total_time(self):
        from vllm_migration.benchmark_native import summarize as native_summary

        records = [
            {"dataset": "math", "decode_tokens": n, "decode_seconds": seconds,
             "prefill_seconds": 10, "total_seconds": 10 + seconds,
             "repeat_exact": True}
            for n, seconds in ((2, 1), (8, 8))
        ]
        row = native_summary(records)["all"]
        self.assertEqual(row["decode_ms_per_token"], 900)
        self.assertAlmostEqual(row["decode_tok_s"], 10 / 9)

    def test_native_pairing_keeps_d_separate_and_rejects_token_mismatch(self):
        import copy
        from vllm_migration.report import paired_speedup

        base = {"completed": True, "versions": {"vllm": "0.30.0"},
                "split": "validation", "engine_args": {
                    "model": "qwen3", "dtype": "bfloat16", "kv_cache_dtype": "auto",
                    "max_model_len": 4096, "enable_prefix_caching": False,
                    "generation_config": "vllm"},
                "records": [{"dataset": "math", "source_id": i, "round": 0,
                             "input_ids": [1], "ids": [2, 3, 4], "decode_tokens": 2,
                             "decode_seconds": 2, "total_seconds": 3} for i in range(2)]}
        candidate = copy.deepcopy(base)
        for row in candidate["records"]:
            row["decode_seconds"], row["total_seconds"] = 1, 4
        comparison = paired_speedup(base, candidate, bootstrap_samples=20)["all"]
        self.assertEqual(comparison["decode_speedup"], 2)
        self.assertEqual(comparison["total_speedup"], 0.75)
        self.assertEqual(comparison["decode_prompt_bootstrap_95ci"], [2, 2])
        candidate["timing_valid"] = False
        with self.assertRaises(ValueError):
            paired_speedup(base, candidate)
        candidate["timing_valid"] = True
        candidate["records"][0]["ids"][-1] = 5
        with self.assertRaises(ValueError):
            paired_speedup(base, candidate)


if __name__ == "__main__":
    unittest.main()
