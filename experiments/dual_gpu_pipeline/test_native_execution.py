"""CPU coverage for forced proposal indexing and logical paged-KV comparison."""

from types import SimpleNamespace
import unittest

import torch

from vllm_migration.execution_diagnostic import ExecutionDiagnostic
from vllm_migration.analyze_trace import analyze


class ExecutionDiagnosticTests(unittest.TestCase):
    def test_trace_uses_gpu_timestamps_and_identifies_rejection(self):
        events = []
        names = ["back", "probe", "full", "full", "back"]
        # CPU enqueue intervals do not overlap, but GPU prefix/back do.
        gpu_intervals = [(10, 10), (10, 2), (12, 10), (24, 10), (34, 10)]
        for index, (name, (start, duration)) in enumerate(zip(names, gpu_intervals)):
            for category, ts, dur in (("user_annotation", index * 2, 1),
                                      ("gpu_user_annotation", start, duration)):
                events.append({"cat": category, "name": f"migration/{name}",
                               "ts": ts, "dur": dur, "pid": 0 if name == "back" else 1,
                               "args": {"External id": index}})
        report = analyze({"traceEvents": events})
        self.assertEqual(report["attempts_with_true_cross_gpu_overlap"], 1)
        self.assertEqual(report["rows"][0]["prefix_back_overlap_us"], 8)
        self.assertEqual(report["rows"][0]["branch"], "reject")
        self.assertEqual(report["rows"][0]["front_idle_before_confirmed_work_us"], 2)

    def test_override_uses_next_output_and_supports_internal_request_suffix(self):
        diagnostic = ExecutionDiagnostic.__new__(ExecutionDiagnostic)
        diagnostic.pipeline = SimpleNamespace(
            batch=SimpleNamespace(req_ids=["case-hit-abcdef12"], num_computed_tokens_np=[10]),
            model=SimpleNamespace(config=SimpleNamespace(vocab_size=100)),
            probe_output=torch.zeros(1, dtype=torch.int64))
        diagnostic.request_id, diagnostic.input_count = "case-hit", 10
        diagnostic.expected_ids = [30, 31, 32, 33]
        diagnostic.overrides = []
        for mode, expected in (("hit", 31), ("reject", 32), ("alternate", 31)):
            diagnostic.mode = mode
            diagnostic.override_proposal()
            self.assertEqual(diagnostic.pipeline.probe_output.item(), expected)
        diagnostic.pipeline.batch.num_computed_tokens_np = [11]
        diagnostic.override_proposal()
        self.assertEqual(diagnostic.pipeline.probe_output.item(), 33)

    def test_kv_normalizes_physical_block_order_and_excludes_unused_tail(self):
        diagnostic = ExecutionDiagnostic.__new__(ExecutionDiagnostic)
        cache = torch.arange(3 * 1 * 2 * 4).reshape(3, 1, 2, 4)
        metadata = SimpleNamespace(seq_lens=torch.tensor([3]),
                                   block_table=torch.tensor([[2, 0, 1]]))
        layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(kv_cache=cache)))
        diagnostic.pipeline = SimpleNamespace(pending=None, block_size=2, split=1,
                                              layers=[layer], front_meta=metadata)
        diagnostic.input_count, diagnostic.expected_ids = 2, [5, 6]
        actual = diagnostic.confirmed_kv()[0]
        self.assertEqual(actual.shape, (3, 1, 4))
        self.assertTrue(torch.equal(actual[:, 0], torch.stack((cache[2, 0, 0],
                                                              cache[2, 0, 1], cache[0, 0, 0]))))


if __name__ == "__main__":
    unittest.main()
