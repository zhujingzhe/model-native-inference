import gzip
import json
from pathlib import Path
import tempfile
import unittest

from analyze_profile import (analyze_trace, analyze_trace_payload, intersection_length,
                             interval_length, parse_iteration_logs, union_intervals)


def kernel(name, start, duration, device=0, stream=7):
    return {"name": name, "cat": "kernel", "ph": "X", "ts": start, "dur": duration,
            "pid": 100, "tid": stream, "args": {"device": device, "stream": stream}}


class ProfileAnalysisTests(unittest.TestCase):
    def test_union_and_intersection_do_not_double_count(self):
        intervals = [(0, 10), (5, 15), (15, 18), (21, 24)]
        self.assertEqual(union_intervals(intervals), [(0, 18), (21, 24)])
        self.assertEqual(interval_length(intervals), 21)
        self.assertEqual(intersection_length(intervals, [(8, 22)]), 11)

    def test_gpu_nccl_overlap_not_cumulative_duration(self):
        payload = {"traceEvents": [kernel("unknown_math", 0, 10),
                                   kernel("ncclDevKernel_ReduceScatter", 5, 10, stream=11),
                                   kernel("unknown_math", 20, 5),
                                   {"name": "nccl:all_gather CPU", "ph": "X", "cat": "cpu_op", "ts": 0, "dur": 1000},
                                   {"name": "Memcpy", "ph": "X", "cat": "gpu_memcpy", "ts": 0, "dur": 30}]}
        row = analyze_trace_payload(payload)["devices"][0]
        self.assertEqual(row["kernel_event_count"], 3)
        self.assertEqual(row["kernel_duration_sum_us_not_critical_path"], 25)
        self.assertEqual(row["kernel_union_busy_us"], 20)
        self.assertEqual(row["gaps_without_kernel_within_observed_span_us"], 5)
        self.assertEqual(row["nccl_named_kernel_union_us"], 10)
        self.assertEqual(row["nccl_other_kernel_overlap_us"], 5)
        self.assertEqual(row["nccl_without_other_kernel_us_not_exposed_latency"], 5)

    def test_devices_are_independent_and_invalid_times_skipped(self):
        bad = kernel("bad", 0, -1)
        missing = kernel("missing", 2, 5)
        missing.pop("args")
        report = analyze_trace_payload([kernel("a", 0, 5, 0), kernel("b", 0, 7, 1), bad, missing])
        self.assertEqual(report["invalid_kernel_events_skipped"], 1)
        self.assertEqual(len(report["devices"]), 3)
        unresolved = next(row for row in report["devices"] if row["device"].startswith("unresolved"))
        self.assertEqual(unresolved["device_resolution"], "unresolved_profiler_pid")

    def test_empty_and_bad_schema(self):
        self.assertEqual(analyze_trace_payload({"traceEvents": []})["devices"], [])
        with self.assertRaises(ValueError):
            analyze_trace_payload({"arbitrary": []})

    def test_plain_and_gzip_trace(self):
        payload = {"traceEvents": [kernel("a", 1, 3)], "displayTimeUnit": "ns"}
        with tempfile.TemporaryDirectory() as td:
            plain, compressed = Path(td) / "trace.json", Path(td) / "trace.json.gz"
            plain.write_text(json.dumps(payload))
            with gzip.open(compressed, "wt") as handle:
                json.dump(payload, handle)
            self.assertEqual(analyze_trace(plain)["devices"], analyze_trace(compressed)["devices"])
            self.assertEqual(analyze_trace(plain)["devices"][0]["kernel_union_busy_us"], 3)

    def test_mixed_requires_same_iteration_not_adjacent_batches(self):
        text = "\n".join([
            "INFO Engine 000: Iteration(1): 1 context requests, 64 context tokens, 0 generation requests, 0 generation tokens, iteration elapsed time: 9.00 ms, GPU KV cache usage: 1.5%",
            "INFO Engine 000: Iteration(2): 0 context requests, 0 context tokens, 4 generation requests, 4 generation tokens, iteration elapsed time: 3.00 ms, GPU KV cache usage: 1.5%",
            "INFO Engine 001: Iteration(8): 1 context requests, 64 context tokens, 4 generation requests, 4 generation tokens, iteration elapsed time: 10.50 ms, GPU KV cache usage: 2.0%",
            "INFO Engine 001: Iteration(9): 1 context requests, 8 context tokens, 1 generation requests, 1 generation tokens, iteration elapsed time: 1.00 ms (dummy), GPU KV cache usage: 2.0%",
        ])
        report = parse_iteration_logs(text)
        self.assertEqual(report["by_engine"]["0"]["mixed_same_iteration_record_count"], 0)
        self.assertEqual(report["by_engine"]["1"]["mixed_same_iteration_record_count"], 1)
        self.assertEqual(report["by_engine"]["1"]["dummy_record_count"], 1)
        self.assertEqual(report["records"][2]["kv_usage_percent"], 2)

    def test_duplicate_iterations_reported_and_ansi_removed(self):
        line = "\x1b[32mINFO\x1b[0m Engine 000: Iteration(1): 1 context requests, 16 context tokens, 1 generation requests, 1 generation tokens, iteration elapsed time: 1.00 ms"
        report = parse_iteration_logs(line + "\n" + line)
        self.assertEqual(report["by_engine"]["0"]["duplicate_iteration_index_record_count"], 1)

    def test_execute_annotation_exact_counts(self):
        events = [
            {"name": "execute_65_context_1(sq64sk100sqsq4096sqsk6400)_generation_1(sq1sk90sqsq1sqsk90)", "cat": "user_annotation", "ph": "X", "ts": 5, "dur": 20},
            {"name": "execute_context_0(0)_generation_1(1)", "cat": "user_annotation", "ph": "X", "ts": 30, "dur": 10},
        ]
        report = analyze_trace_payload(events)
        self.assertEqual(len(report["execute_annotation_events"]), 2)
        self.assertEqual(report["mixed_execute_annotation_event_count"], 1)
        self.assertEqual(report["devices"], [])

    def test_matching_cpu_gpu_annotations_are_not_extra_iterations(self):
        name = "execute_65_context_1(sq64sk100sqsq4096sqsk6400)_generation_1(sq1sk90sqsq1sqsk90)"
        events = [
            {"name": name, "cat": "user_annotation", "ph": "X", "ts": 5, "dur": 20},
            {"name": name, "cat": "gpu_user_annotation", "ph": "X", "ts": 10, "dur": 13},
        ]
        report = analyze_trace_payload(events)
        self.assertEqual(report["execute_annotation_event_count_by_category"],
                         {"user_annotation": 1, "gpu_user_annotation": 1})
        self.assertEqual(report["cpu_execute_annotation_scope_summary"]["event_count"], 1)
        self.assertEqual(report["cpu_execute_annotation_scope_summary"]["mixed_context_generation_token_scope_count"], 1)
        self.assertEqual(report["cpu_execute_annotation_scope_summary"]["scope_span_us"], 20)


if __name__ == "__main__":
    unittest.main()
