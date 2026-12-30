import unittest
import json
from pathlib import Path
import tempfile

from analyze_serving import (analyze, classify, distribution, event_stats,
                             parse_prometheus, prometheus_difference,
                             load_completion_and_plans, compare_requests)


def request(**overrides):
    value = {"phase": "content_qps1", "repeat": 1, "source_id": "a", "status": "success",
             "sent_s": 10., "planned_s": 9.9, "finished_s": 12., "e2e_s": 2., "ttft_s": .5,
             "num_tokens": 4, "events": [{"t_s": 10.5, "token_ids": [1, 2], "text": "a"},
                 {"t_s": 10.8, "token_ids": [3, 4], "text": "b"}]}
    value.update(overrides)
    return value


class AnalysisTests(unittest.TestCase):
    def test_quantiles_are_explicit_linear(self):
        result = distribution([1., 2., 3., 4.])
        self.assertEqual(result["p50"], 2.5)
        self.assertAlmostEqual(result["p95"], 3.85)
        self.assertIsNone(distribution([])["p95"])

    def test_failure_denominator_and_timeout_not_success(self):
        rows = [request(), request(source_id="b", status="timeout", error="timeout", e2e_s=180., finished_s=190.),
                request(source_id="c", status="running", finished_s=None, e2e_s=None)]
        summary = analyze(rows, expected_count=4)["by_phase_repeat"][0]
        self.assertEqual(summary["request_outcomes"], {"success": 1, "failed": 1, "incomplete": 1})
        self.assertEqual(summary["success_e2e_s"]["n"], 1)
        self.assertEqual(summary["all_terminal_e2e_s"]["n"], 2)
        self.assertAlmostEqual(summary["non_success_fraction"], 2 / 3)
        self.assertEqual(analyze(rows, expected_count=4)["missing_expected_request_records"], 1)

    def test_stream_events_are_not_token_itl(self):
        gaps, counts, invalid = event_stats(request())
        self.assertAlmostEqual(gaps[0], .3)
        self.assertEqual(counts, [2, 2])
        self.assertEqual(invalid, 0)
        summary = analyze([request()])["by_phase_repeat"][0]
        self.assertEqual(summary["sse_event_gap_s_descriptive_only"]["n"], 1)
        self.assertEqual(summary["sse_events_with_multiple_token_ids"], 2)

    def test_repeat_separation_and_source_median(self):
        result = analyze([request(), request(repeat=2, e2e_s=4., finished_s=14.)])
        self.assertEqual(len(result["by_phase_repeat"]), 2)
        self.assertEqual(result["by_phase_source_median_descriptive"][0]["source_median_e2e_s_success_conditioned"]["p50"], 3.)

    def test_invalid_status_and_reversed_time(self):
        self.assertEqual(classify(request(status=500))[0], "failed")
        self.assertEqual(classify(request(status="mystery"))[0], "invalid")
        self.assertEqual(classify(request(finished_s=9))[0], "invalid")

    def test_prometheus_labels_and_histogram_deltas(self):
        before = '# TYPE vllm:request_queue_seconds histogram\nvllm:request_queue_seconds_sum{model="m,a"} 4\nvllm:request_queue_seconds_count{model="m,a"} 2\nvllm:request_queue_seconds_bucket{le="+Inf",model="m,a"} 2\n# TYPE waiting gauge\nwaiting 1\n'
        after = before.replace('} 4', '} 10').replace('} 2', '} 5').replace('waiting 1', 'waiting 3')
        self.assertEqual(parse_prometheus(before)["errors"], [])
        result = prometheus_difference(before, after)
        self.assertEqual(len(result["monotonic_deltas"]), 3)
        self.assertEqual(result["histogram_or_summary_means_from_deltas"][0]["mean"], 2.)
        self.assertEqual(result["gauge_endpoints"][0]["difference_not_integral"], 2.)

    def test_prometheus_reset_invalid_not_negative_delta(self):
        result = prometheus_difference('# TYPE requests counter\nrequests_total 10\n', '# TYPE requests counter\nrequests_total 2\n')
        self.assertEqual(len(result["counter_resets_delta_invalid"]), 1)
        self.assertEqual(result["monotonic_deltas"], [])

    def test_prometheus_snapshots_grouped_by_repeat(self):
        metrics = [{"phase": "x", "repeat": 1, "t_s": 1, "text": '# TYPE requests counter\nrequests 1\n'},
                   {"phase": "x", "repeat": 1, "t_s": 2, "text": '# TYPE requests counter\nrequests 4\n'},
                   {"phase": "x", "repeat": 2, "t_s": 3, "text": '# TYPE requests counter\nrequests 4\n'}]
        result = analyze([], metrics)["native_metrics_first_last_by_phase_repeat"]
        self.assertEqual(result[0]["monotonic_deltas"][0]["delta"], 3)
        self.assertEqual(result[1]["error"], "fewer_than_two_text_snapshots")

    def test_warmup_excluded_and_full_phase_wall_used(self):
        completion = {"phases": [{"name": "content_qps1", "repeat": 1, "n": 2, "wall_s": 20.}]}
        result = analyze([request(), request(phase="warmup")], completion=completion)
        self.assertEqual(result["formal_request_record_count"], 1)
        self.assertEqual(result["warmup_request_record_count"], 1)
        self.assertEqual(len(result["by_phase_repeat"]), 1)
        self.assertIsNone(result["by_phase_repeat"][0]["successful_requests_per_s"])
        self.assertEqual(result["by_phase_repeat"][0]["missing_phase_request_records"], 1)

    def test_complete_phase_uses_full_phase_wall_for_throughput(self):
        completion = {"phases": [{"name": "content_qps1", "repeat": 1, "n": 1, "wall_s": 20.}]}
        phase = analyze([request()], completion=completion)["by_phase_repeat"][0]
        self.assertEqual(phase["successful_requests_per_s"], .05)

    def test_plan_only_incomplete_phase_is_not_zero_failure_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "plan_content_qps1_r0.json").write_text(json.dumps([
                {"source_id": "a", "arrival_s": 0}, {"source_id": "b", "arrival_s": 1}]))
            completion, errors = load_completion_and_plans(root)
            self.assertFalse(errors)
            result = analyze([], completion=completion)
            phase = result["by_phase_repeat"][0]
            self.assertEqual(phase["missing_phase_request_records"], 2)
            self.assertEqual(phase["planned_source_ids_without_terminal_records"], ["a", "b"])
            self.assertIsNone(phase["non_success_fraction"])
            self.assertEqual(phase["planned_completion_coverage"], 0)

    def test_actual_unix_boundary_snapshots_prioritized(self):
        completion = {"phases": [{"name": "x", "repeat": 0, "n": 0,
                                  "started_unix": 101., "ended_unix": 109., "wall_s": 8.}]}
        metrics = [
            {"unix": 100., "phase": "x", "repeat": 0, "boundary": "start", "status": 200,
             "text": '# TYPE requests counter\nrequests 2\n'},
            {"unix": 105., "status": 200, "text": '# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting 7\n'},
            {"unix": 110., "phase": "x", "repeat": 0, "boundary": "end", "status": 200,
             "text": '# TYPE requests counter\nrequests 5\n'},
        ]
        phase = analyze([], metrics, completion=completion)["native_metrics_first_last_by_phase_repeat"][0]
        self.assertEqual(phase["snapshot_selection"], "explicit_phase_boundary_snapshots")
        self.assertEqual(phase["monotonic_deltas"][0]["delta"], 3)
        self.assertEqual(phase["periodic_gauge_observations"][0]["samples"][0]["value"], 7)
        self.assertEqual(phase["start_snapshot_before_phase_s"], 1)

    def test_shape_and_usage_violations_invalid_despite_http200(self):
        self.assertEqual(classify(request(status=200, trace_shape_matches=False))[0], "invalid")
        self.assertEqual(classify(request(status=200, token_ids_match_usage=False))[0], "invalid")

    def test_d_delivery_not_end_marker_delay(self):
        phase = analyze([request(d_delivery_s=.3, last_token_s=.8)])["by_phase_repeat"][0]
        self.assertAlmostEqual(phase["success_first_to_last_sse_token_delivery_s_not_gpu_decode_time"]["p50"], .3)
        self.assertAlmostEqual(phase["success_first_token_to_request_end_s"]["p50"], 1.5)

    def test_compare_exact_ids_and_different_eos_length(self):
        first = request(ignore_eos=False)
        second = request(ignore_eos=False, events=[{"t_s": .5, "token_ids": [1, 2, 3]}], num_tokens=3)
        comparison = compare_requests([first], [second])
        phase = comparison["by_phase"][0]
        self.assertEqual(phase["different_output_length_pairs_n"], 1)
        self.assertEqual(phase["token_ids_exact_fraction_among_success_known"], 0)
        self.assertEqual(phase["source_median_left_over_right_latency_ratios_exact_output_only_descriptive"]["e2e_s"]["n"], 0)

    def test_compare_reports_trace_usage_mismatch(self):
        first = request(ignore_eos=True, max_tokens=4, usage_completion_tokens=4)
        second = request(ignore_eos=True, max_tokens=4, usage_completion_tokens=3, token_ids_match_usage=False)
        comparison = compare_requests([first], [second])
        self.assertEqual(comparison["trace_or_usage_violations"][0]["side"], "right")
        self.assertIn("usage_not_requested_max_tokens", comparison["trace_or_usage_violations"][0]["issues"])

    def test_prometheus_summary_quantile_not_counter(self):
        before = '# TYPE request_seconds summary\nrequest_seconds{quantile="0.5"} 10\n'
        after = before.replace('} 10', '} 2')
        result = prometheus_difference(before, after)
        self.assertEqual(result["counter_resets_delta_invalid"], [])
        self.assertEqual(result["gauge_endpoints"][0]["difference_not_integral"], -8)


if __name__ == "__main__":
    unittest.main()
