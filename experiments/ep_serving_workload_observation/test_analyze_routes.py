"""CPU-only route counting, sentinel handling and phase-alignment tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import analyze_routes as analysis


def routes(rows, rank=0, dtype=np.int32):
    return np.broadcast_to(np.arange(8, dtype=dtype) + rank * 64, (rows, 48, 8)).copy()


def record(prompt, generated, **extra):
    return {"source_id": "case", "prompt_tokens": prompt, "num_tokens": generated,
            "usage_completion_tokens": generated, **extra}


class RouteAnalysisTests(unittest.TestCase):
    def test_experts_slots_and_static_ranks(self):
        sample = routes(2)
        sample[1] += 64
        result = analysis.analyze_array(record(1, 2), sample)
        layer = result["scopes"]["all"]["layers"][0]
        self.assertEqual(layer["rank_assignment_counts"], [8, 8])
        self.assertEqual(layer["rank0_over_rank1"], 1)
        self.assertEqual(layer["slot_assignment_totals"], [2] * 8)
        self.assertEqual(layer["slot_expert_assignment_counts"][0][0], 1)
        self.assertEqual(layer["slot_expert_assignment_counts"][0][64], 1)
        self.assertEqual(result["scopes"]["prefill"]["totals"]["rank_assignment_counts"], [48 * 8, 0])
        self.assertEqual(result["scopes"]["decode"]["totals"]["rank_assignment_counts"], [0, 48 * 8])

    def test_sentinels_and_zero_initialized_rows_are_not_expert_zero_hotness(self):
        sample = routes(3)
        sample[1, 3, :] = 0
        sample[2, 3, :] = -1
        layer = analysis.count_layers(sample)[3]
        self.assertEqual(layer["valid_token_rows"], 1)
        self.assertEqual(layer["excluded_token_rows"], 2)
        self.assertEqual(layer["all_zero_rows"], 1)
        self.assertEqual(layer["invalid_ids"], {"-1": 8})
        self.assertEqual(layer["expert_assignment_counts"][0], 1)
        self.assertEqual(sum(layer["expert_assignment_counts"]), 8)

    def test_unsigned_255_and_other_out_of_range_ids_are_excluded_whole(self):
        sample = routes(2, dtype=np.uint16)
        sample[0, 1, 0] = 255
        sample[1, 1, 7] = 128
        layer = analysis.count_layers(sample)[1]
        self.assertEqual(layer["invalid_ids"], {"128": 1, "255": 1})
        self.assertEqual(layer["valid_token_rows"], 0)
        self.assertEqual(layer["slot_assignment_totals"], [0] * 8)
        self.assertIsNone(layer["rank0_share"])

    def test_wrong_length_retains_all_but_never_guesses_prefill_decode(self):
        result = analysis.analyze_array(record(2, 2), routes(4))
        self.assertEqual(result["split_validation"]["reason"], "forwarded_length_mismatch")
        self.assertEqual(set(result["scopes"]), {"all"})
        self.assertEqual(result["scopes"]["all"]["layers"][0]["valid_token_rows"], 4)

    def test_usage_mismatch_and_declared_shape_mismatch_disable_split(self):
        result = analysis.analyze_array(record(2, 2, usage_completion_tokens=3), routes(3))
        self.assertEqual(result["split_validation"]["reason"], "generated_token_ids_disagree_with_usage")
        result = analysis.analyze_array(record(2, 2, routes_shape=[4, 48, 8]), routes(3))
        self.assertEqual(result["split_validation"]["reason"], "declared_shape_disagrees_with_array")

    def test_single_generated_token_has_empty_decode_without_nan(self):
        result = analysis.analyze_array(record(2, 1), routes(2))
        self.assertTrue(result["split_validation"]["matched"])
        self.assertEqual(result["scopes"]["decode"]["totals"]["valid_token_layer_rows"], 0)
        self.assertIsNone(result["scopes"]["decode"]["totals"]["rank0_share"])
        json.dumps(result, allow_nan=False)

    def test_request_equal_and_token_weighted_means_are_distinct(self):
        short = analysis.analyze_array(record(1, 1), routes(1, rank=0))
        long = analysis.analyze_array(record(9, 1), routes(9, rank=1))
        result = analysis.summarize_scope([short, long], "all")
        self.assertEqual(result["request_equal_weight"]["mean_rank0_share"], 0.5)
        self.assertAlmostEqual(result["valid_token_layer_weighted"]["rank0_share"], 0.1)
        self.assertAlmostEqual(result["layers"][0]["valid_token_weighted"]["rank0_share"], 0.1)
        self.assertEqual(result["layers"][0]["request_equal_weight"]["mean_rank0_share"], 0.5)

    def test_wrong_shape_or_noninteger_ids_are_not_coerced(self):
        for sample in (np.zeros((3, 47, 8), dtype=np.int32), np.zeros((3, 48, 8), dtype=float)):
            with self.subTest(shape=sample.shape, dtype=sample.dtype), self.assertRaises(ValueError):
                analysis.analyze_array(record(2, 2), sample)

    def test_jsonl_bad_array_preserved_as_error_and_output_is_exclusive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root / "good.npy", routes(2), allow_pickle=False)
            np.save(root / "bad.npy", np.zeros((2, 47, 8), dtype=np.int32), allow_pickle=False)
            requests = root / "requests.jsonl"
            rows = [record(2, 1, routes_file="good.npy"), record(2, 1, routes_file="bad.npy"),
                    {"source_id": "warmup", "num_tokens": 1}]
            requests.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = analysis.analyze_requests(requests)
            self.assertEqual(result["loaded_route_requests"], 1)
            self.assertEqual(result["skipped_without_routes"], 1)
            self.assertEqual(len(result["errors"]), 1)
            self.assertIn("Expected (N,48,8)", result["errors"][0]["error"])
            output = root / "analysis.json"
            self.assertEqual(analysis.main(["--requests", str(requests), "--out", str(output)]), 0)
            with self.assertRaises(FileExistsError):
                analysis.main(["--requests", str(requests), "--out", str(output)])


if __name__ == "__main__":
    unittest.main()
