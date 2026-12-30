"""CPU checks of official selector semantics, separate from GPU measurements."""

import itertools
import random
import unittest
from unittest.mock import patch

import torch

from h1_policies import OfficialMaxUtilPolicy, next_deferred_steps, run_all


def exhaustive_reference(counts, minimum, ages, cap):
    """Independent bit-mask oracle with the official ascending-mask tie order."""
    if len(counts) <= minimum:
        return list(range(len(counts)))
    best_score = -1.0
    best = None
    for mask in range(1, 1 << len(counts)):
        indices = [i for i in range(len(counts)) if mask & (1 << i)]
        if len(indices) < minimum:
            continue
        totals = [sum(counts[i][r] for i in indices) for r in range(len(counts[0]))]
        score = sum(totals) / max(totals)
        if score > best_score:
            best_score, best = score, indices
    if cap:
        best += [i for i in range(len(counts)) if ages[i] == cap and i not in best]
    return [i for i in best if ages[i] > 0] + [i for i in best if ages[i] == 0]


class H1PolicyTests(unittest.TestCase):
    def test_cpu_does_not_initialize_cuda(self):
        self.assertFalse(torch.cuda.is_initialized())
        with patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CPU policy attempted CUDA initialization")):
            OfficialMaxUtilPolicy(2).select([[4, 0], [0, 4], [8, 0]])
        self.assertFalse(torch.cuda.is_initialized())

    def test_balanced_subset_and_mask_tie_order(self):
        policy = OfficialMaxUtilPolicy(2)
        self.assertEqual(policy.select([[4, 0], [0, 4], [4, 0], [0, 4]]), [0, 1])

    def test_minimum_is_lower_bound_not_exact_subset_size(self):
        policy = OfficialMaxUtilPolicy(2)
        self.assertEqual(policy.select([[4, 0], [0, 3], [0, 1]]), [0, 1, 2])

    def test_official_defer_cap_is_disabled_at_zero(self):
        counts = [[4, 0], [0, 4], [10, 0], [0, 1]]
        self.assertEqual(OfficialMaxUtilPolicy(2, 0).select(counts, [0, 0, 8, 0]), [0, 1])

    def test_cap_appends_and_prioritizes_deferred_chunk(self):
        policy = OfficialMaxUtilPolicy(2, 2)
        selected = policy.select([[4, 0], [0, 4], [10, 0], [0, 1]], [0, 0, 2, 0])
        self.assertEqual(selected, [2, 0, 1])
        self.assertEqual(policy.last_deferred_steps, [0, 0, 0, 1])

    def test_consecutive_deferral_reaches_existing_cap(self):
        counts = [[8, 0], [0, 8], [1, 0]]
        policy = OfficialMaxUtilPolicy(2, 2)
        ages = [0, 0, 0]
        self.assertEqual(policy.select(counts, ages), [0, 1])
        ages = policy.last_deferred_steps
        self.assertEqual(ages, [0, 0, 1])
        self.assertEqual(policy.select(counts, ages), [0, 1])
        ages = policy.last_deferred_steps
        self.assertEqual(ages, [0, 0, 2])
        self.assertEqual(policy.select(counts, ages), [2, 0, 1])

    def test_minimum_threshold_runs_all(self):
        self.assertEqual(OfficialMaxUtilPolicy(3, 1).select([[1, 0], [0, 1]], [1, 0]), [0, 1])
        self.assertEqual(run_all([[1, 0], [0, 1]]), [0, 1])

    def test_empty_and_invalid_counts(self):
        policy = OfficialMaxUtilPolicy(2)
        self.assertEqual(policy.select([]), [])
        with self.assertRaises(ValueError):
            policy.select([[0, 0]])
        with self.assertRaises(ValueError):
            policy.select([[1, -1]])

    def test_matches_independent_exhaustive_oracle(self):
        rng = random.Random(0)
        cases = 0
        for count, ranks, minimum, cap in itertools.product(range(3, 7), (2, 4), (1, 2), (0, 2)):
            policy = OfficialMaxUtilPolicy(minimum, cap)
            for _ in range(4):
                counts = [[rng.randrange(1, 20) for _ in range(ranks)] for _ in range(count)]
                ages = [rng.randrange(3) for _ in range(count)]
                expected = exhaustive_reference(counts, minimum, ages, cap)
                actual = policy.select(counts, ages)
                self.assertEqual(actual, expected)
                self.assertEqual(policy.last_deferred_steps, next_deferred_steps(ages, actual))
                cases += 1
        self.assertEqual(cases, 128)


if __name__ == "__main__":
    unittest.main()
