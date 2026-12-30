"""CPU policy checks for the bounded Dense width experiment."""
import unittest

from dense_width_explore import choose_blocks, policy, summaries


class DenseWidthTests(unittest.TestCase):
    def test_block_selection_is_aligned_deterministic_and_sorted(self):
        self.assertEqual(choose_blocks([[1, 7, 4, 3], [2, 2, 2, 2]], [2, 2]), [[1, 2], [2, 3]])
        with self.assertRaises(AssertionError):
            choose_blocks([[1, 2]], [0])

    def test_policy_rejects_duplicate_or_invalid_indices(self):
        self.assertEqual(policy('ok', [[0, 1]]*36, [35])['bits'], 8)
        for bad in ([[0, 0]]*36, [[48]]*36, [[]]*36):
            with self.assertRaises(AssertionError):
                policy('bad', bad, [])

    def test_summary_uses_prompt_medians_not_repeat_as_samples(self):
        records = []
        for repeat, delay in enumerate([10, 100, 12]):
            base = dict(decode_ms=20, d_tokens=2, tokens=[1, 2, 3])
            spec = dict(decode_ms=delay, d_tokens=2, tokens=[1, 2, 3], rounds=1, accepted=1)
            records.append(dict(id='p', dataset='gsm8k', repeat=repeat, baseline=base, result=spec))
        result = summaries(records)
        self.assertEqual(result['overall']['prompts'], 1)
        self.assertEqual(result['overall']['spec_ms_per_token'], 6)
        self.assertAlmostEqual(result['overall']['speedup'], 20/12)


if __name__ == '__main__':
    unittest.main()
