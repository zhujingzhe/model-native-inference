import types
import unittest

import torch

from exploration_eval import compare_eos_outputs, eos_prompt_summary, generate_eos, paired_eos_summary, score_gsm8k


class FakeRunner:
    """Position-driven target; intentionally wrong draft exercises KV rewind."""
    def __init__(self, target, draft=None, eos=99, max_cache=512):
        self.target, self.draft = target, draft or target
        self.max_cache, self.ks = max_cache, [2]
        self.token = torch.zeros((1, 1), dtype=torch.long)
        self.start = torch.tensor(0)
        self.history = torch.empty((1, 256), dtype=torch.long)
        self.inputs = {1: self.token, 3: torch.zeros((1, 3), dtype=torch.long)}
        self.drafts = torch.zeros((1, 2), dtype=torch.long)
        self.graphs = {('full', 1): None, ('full', 3): None, ('base', 1): None}
        self.h = types.SimpleNamespace(model=types.SimpleNamespace(
            generation_config=types.SimpleNamespace(eos_token_id=eos)))
        self.calls = []

    def prefill(self, ids):
        self.prompt = ids.shape[1]
        self.start.fill_(self.prompt)
        self.token.fill_(self.target[0])

    def replay(self, action, q):
        prefix = int(self.start)
        self.calls.append((action, q, prefix))
        index = prefix - self.prompt + 1
        source = self.target if action == 'full' else self.draft
        output = torch.tensor([source[index:index + q]])
        assert output.shape == (1, q)
        if q == 1:
            self.token.copy_(output)
        self.start.add_(q)
        return output


class EosEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[11, 12, 13]])

    def test_baseline_stops_first_eos(self):
        runner = FakeRunner([1, 2, 99, 4, 5])
        result = generate_eos(runner, self.ids, n=5)
        self.assertEqual(result['tokens'], [1, 2, 99])
        self.assertEqual(result['d_tokens'], 2)
        self.assertEqual(result['stop_reason'], 'eos')
        self.assertEqual(len(runner.calls), 2)

    def test_first_token_eos_no_decode(self):
        runner = FakeRunner([99])
        result = generate_eos(runner, self.ids, n=8, action='base', k=2)
        self.assertEqual(result['tokens'], [99])
        self.assertEqual(result['d_tokens'], 0)
        self.assertEqual(runner.calls, [])

    def test_eos_inside_accepted_burst_discards_following(self):
        runner = FakeRunner([1, 99, 3, 4, 5])
        result = generate_eos(runner, self.ids, n=5, action='base', k=2)
        self.assertEqual(result['tokens'], [1, 99])
        self.assertEqual(result['accepted'], 2)
        self.assertEqual(result['accepted_emitted'], 1)
        self.assertEqual(result['bonus'], 1)
        self.assertEqual(result['bonus_emitted'], 0)
        self.assertEqual(result['discarded_after_eos'], 2)
        self.assertEqual(int(runner.start), 4)
        self.assertEqual(int(runner.token), 99)

    def test_eos_bonus(self):
        runner = FakeRunner([1, 2, 3, 99, 5])
        result = generate_eos(runner, self.ids, n=5, action='base', k=2)
        self.assertEqual(result['tokens'], [1, 2, 3, 99])
        self.assertEqual(result['bonus_emitted'], 1)

    def test_eos_correction(self):
        runner = FakeRunner([1, 2, 99, 4, 5], draft=[1, 2, 77, 4, 5])
        result = generate_eos(runner, self.ids, n=5, action='base', k=2)
        self.assertEqual(result['tokens'], [1, 2, 99])
        self.assertEqual(result['rejected'], 1)
        self.assertEqual(result['accepted'], 1)

    def test_reject_rolls_back_before_next_round(self):
        target = list(range(1, 15))
        runner = FakeRunner(target, draft=[70] * 14)
        result = generate_eos(runner, self.ids, n=7, action='base', k=2)
        self.assertEqual(result['tokens'], target[:7])
        verification_prefixes = [p for action, q, p in runner.calls if q == 3]
        self.assertEqual(verification_prefixes, [3, 4, 5, 6])
        self.assertEqual(result['rejected'], 4)
        self.assertEqual(result['tail'], 2)

    def test_max_length_and_exact_cache_capacity(self):
        runner = FakeRunner(list(range(1, 20)), max_cache=9)
        result = generate_eos(runner, self.ids, n=7, action='base', k=2)
        self.assertEqual(result['tokens'], list(range(1, 8)))
        self.assertEqual(result['stop_reason'], 'max_tokens')
        self.assertEqual(int(runner.start), 9)
        self.assertTrue(all(prefix + q <= 9 for _, q, prefix in runner.calls))
        with self.assertRaises(AssertionError):
            generate_eos(runner, self.ids, n=8)
        with self.assertRaises(AssertionError):
            generate_eos(runner, self.ids, n=0)

    def test_multiple_eos_and_n_one(self):
        runner = FakeRunner([1, 98, 3, 4], eos=[98, 99])
        self.assertEqual(generate_eos(runner, self.ids, n=4)['tokens'], [1, 98])
        result = generate_eos(runner, self.ids, n=1, action='base', k=2)
        self.assertEqual(result['tokens'], [1])
        self.assertEqual(result['stop_reason'], 'max_tokens')

    def test_eos_comparison_does_not_hide_different_stops(self):
        a = dict(tokens=[1, 99, 7], eos_token_ids=[99])
        b = dict(tokens=[1, 99], eos_token_ids=[99])
        self.assertTrue(compare_eos_outputs(a, b)['equal'])
        self.assertFalse(compare_eos_outputs(a, dict(tokens=[1]))['equal'])

    def test_summary_uses_each_methods_actual_denominator(self):
        def result(tokens, d_ms):
            return dict(tokens=tokens, d_tokens=len(tokens) - 1, actual_tokens=len(tokens),
                        decode_ms=d_ms, prefill_ms=1., stop_reason='eos', eos_token_ids=[99])
        row = dict(baseline=result([1, 2, 99], 10.), result=result([1, 2, 3, 4, 99], 12.))
        summary = paired_eos_summary([row])
        self.assertEqual(summary['baseline_ms_per_token'], 5.)
        self.assertEqual(summary['spec_ms_per_token'], 3.)
        self.assertAlmostEqual(summary['speedup'], 5 / 3)
        self.assertAlmostEqual(summary['total_decode_time_ratio'], 10 / 12)
        self.assertEqual(summary['equal_lengths'], 0)
        zero = result([99], .01)
        self.assertIsNone(paired_eos_summary([dict(baseline=zero, result=zero)])['speedup'])
        self.assertEqual(paired_eos_summary([]), dict(pairs=0))

    def test_optional_quality_requires_reference_and_completed_answer(self):
        self.assertFalse(score_gsm8k(dict(dataset='gsm8k'), '42', True)['evaluable'])
        row = dict(dataset='gsm8k', answer='calculation...\n#### 1,234')
        self.assertTrue(score_gsm8k(row, 'The answer is 1234.', True)['correct'])
        self.assertFalse(score_gsm8k(row, 'We calculate 1234', True)['extracted'])
        self.assertIsNone(score_gsm8k(row, '\\boxed{1234}', False)['correct'])

    def test_prompt_summary_medians_stratification_and_denominators(self):
        def result(tokens, elapsed):
            return dict(tokens=tokens, actual_tokens=len(tokens), d_tokens=len(tokens) - 1,
                        decode_ms=elapsed, prefill_ms=1., stop_reason='eos', eos_token_ids=[99])
        rows = []
        # One prompt per domain fixes stratum composition: every bootstrap ratio
        # must use both prompts exactly once, regardless of the three repeats.
        for prompt_id, scale in [('a', 1.), ('b', 2.)]:
            for repeat, timing in enumerate([2., 1., 100.]):
                rows.append(dict(id=prompt_id, dataset=prompt_id, repeat=repeat,
                    baseline=result([1, 2, 99], 10 * timing * scale),
                    result=result([1, 2, 3, 4, 99], 12 * timing * scale)))
        summary = eos_prompt_summary(rows)
        self.assertEqual(summary['raw_pairs'], 6)
        self.assertEqual(summary['prompts'], 2)
        overall = summary['overall']
        self.assertEqual(overall['baseline_decode_ms'], 60.)
        self.assertEqual(overall['spec_decode_ms'], 72.)
        self.assertEqual(overall['baseline_d_tokens'], 4)
        self.assertEqual(overall['spec_d_tokens'], 8)
        self.assertAlmostEqual(overall['speedup'], 5 / 3)
        self.assertEqual(overall['speedup_ci95'], [5 / 3, 5 / 3])
        self.assertEqual(overall['baseline_repeat_stable'], 2)
        self.assertEqual(summary['by_dataset']['a']['prompts'], 1)
        self.assertEqual(summary['by_dataset']['a']['raw_pairs'], 3)
        self.assertIsNone(eos_prompt_summary([])['overall']['speedup_ci95'])
        with self.assertRaisesRegex(AssertionError, 'duplicate repeat'):
            eos_prompt_summary(rows + [rows[0]])
        rows[1]['result']['tokens'] = [1, 8, 3, 4, 99]
        with self.assertRaisesRegex(AssertionError, 'non-deterministic result'):
            eos_prompt_summary(rows)


if __name__ == '__main__':
    unittest.main()
