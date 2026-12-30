"""CPU interface/invariant checks; these are not H1 performance evidence."""

import unittest

import torch

from h1_execution import (
    FixedPastKV, block_cases, causal_mask, check_schedule_choice, choose_simple,
)


class ContractTests(unittest.TestCase):
    def test_frozen_case_dimensions_and_work(self):
        cases = block_cases()
        self.assertEqual(len(cases), 8)
        self.assertEqual(len({c['name'] for c in cases}), 8)
        for case in cases:
            self.assertEqual(len(case['depths']), 4)
            for start, depth in zip(case['starting_layers'], case['depths']):
                self.assertEqual(start+depth, 6)
            self.assertEqual(sum(case['depths']), 24 if 'depth_uniform' in case['name'] else 18)

    def test_invalid_case_dimensions(self):
        for query, layers in [([0], 6), ([16], 0), ([-1], 6)]:
            with self.assertRaises(ValueError):
                block_cases(query, layers)

    def test_round_robin_uses_chunk_identity_after_reordering(self):
        ready = [dict(id=i, remaining_layers=6, defer_age=0) for i in [3, 1, 0, 2]]
        selected, cursor = choose_simple('round_robin', ready, 3, 0, 4)
        self.assertEqual([ready[i]['id'] for i in selected], [0, 1, 2])
        self.assertEqual(cursor, 3)
        selected, _ = choose_simple('round_robin', ready, 3, cursor, 4)
        self.assertEqual([ready[i]['id'] for i in selected], [3, 0, 1])

    def test_progress_has_no_future_route_argument(self):
        ready = [dict(id=i, remaining_layers=d, defer_age=a)
                 for i, d, a in [(0, 6, 0), (1, 2, 0), (2, 4, 2), (3, 4, 0)]]
        selected, _ = choose_simple('progress', ready, 3, 0, 4)
        self.assertEqual([ready[i]['id'] for i in selected], [1, 2, 3])

    def test_small_ready_sets_keep_their_order(self):
        ready = [dict(id=i, remaining_layers=6-i, defer_age=0) for i in [2, 0, 1]]
        for method in ('round_robin', 'progress'):
            selected, _ = choose_simple(method, ready, 3, 0, 4)
            self.assertEqual(selected, [0, 1, 2])

    def test_replay_needs_legal_nonempty_minimum_set(self):
        check_schedule_choice([2, 0, 1, 3], [0, 1, 3], 3)
        for bad in ([], [0, 0, 1], [0, 1, 7], [0, 1]):
            with self.assertRaises(ValueError):
                check_schedule_choice([2, 0, 1, 3], bad, 3)

    def test_offset_causal_mask(self):
        actual = causal_mask(torch, 2, 3, 'cpu')
        expected = torch.tensor([[[[True, True, True, True, False],
                                   [True, True, True, True, True]]]])
        self.assertTrue(torch.equal(actual, expected))

    def test_cache_overwrites_only_current_chunk(self):
        keys = torch.zeros((1, 1, 5, 2)); values = keys.clone()
        keys[:, :, :3] = 7; values[:, :, :3] = 9
        cache = FixedPastKV(keys, values, 3)
        cache.update(torch.ones((1, 1, 2, 2)), torch.full((1, 1, 2, 2), 2.), 30)
        cache.update(torch.full((1, 1, 2, 2), 4.), torch.full((1, 1, 2, 2), 5.), 30)
        self.assertTrue(torch.equal(keys[:, :, :3], torch.full((1, 1, 3, 2), 7.)))
        self.assertTrue(torch.equal(values[:, :, :3], torch.full((1, 1, 3, 2), 9.)))
        self.assertTrue(torch.equal(keys[:, :, 3:], torch.full((1, 1, 2, 2), 4.)))
        with self.assertRaises(ValueError):
            cache.update(torch.zeros((1, 1, 1, 2)), torch.zeros((1, 1, 1, 2)), 30)

    def test_official_attention_current_chunk_is_causal(self):
        from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeAttention, Qwen3MoeRotaryEmbedding
        torch.manual_seed(17)
        config = Qwen3MoeConfig(hidden_size=16, num_attention_heads=2, num_key_value_heads=1,
                               head_dim=8, num_hidden_layers=1, intermediate_size=32,
                               moe_intermediate_size=8, num_experts=4, num_experts_per_tok=2)
        config._attn_implementation = 'sdpa'
        attention = Qwen3MoeAttention(config, 0).eval()
        rope = Qwen3MoeRotaryEmbedding(config)
        original = torch.randn((1, 2, 16))
        changed = original.clone(); changed[:, 1] = 10
        past_keys = torch.randn((1, 1, 5, 8)); past_values = torch.randn_like(past_keys)
        def run(hidden):
            cache = FixedPastKV(past_keys.clone(), past_values.clone(), 3)
            return attention(hidden, rope(hidden, torch.tensor([[3, 4]])),
                             causal_mask(torch, 2, 3, 'cpu'), cache)[0]
        with torch.inference_mode():
            first, second = run(original), run(changed)
        torch.testing.assert_close(first[:, 0], second[:, 0], rtol=0, atol=0)
        self.assertFalse(torch.equal(first[:, 1], second[:, 1]))


if __name__ == '__main__':
    unittest.main()
