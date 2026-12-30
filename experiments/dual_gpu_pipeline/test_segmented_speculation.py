"""Two-GPU regression checks using a tiny random CleanQwen3 (no model download).

CUDA_VISIBLE_DEVICES=0,1 python -m unittest -v test_segmented_speculation.py
Forced predictions test control flow only, not achievable inference speedup.
"""

import copy
import unittest

import torch

from clean_model import CleanQwen3ForCausalLM
from cuda_graph_inference import EagerGreedyInference
from dual_gpu_graph_inference import DualGPUGraphInference
from dual_gpu_inference import sync_devices
from early_predictor import LowRankPredictor


class CountReplay:
    def __init__(self, graph):
        self.graph = graph
        self.count = 0

    def replay(self):
        self.count += 1
        self.graph.replay()


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two idle GPUs")
class SegmentedSpeculationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(20260923)
        torch.set_num_threads(4)
        config = dict(vocab_size=97, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=6, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16,
                      rms_norm_eps=1e-6, rope_theta=1000000)
        cls.model = CleanQwen3ForCausalLM(config).to(device="cuda:0", dtype=torch.bfloat16).eval()
        cls.reference = EagerGreedyInference(cls.model, "cuda:0", 64, 8)
        cls.dual = DualGPUGraphInference(copy.deepcopy(cls.model), None, 4, 0.5,
                                        "cuda:0", "cuda:1", 64, "prob")
        cls.dual.auto_disable = False
        cls.dual.predict_interval = 1
        cls.dual.miss_cooldown = cls.dual.low_margin_cooldown = 0
        cls.forced_bias = torch.zeros(97, dtype=torch.bfloat16, device="cuda:1")
        for checkpoint in (1, 2, 3):
            cls.dual.prepare_speculation_checkpoint(checkpoint)
            prefix, p_result, suffix, s_result = cls.dual._speculation_graphs[checkpoint]
            cls.dual._speculation_graphs[checkpoint] = (
                CountReplay(prefix), p_result, CountReplay(suffix), s_result,
            )
            # Test-only captured bias lets us force hit/miss patterns *before*
            # the fused graph embeds its predicted token. Production capture
            # has no hook or forced prediction path.
            hook = cls.dual.draft_lm_head.register_forward_hook(
                lambda module, inputs, output: output + cls.forced_bias,
            )
            try:
                cls.dual.prepare_fused_checkpoint(checkpoint)
            finally:
                hook.remove()
            prefix, p_result, suffix, s_result = cls.dual._fused_speculation_graphs[checkpoint]
            cls.dual._fused_speculation_graphs[checkpoint] = (
                CountReplay(prefix), p_result, CountReplay(suffix), s_result,
            )

    def run_case(self, checkpoint, pattern, prompt_length, tokens, mode="prob", profile=False):
        prompt = (torch.arange(prompt_length, device="cuda:0") % 97).view(1, -1)
        expected = self.reference.generate_ids(prompt, tokens).clone()
        expected_cpu = expected.cpu()
        dual = self.dual
        dual.speculation_checkpoint = checkpoint
        dual.probe_mode = "off" if pattern == "off" else mode
        dual.profile_speculation = profile
        dual.speculation_profile = []
        original_probe = dual._probe
        original_fused = dual._probe_and_start_speculation
        proposed = 0
        expected_hits = 0

        def next_forced_token():
            nonlocal proposed, expected_hits
            correct = pattern == "hit" or (pattern == "mixed" and proposed % 2 == 0)
            token = int(expected_cpu[proposed + 1])
            expected_hits += int(correct)
            proposed += 1
            return token if correct else (token + 1) % 97

        def forced_probe(hidden):
            original_probe(hidden)
            token = torch.tensor([next_forced_token()], device="cuda:1")
            if mode == "argmax":
                dual._probe_ready.record(torch.cuda.current_stream("cuda:1"))
                return token, None
            return token, torch.ones(1, device="cuda:1")

        def forced_fused(hidden, positions):
            self.forced_bias.zero_()
            self.forced_bias[next_forced_token()].fill_(1024)
            return original_fused(hidden, positions)

        if checkpoint:
            graphs = dual._fused_speculation_graphs if mode == "fused" else dual._speculation_graphs
            prefix, _, suffix, _ = graphs[checkpoint]
            prefix.count = suffix.count = 0
        dual._probe = forced_probe
        dual._probe_and_start_speculation = forced_fused
        try:
            actual, stats = dual.generate_ids(prompt.to("cuda:1"), tokens)
            sync_devices("cuda:0", "cuda:1")
        finally:
            dual._probe = original_probe
            dual._probe_and_start_speculation = original_fused
            dual.profile_speculation = False
        self.assertTrue(torch.equal(expected_cpu, actual.cpu()))
        attempts = max(0, tokens - 2) if pattern != "off" else 0
        misses = attempts - expected_hits
        self.assertEqual(stats["attempts"], attempts)
        self.assertEqual(stats["hits"], expected_hits)
        self.assertEqual(stats["misses"], misses)
        self.assertEqual(stats["front_reused"], expected_hits)
        self.assertEqual(stats["early_stops"], misses if checkpoint else 0)
        self.assertEqual(stats["draft_layers_skipped"], misses * (4 - checkpoint) if checkpoint else 0)
        self.assertEqual(stats["draft_layers_executed"], expected_hits * 4 + misses * (checkpoint or 4))
        if checkpoint:
            # Observe real graph submissions, not just self-reported counters.
            self.assertEqual(prefix.count, attempts)
            self.assertEqual(suffix.count, expected_hits)
        if profile:
            self.assertEqual(len(dual.speculation_profile), attempts)
            self.assertEqual(sum(s["hit"] for s in dual.speculation_profile), expected_hits)
            for row in dual.speculation_profile:
                self.assertGreaterEqual(row["prefix_gpu_ms"], 0)
                self.assertGreaterEqual(row["decision_host_ms"], 0)
        # Every accepted/consumed token's KV must match, including after misses,
        # partial writes, and reuse across prompts with different lengths.
        valid = prompt_length + tokens - 1
        for attr in ("k_cache", "v_cache"):
            ref = getattr(self.reference.cache, attr)[:, :, :, :valid].cpu()
            front = getattr(dual.front_cache, attr)[:4, :, :, :valid].cpu()
            back = getattr(dual.back_cache, attr)[4:, :, :, :valid].cpu()
            self.assertTrue(torch.equal(ref[:4], front), attr + " front")
            self.assertTrue(torch.equal(ref[4:], back), attr + " back")

    def test_hit_miss_mixed_and_disabled(self):
        for checkpoint in (0, 1, 2, 3):
            for pattern in ("miss", "hit", "mixed", "off"):
                for length in (1, 12, 3):
                    with self.subTest(checkpoint=checkpoint, pattern=pattern, length=length):
                        self.run_case(checkpoint, pattern, length, 8)

    def test_short_output_and_cache_boundary(self):
        for checkpoint in (0, 1, 2, 3):
            for tokens, length in ((1, 3), (2, 3), (8, 56)):
                with self.subTest(checkpoint=checkpoint, tokens=tokens, length=length):
                    self.run_case(checkpoint, "mixed", length, tokens)

    def test_invalid_checkpoint(self):
        for checkpoint in (-1, 0, 4):
            with self.assertRaises(ValueError):
                self.dual.prepare_speculation_checkpoint(checkpoint)
            with self.assertRaises(ValueError):
                self.dual.prepare_fused_checkpoint(checkpoint)

    def test_argmax_and_fused_paths(self):
        for mode in ("argmax", "fused"):
            for checkpoint in (1, 2, 3):
                for pattern in ("miss", "hit", "mixed", "off"):
                    for length in (1, 12, 3):
                        with self.subTest(mode=mode, checkpoint=checkpoint, pattern=pattern, length=length):
                            self.run_case(checkpoint, pattern, length, 8, mode)
                for tokens, length in ((1, 3), (2, 3), (8, 56)):
                    with self.subTest(mode=mode, checkpoint=checkpoint, tokens=tokens, length=length):
                        self.run_case(checkpoint, "mixed", length, tokens, mode)

    def test_profile_is_separate_and_exact(self):
        for mode in ("prob", "argmax", "fused"):
            with self.subTest(mode=mode):
                self.run_case(2, "mixed", 3, 8, mode, profile=True)

    def test_fused_does_not_call_host_probe(self):
        dual = self.dual
        dual.probe_mode = "fused"
        dual.speculation_checkpoint = 2
        self.forced_bias.zero_()
        original_probe = dual._probe

        def forbidden_probe(hidden):
            raise AssertionError("fused generation must not call the standalone probe")

        dual._probe = forbidden_probe
        try:
            prompt = torch.tensor([[1, 2, 3]], device="cuda:0")
            expected = self.reference.generate_ids(prompt, 8).cpu()
            actual, stats = dual.generate_ids(prompt.to("cuda:1"), 8)
            self.assertTrue(torch.equal(expected, actual.cpu()))
            self.assertEqual(stats["attempts"], 6)
        finally:
            dual._probe = original_probe

    def test_trained_adapter_is_proposal_only(self):
        adapter = LowRankPredictor(64, 8).to(device="cuda:1", dtype=torch.bfloat16)
        with torch.no_grad():
            adapter.up.weight.normal_(0, 0.2)
            adapter.up.bias.normal_(0, 0.2)
        dual = DualGPUGraphInference(copy.deepcopy(self.model), None, 4, 0.0,
                                    "cuda:0", "cuda:1", 64, "argmax", draft_adapter=adapter)
        dual.prepare_speculation_checkpoint(2)
        dual.prepare_fused_checkpoint(2)
        dual.speculation_checkpoint = 2
        self.assertFalse(any(p.requires_grad for p in dual.draft_adapter.parameters()))
        with torch.inference_mode():
            hidden = torch.randn(1, 1, 64, device="cuda:1", dtype=torch.bfloat16)
            unchanged = hidden.clone()
            expected = dual.draft_lm_head(dual.draft_norm(adapter(hidden))).argmax(-1).view(-1)
            actual, _ = dual._probe(hidden)
            self.assertTrue(torch.equal(expected, actual))
            actual, _ = dual._probe_and_start_speculation(
                hidden, torch.zeros(1, 1, device="cuda:1", dtype=torch.long))
            sync_devices("cuda:0", "cuda:1")
            self.assertTrue(torch.equal(expected, actual))
            self.assertTrue(torch.equal(hidden, unchanged))
        for mode in ("off", "prob", "argmax", "fused"):
            dual.probe_mode = mode
            for length in (1, 7, 56):
                prompt = (torch.arange(length, device="cuda:0") % 97).view(1, -1)
                expected = self.reference.generate_ids(prompt, 8).cpu()
                actual, _ = dual.generate_ids(prompt.to("cuda:1"), 8)
                self.assertTrue(torch.equal(expected, actual.cpu()))
                valid = length + 7
                for attr in ("k_cache", "v_cache"):
                    ref = getattr(self.reference.cache, attr)[:, :, :, :valid].cpu()
                    front = getattr(dual.front_cache, attr)[:4, :, :, :valid].cpu()
                    back = getattr(dual.back_cache, attr)[4:, :, :, :valid].cpu()
                    self.assertTrue(torch.equal(ref[:4], front))
                    self.assertTrue(torch.equal(ref[4:], back))
        for before, after in zip(self.model.parameters(), dual.model.parameters()):
            self.assertTrue(torch.equal(before.cpu(), after.cpu()))


if __name__ == "__main__":
    unittest.main()
