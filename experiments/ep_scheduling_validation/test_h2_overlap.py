"""CPU checks for the H2 planner, cache invariant, and replay metric contracts."""
import unittest

from h2_overlap import (PeerCopy, ReplayCache, Shape, choose_counts, output_diagnostics,
                        paper_budget, parse_shape, select_prefix)


class H2PlanningTests(unittest.TestCase):
    def test_peer_copy_uses_exact_prefix_byte_count(self):
        from types import SimpleNamespace
        calls = []
        class Tensor:
            def __init__(self, pointer):
                self.pointer = pointer
            def __getitem__(self, item):
                return SimpleNamespace(numel=lambda: 2048 * 768)
            def element_size(self):
                return 2
            def data_ptr(self):
                return self.pointer
        peer = PeerCopy.__new__(PeerCopy)
        peer.runtime = SimpleNamespace(cudaMemcpyAsync=lambda *args: calls.append(args) or 0)
        peer.copy(Tensor(100), Tensor(200), 2, 0, SimpleNamespace(cuda_stream=123))
        self.assertEqual(calls, [(100, 200, 2 * 2048 * 768 * 2, 3, 123)])
        peer.copy(Tensor(100), Tensor(200), 0, 0, SimpleNamespace(cuda_stream=123))
        self.assertEqual(len(calls), 1)

    def test_parse_shapes(self):
        self.assertEqual(parse_shape("4:1:8192"), Shape(4, 1, 8192))
        self.assertEqual(parse_shape("1:128:0").name, "b1_q128_kv0")
        for invalid in ["0:1:128", "1:0:0", "1:1:-1"]:
            with self.assertRaises(ValueError):
                parse_shape(invalid)

    def test_paper_budget_has_margin(self):
        self.assertAlmostEqual(paper_budget(.3, .04), .26)
        self.assertEqual(paper_budget(.02, .04), 0)

    def test_fixed_swap_order_stops_at_first_budget_violation(self):
        self.assertEqual(select_prefix([0, .1, .2, .3], .21), 2)
        self.assertEqual(select_prefix([0, .3, .1], .2), 0)

    def test_cross_shape_profile_is_not_claimed_as_paper(self):
        counts = choose_counts([0, .1, .2, .3], .16, .5, .02)
        self.assertEqual(counts["paper_same_shape_guard"], 1)
        self.assertEqual(counts["frozen_reference_guard"], 3)
        self.assertEqual(counts["no_migration"], 0)
        self.assertEqual(counts["serial_all"], 3)

    def test_same_shape_and_reference_equal_when_profiles_equal(self):
        counts = choose_counts([0, .1, .2, .3], .3, .3, .02)
        self.assertEqual(counts["paper_same_shape_guard"], counts["frozen_reference_guard"])


class H2TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def test_cache_overwrites_query_only_and_does_not_grow(self):
        torch = self.torch
        keys, values = torch.ones(1, 2, 5, 4), torch.full((1, 2, 5, 4), 2.)
        cache = ReplayCache(keys, values, prefix=3)
        for value in [4., 6.]:
            current = torch.full((1, 2, 2, 4), value)
            got_k, got_v = cache.update(current, current + 1, 0)
            self.assertEqual(tuple(got_k.shape), (1, 2, 5, 4))
            self.assertTrue(torch.equal(got_k[:, :, :3], torch.ones(1, 2, 3, 4)))
            self.assertTrue(torch.equal(got_v[:, :, :3], torch.full((1, 2, 3, 4), 2.)))
            self.assertTrue(torch.equal(got_k[:, :, 3:], current))

    def test_bitwise_and_tolerance_are_separate(self):
        torch = self.torch
        expected = torch.tensor([1., 2.])
        result = output_diagnostics(torch, expected + .001, expected)
        self.assertFalse(result["bitwise_equal"])
        self.assertTrue(result["allclose_rtol_0.04_atol_0.01"])
        self.assertTrue(result["finite"])


if __name__ == "__main__":
    unittest.main()
