import unittest

import torch

from neuron_calibrate import channel_observations, choose_channels, finalize_scores, objective


class CalibrationTests(unittest.TestCase):
    def test_sufficient_statistics(self):
        a = torch.tensor([[1., -2., 3.]])
        g = torch.tensor([[2., 4., -1.]])
        n = torch.tensor([[3., 2., 1.]])
        result = finalize_scores(channel_observations(a, g, n)*2, 2)
        self.assertTrue(torch.equal(result['activation'], a.abs()))
        self.assertTrue(torch.equal(result['weighted'], torch.tensor([[3., 4., 3.]])))
        self.assertTrue(torch.equal(result['rms_contribution'], torch.tensor([[3., 4., 3.]])))
        self.assertTrue(torch.equal(result['decision_gradient'], torch.tensor([[2., 8., 3.]])))

    def test_rms_across_positions_not_mean_absolute(self):
        n = torch.ones(1, 1)
        sums = channel_observations(torch.zeros(1, 1), n, n)
        sums += channel_observations(torch.tensor([[2.]]), n, n)
        result = finalize_scores(sums, 2)
        self.assertEqual(float(result['activation']), 1.)
        self.assertAlmostEqual(float(result['rms_contribution']), 2**.5, places=6)

    def test_channel_ids_not_blocks(self):
        scores = torch.arange(256.).reshape(1, -1)
        self.assertEqual(choose_channels(scores, [128]), [list(range(128, 256))])
        with self.assertRaises(AssertionError):
            choose_channels(scores, [129])

    def test_margin_uses_frozen_top_two(self):
        logits = torch.tensor([[[1., 3., 2.]]], requires_grad=True)
        margin, top = objective(logits)
        margin.backward()
        self.assertEqual(top.tolist(), [1, 2])
        self.assertEqual(logits.grad.tolist(), [[[0., 1., -1.]]])
        swapped = torch.tensor([[[9., 3., 2.]]])
        fixed, _ = objective(swapped, top)
        self.assertEqual(float(fixed), 1.)


if __name__ == '__main__':
    unittest.main()
