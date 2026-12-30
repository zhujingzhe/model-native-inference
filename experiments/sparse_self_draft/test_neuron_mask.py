"""Selection semantics: arbitrary static neuron IDs can be densely packed."""
import unittest

import torch

from neuron_mask_explore import rank_channels, matched_controls, same_channels


class NeuronMaskTests(unittest.TestCase):
    def test_channels_preserve_scattered_outliers(self):
        scores=torch.zeros(36,12288)
        scores[:,::96]=100
        result=rank_channels(scores,[128]*36)
        self.assertTrue(torch.equal(result[0],torch.arange(0,12288,96)))

    def test_full_width_and_deterministic_block_mask(self):
        scores=torch.arange(12288).float().expand(36,-1)
        full=rank_channels(scores,[12288]*36)
        self.assertTrue(torch.equal(full[0],torch.arange(12288)))
        blocks=rank_channels(scores,[256]*36,block=True)
        self.assertTrue(torch.equal(blocks[0],torch.arange(12032,12288)))

    def test_quantizer_alignment_is_on_packed_width_not_original_ids(self):
        scores=torch.rand(36,12288,generator=torch.Generator().manual_seed(4))
        result=rank_channels(scores,[128]*36)
        self.assertEqual(len(result[0]),128)
        self.assertEqual(len(result[0].unique()),128)
        self.assertGreater(int((result[0].diff()!=1).sum()),0)
        with self.assertRaises(AssertionError):rank_channels(scores,[129]*36)

    def test_matched_controls_keep_exact_width_and_alias_only_equal_masks(self):
        scores=torch.arange(12288).float().expand(36,-1)
        controls=matched_controls({'activation':scores,'weighted':-scores},{'counts':[256]*36})
        self.assertTrue(same_channels(controls[0],controls[1]))
        self.assertFalse(same_channels(controls[1],controls[2]))
        self.assertTrue(all(len(ids)==256 for control in controls for ids in control['channels']))

    def test_arbitrary_channel_packing_equals_masked_ffn(self):
        torch.manual_seed(912)
        gate=torch.randn(256,16)*.1;up=torch.randn(256,16)*.1;down=torch.randn(16,256)*.1
        x=torch.randn(3,16)
        ids=torch.randperm(256)[:128].sort().values
        activation=torch.nn.functional.silu(x@gate.T)*(x@up.T)
        mask=torch.zeros(256);mask[ids]=1
        expected=(activation*mask)@down.T
        packed=(torch.nn.functional.silu(x@gate[ids].T)*(x@up[ids].T))@down[:,ids].T
        torch.testing.assert_close(packed,expected,rtol=1e-5,atol=1e-6)


if __name__=='__main__':unittest.main()
