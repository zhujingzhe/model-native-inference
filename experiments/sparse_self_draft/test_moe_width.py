import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from moe_width_explore import narrow_weights, _draft_or_full


class MoEWidthTests(unittest.TestCase):
    def test_width_alignment_and_exact_gather(self):
        torch.manual_seed(90)
        gu=torch.randn(2,512,16)
        down=torch.randn(2,16,256)
        original_gu,original_down=gu.clone(),down.clone()
        ng,nd,ids=narrow_weights(gu,down,128)
        self.assertEqual(ng.shape,(2,256,16))
        self.assertEqual(nd.shape,(2,16,128))
        for e in range(2):
            self.assertTrue(torch.equal(ng[e,:128],gu[e,ids[e]]))
            self.assertTrue(torch.equal(ng[e,128:],gu[e,256+ids[e]]))
            self.assertTrue(torch.equal(nd[e],down[e,:,ids[e]]))
            score=gu[e,:256].square().mean(-1)*gu[e,256:].square().mean(-1)*down[e].square().mean(-2)
            self.assertEqual(set(ids[e].tolist()),set(score.topk(128).indices.tolist()))
        self.assertTrue(torch.equal(gu,original_gu) and torch.equal(down,original_down))
        with self.assertRaises(AssertionError):
            narrow_weights(gu,down,127)

    def test_target_and_rescue_bypass_narrow(self):
        h=SimpleNamespace(action='full',n=48)
        x=torch.randn(1,3,16)
        sentinel=torch.randn_like(x)
        original=lambda value: sentinel
        with patch('moe_width_explore.execute_experts') as expert:
            self.assertIs(_draft_or_full(h,None,x,24,original,{},8),sentinel)
            h.action=3
            self.assertIs(_draft_or_full(h,None,x,24,original,{},8),sentinel)
            expert.assert_not_called()
            h.action='base'
            with self.assertRaises(AssertionError):
                _draft_or_full(h,None,x,24,original,{},8)


if __name__=='__main__':
    unittest.main()
