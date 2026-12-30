import types
import unittest

import torch

from draft_head_probe import install_draft_head,linear_w8
from quant_draft import quantize


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class DraftHeadTest(unittest.TestCase):
    @torch.inference_mode()
    def test_quant_linear(self):
        torch.manual_seed(419)
        weight=torch.randn((1003,512),device='cuda',dtype=torch.bfloat16)
        x=torch.randn((1,1,512),device='cuda',dtype=torch.bfloat16)
        q,scales=quantize(weight,8)
        actual=linear_w8(x,q,scales)
        ref=torch.nn.functional.linear(x,weight)
        self.assertLess(float((actual.float()-ref.float()).norm()/ref.float().norm()),.015)
        self.assertEqual(actual.shape,ref.shape)
        self.assertEqual(actual.dtype,torch.bfloat16)

    @torch.inference_mode()
    def test_target_and_verify_bypass(self):
        head=torch.nn.Linear(512,1003,bias=False,device='cuda',dtype=torch.bfloat16)
        model=types.SimpleNamespace(lm_head=head)
        h=types.SimpleNamespace(model=model,action='full')
        weight_before=head.weight.clone()
        x=torch.randn((1,1,512),device='cuda',dtype=torch.bfloat16)
        target=head(x).clone()
        install_draft_head(h)
        self.assertTrue(torch.equal(head(x),target))
        h.action='base'
        self.assertTrue(torch.equal(head(x),linear_w8(x,*head.draft_head_quant)))
        q3=torch.randn((1,3,512),device='cuda',dtype=torch.bfloat16)
        self.assertTrue(torch.equal(head(q3),torch.nn.functional.linear(q3,head.weight)))
        self.assertTrue(torch.equal(weight_before,head.weight))

    @torch.inference_mode()
    def test_selective_actions(self):
        head=torch.nn.Linear(512,1003,bias=False,device='cuda',dtype=torch.bfloat16)
        h=types.SimpleNamespace(model=types.SimpleNamespace(lm_head=head),action='incumbent')
        x=torch.randn((1,1,512),device='cuda',dtype=torch.bfloat16)
        original=head(x).clone()
        install_draft_head(h,actions={'candidate_head8'})
        self.assertTrue(torch.equal(head(x),original))
        h.action='candidate_head8'
        self.assertTrue(torch.equal(head(x),linear_w8(x,*head.draft_head_quant)))
        h.action='full'
        self.assertTrue(torch.equal(head(x),original))


if __name__=='__main__':
    unittest.main()
