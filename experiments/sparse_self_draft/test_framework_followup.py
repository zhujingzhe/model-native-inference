import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from framework_followup_attention import install_attention_w8
from framework_followup_analyze import metrics
from quant_draft import dequantize


class FollowupTests(unittest.TestCase):
    def test_draft_quantization_keeps_full_and_multi_token_paths(self):
        torch.manual_seed(20260930)
        modules={k:torch.nn.Linear(128,128,bias=False,dtype=torch.bfloat16)
                 for k in ('q_proj','k_proj','v_proj','o_proj')}
        h=SimpleNamespace(action='full',body=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(**modules))]))
        x=torch.randn(1,1,128,dtype=torch.bfloat16);many=x.repeat(1,3,1)
        weights={k:m.weight.detach().clone() for k,m in modules.items()}
        refs={k:m(x).detach() for k,m in modules.items()}
        size=install_attention_w8(h)
        self.assertEqual(size,4*(128*128+128*2))
        for k,m in modules.items():
            self.assertTrue(torch.equal(m.weight,weights[k]))
            self.assertTrue(torch.equal(m(x),refs[k]))
        h.action='w100'
        with patch('framework_followup_attention.linear_w8',side_effect=lambda x,w,s:torch.nn.functional.linear(x,dequantize(w,s,8))) as f:
            for k,m in modules.items():
                self.assertEqual(m(x).shape,x.shape)
                self.assertTrue(torch.equal(m(many),torch.nn.functional.linear(many,weights[k])))
            self.assertEqual(f.call_count,4)
        h.action='full'
        for k,m in modules.items():self.assertTrue(torch.equal(m(x),refs[k]))

    def test_streaming_gap_not_average_tpot(self):
        row=dict(id='a',tokens=[1,2,3,4],total_ms=40.,decode_ms=30.,prefill_ms=10.,
                 d_tokens=3,arrival_seconds=[.010,.040,.040,.040])
        got=metrics([row])
        self.assertEqual(got['d_ms_per_token'],10.)
        self.assertEqual(got['positive_chunk_gap_p95_ms'],30.)
        self.assertEqual(got['repeat_stable'],1)

    def test_prompt_median_aggregation(self):
        rows=[dict(id='a',tokens=[1,2],total_ms=t,decode_ms=t-1,prefill_ms=1.,
              d_tokens=1,arrival_seconds=[.001,t/1000]) for t in (10.,11.,100.)]
        self.assertEqual(metrics(rows)['total_ms'],11.)


if __name__=='__main__':unittest.main()
