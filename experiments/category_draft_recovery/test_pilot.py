import json
import unittest
import tempfile
from pathlib import Path
import torch
from pilot_common import ROOT,SOURCE,SEED,norm
from student import LoRALinear,kl_loss
from train import schedule
from recovery_runtime import commit_until_eos


class PilotTests(unittest.TestCase):
    def test_data(self):
        data=json.loads((ROOT/'data/dataset.json').read_text())
        ids=[];texts=[]
        for split,n in [('train',128),('validation',32)]:
            for c in ('math','code'):self.assertEqual(sum(r['category']==c for r in data[split]),n)
            ids.extend(r['id'] for r in data[split]);texts.extend(norm(r['prompt']) for r in data[split])
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(texts),len(set(texts)))

    def test_masks_same_width(self):
        plans=torch.load(SOURCE/'masks/plans.pt',map_location='cpu',weights_only=True)
        for key in ('75:global','75:category:math','75:category:code'):
            self.assertEqual(plans[key]['counts'],[9216]*30+[12288]*6)
            for n,ids in zip(plans[key]['counts'],plans[key]['channels']):self.assertEqual(ids.unique().numel(),n)

    def test_lora_initial_merge_gradient(self):
        m=LoRALinear(torch.randn(48,32));x=torch.randn(4,32)
        torch.testing.assert_close(m(x),torch.nn.functional.linear(x,m.merged()))
        m(x).square().mean().backward()
        self.assertIsNone(m.weight.grad);self.assertGreater(float(m.b.grad.norm()),0)
        with torch.no_grad():m.b.add_(.1*torch.randn_like(m.b))
        torch.testing.assert_close(m(x),torch.nn.functional.linear(x,m.merged()),rtol=1e-5,atol=1e-5)

    def test_kl_direction_and_mean(self):
        s=torch.randn(4,7,requires_grad=True);t=torch.randn(4,7)
        expected=(t.softmax(-1)*(t.log_softmax(-1)-s.log_softmax(-1))).sum(-1).mean()
        torch.testing.assert_close(kl_loss(s,t),expected)
        self.assertAlmostEqual(float(kl_loss(t,t)),0.,places=6)

    def test_same_schedule(self):
        rows=[dict(id=str(i),windows=8) for i in range(128)]
        a=schedule(rows,SEED);self.assertEqual(a,schedule(rows,SEED))
        self.assertEqual(len(a),1024)
        self.assertEqual({j['id'] for j in a[:128]},set(str(i) for i in range(128)))

    def test_eos_bonus_rejection(self):
        self.assertEqual(commit_until_eos([2,3],[2,3,9],{9},20),( [2,3,9],2,True))
        self.assertEqual(commit_until_eos([2,3],[2,9,4],{9},20),( [2,9],1,True))
        self.assertEqual(commit_until_eos([2,3],[9,4,5],{9},20),( [9],0,True))

    def test_prompt_median_bootstrap(self):
        from analyze_pilot import summarize
        costs={'ar':20.,'fullw8_k8':10.}
        for k in (4,8):
            costs.update({f'untrained_global_k{k}':14.,f'untrained_category_k{k}':12.,
                f'trained_global_k{k}':10.,f'trained_category_k{k}':8.})
        rows=[]
        for domain in ('math','code'):
            for i in range(2):
                for repeat,factor in enumerate((.9,1.,100.)):
                    rows.append(dict(id=domain+str(i),category=domain,repeat=repeat,
                        outputs={m:dict(tokens=[1,2],equal_ar=True,decode_ms=c*factor,
                            prefill_ms=2.,d_tokens=1,rounds=0) for m,c in costs.items()}))
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);(p/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            r=summarize(p)['summary']['equal_domain']['trained_category_k4']
        self.assertEqual(r['D'],8.)
        self.assertEqual(r['versus']['fullw8_k8']['D_speedup'],1.25)
        self.assertEqual(r['versus']['fullw8_k8']['ci95'],[1.25,1.25])


if __name__=='__main__':unittest.main()
