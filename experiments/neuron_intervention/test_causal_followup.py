import json
import unittest
import numpy as np
import torch
from causal_followup import make_chain_data, top_per_expert, candidates_from_discovery


class CausalTests(unittest.TestCase):
    def test_holm(self):
        from analyze_causal import holm
        self.assertEqual(holm(dict(a=.01,b=.02,c=.2,d=.8)),dict(a=.04,b=.06,c=.4,d=.8))

    def test_dependency_and_truth(self):
        counts = dict(discovery=32,calibration=32,validation=32,test_a=64,test_b=64)
        data = make_chain_data(counts)
        self.assertEqual(data, make_chain_data(counts))
        seen = set()
        for rows in data.values():
            for r in rows:
                sig = r['program_signature']
                self.assertNotIn(sig, seen); seen.add(sig)
                task, initial, ops, *tail = json.loads(sig)
                if task == 0:
                    state = dict(zip('abc',initial))
                    prev = None
                    for _, dst, src, mul, bias in ops:
                        if prev is not None:
                            self.assertEqual(src,prev)
                        state[dst] = (mul*state[src]+bias)%10
                        prev = dst
                    self.assertEqual(tail[0],prev)
                    self.assertEqual(state[prev],r['answer'])
                else:
                    value = initial
                    for op, v in ops:
                        if op=='*': self.assertIn(v,[3,7,9])
                        value = value+v if op=='+' else value-v if op=='-' else value*v
                    self.assertEqual(value%10,r['answer'])

    def test_exclusion(self):
        a = make_chain_data(dict(discovery=16))
        excluded = {r['program_signature'] for r in a['discovery']}
        b = make_chain_data(dict(discovery=16),excluded=excluded)
        self.assertFalse(excluded & {r['program_signature'] for r in b['discovery']})

    def test_ranks_budgets_and_candidate_parity(self):
        rng = np.random.default_rng(1)
        scores = rng.normal(size=(8,128*32))
        c,a = candidates_from_discovery(scores,np.ones((8,128)),abs(scores),128,32)
        for family in ['causal','random','magnitude']:
            group = [p for p in c if p['family']==family]
            self.assertEqual(len(group),8)
            for p in group:
                if p['channels'] is not None:
                    self.assertEqual(len(p['channels']),128)
                    self.assertTrue(all(len(set(row))==16 for row in p['channels']))
        top=top_per_expert(np.arange(16).reshape(2,8),2)
        nxt=top_per_expert(np.arange(16).reshape(2,8),2,2)
        self.assertEqual(top,[[6,7],[6,7]])
        self.assertEqual(nxt,[[4,5],[4,5]])

    def test_gain_gradient_formula(self):
        torch.manual_seed(1)
        a=torch.randn(12,dtype=torch.float64)
        w=torch.randn(5,12,dtype=torch.float64)
        gain=torch.ones(12,dtype=torch.float64,requires_grad=True)
        logits=w@(a*gain)
        y=logits.log_softmax(0)[2]
        direct,=torch.autograd.grad(y,gain)
        g=torch.nn.functional.one_hot(torch.tensor(2),5)-logits.detach().softmax(0)
        torch.testing.assert_close(direct,a*(w.T@g))


if __name__=='__main__':
    unittest.main()
