"""The K2 counters must measure conditional prefix survival, not token accuracy."""
import unittest
import torch
from roadmap_r00_attribution import top
from roadmap_r02 import acceptance


class PrefixStatisticsTests(unittest.TestCase):
    def test_bf16_ties_use_argmax_not_topk_order(self):
        row=top(torch.tensor([0.,1.,1.,1.],dtype=torch.bfloat16))
        self.assertEqual(row['argmax'],1)
        self.assertEqual(row['margin'],0.)

    def test_mixed_branches(self):
        # Five rounds: reject at 1, reject at 2, accept both, accept both, reject at 1.
        r = acceptance([dict(result=dict(rounds=5, accepted=5, bonus=2, tail=1))])
        self.assertEqual(r['first_reject'], 2)
        self.assertEqual(r['second_reject'], 1)
        self.assertEqual(r['a1'], 3/5)
        self.assertEqual(r['conditional_a2'], 2/3)
        self.assertEqual(r['s2'], 2/5)
        self.assertEqual(r['mean_committed'], 1+r['a1']+r['s2'])

    def test_no_first_acceptance(self):
        r = acceptance([dict(result=dict(rounds=3, accepted=0, bonus=0, tail=2))])
        self.assertEqual(r['a1'], 0)
        self.assertIsNone(r['conditional_a2'])
        self.assertEqual(r['mean_committed'], 1)


if __name__=='__main__':unittest.main()
