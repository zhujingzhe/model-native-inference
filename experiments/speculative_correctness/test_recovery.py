import unittest
from recovery_common import first_difference
from recovery_runtime import commit_until_eos
from analyze_cost import paired_speedup


class CommitTests(unittest.TestCase):
    def test_full_accept_bonus(self):
        self.assertEqual(commit_until_eos([1,2,3],[1,2,3,4],{99},9),([1,2,3,4],3,False))
    def test_reject_first(self):
        self.assertEqual(commit_until_eos([1,2,3],[8,2,3,4],{99},9),([8],0,False))
    def test_partial_reject(self):
        self.assertEqual(commit_until_eos([1,2,3],[1,8,3,4],{99},9),([1,8],1,False))
    def test_eos_in_accepted_prefix(self):
        self.assertEqual(commit_until_eos([1,99,3],[1,99,3,4],{99},9),([1,99],2,True))
    def test_eos_correction(self):
        self.assertEqual(commit_until_eos([1,2,3],[1,99,3,4],{99},9),([1,99],1,True))
    def test_eos_bonus(self):
        self.assertEqual(commit_until_eos([1,2,3],[1,2,3,99],{99},9),([1,2,3,99],3,True))
    def test_budget_clamp(self):
        self.assertEqual(commit_until_eos([1,2,3],[1,2,3,99],{99},2),([1,2],2,False))
    def test_first_difference(self):
        self.assertIsNone(first_difference([1,2],[1,2]));self.assertEqual(first_difference([1],[1,2]),1)
        self.assertEqual(first_difference([1,2],[1,3]),1)
    def test_paired_constant_ratio(self):
        result=paired_speedup([2,4,6,8],[1,2,3,4])
        self.assertEqual(result['speedup'],2.)
        self.assertEqual(result['ci95'],[2.,2.])
        self.assertEqual(result['latency_reduction'],.5)
    def test_paired_identity(self):
        result=paired_speedup([2,4,6,8],[2,4,6,8])
        self.assertEqual(result['speedup'],1.)
        self.assertEqual(result['ci95'],[1.,1.])


if __name__=='__main__':unittest.main()
