import unittest
import numpy as np

from roadmap_long_common import ngram_candidates
from roadmap_long_mixed_analysis import roc_auc_score,logistic_fit
from roadmap_long_quality import answer,wilson


class NgramTests(unittest.TestCase):
    def test_requires_observed_full_continuation(self):
        self.assertIsNone(ngram_candidates([1,2,3,1,2],4))
        self.assertEqual(ngram_candidates([1,2,3,1,2],2),[3,1])

    def test_prefers_longest_then_most_recent_match(self):
        self.assertEqual(ngram_candidates([1,2,3,4,5,8,1,2,3,6,7,9,1,2,3],2),[6,7])

    def test_no_unobserved_suffix_is_proposed(self):
        self.assertIsNone(ngram_candidates([8,7,6,5],2))


class DiagnosticStatisticsTests(unittest.TestCase):
    def test_auc_ties_and_known_rankings(self):
        labels=np.array([0,1,0,1])
        self.assertEqual(roc_auc_score(labels,np.zeros(4)),.5)
        self.assertEqual(roc_auc_score(labels,np.array([0.,2.,1.,3.])),1.)
        self.assertEqual(roc_auc_score(labels,np.array([3.,1.,2.,0.])),0.)

    def test_regularized_probe_handles_constant_features(self):
        x=np.c_[np.arange(-10,10),np.ones(20)];labels=(x[:,0]>=0).astype(int)
        p,model=logistic_fit(x,labels,np.array([[-5.,1.],[5.,1.]]))
        self.assertTrue(np.isfinite(p).all())
        self.assertLess(p[0],.5);self.assertGreater(p[1],.5)
        self.assertEqual(model['scale'][1],1.)
        self.assertEqual(model['coef'][1],0.)

    def test_zero_observed_quality_errors_is_not_zero_uncertainty(self):
        self.assertGreater(wilson(0,112)[1],.02)
        self.assertLess(wilson(0,256)[1],.02)

    def test_answer_extraction_contract(self):
        self.assertEqual(answer('Earlier 20; final answer: $1,250.50.','number'),1250.5)
        self.assertEqual(answer('The answer is \\frac{1}{2}.','number'),.5)
        self.assertIsNone(answer('I cannot determine the answer.','number'))
        self.assertEqual(answer(' `amber-482` ','string'),'`amber-482`')


if __name__=='__main__':unittest.main()
