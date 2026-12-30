import unittest
from runtime_followup import accept_with_bonus
from runtime_analyze import paired_summary


class RuntimeTests(unittest.TestCase):
    def test_bonus(self):
        self.assertEqual(accept_with_bonus([1,2],[1,2,3]),([1,2,3],2))

    def test_first_rejection(self):
        self.assertEqual(accept_with_bonus([9,2],[1,8,3]),([1],0))

    def test_later_rejection(self):
        self.assertEqual(accept_with_bonus([1,9],[1,2,3]),([1,2],1))

    def test_cache_commit_length(self):
        prefix=17
        for draft,target in [([1,2],[1,2,3]),([9,2],[1,8,3]),([1,9],[1,2,3])]:
            new,accepted=accept_with_bonus(draft,target)
            # Target verification input cache contains old last token followed
            # by accepted drafts. The new correction/bonus is the next input.
            self.assertEqual(prefix+len(new),prefix+1+accepted)

    def test_paired_ratio_and_bootstrap(self):
        rows=[dict(baseline_ms=12.,spec_ms=8.,d_tokens=4,dataset=d,
                   equal=True,baseline_repeat_stable=True,spec_repeat_stable=True)
              for d in ('a','a','b','b')]
        result=paired_summary(rows)
        self.assertEqual(result['speedup'],1.5)
        self.assertEqual(result['speedup_ci95'],[1.5,1.5])
        self.assertEqual(result['baseline_ms_per_token'],3.)
        self.assertEqual(result['spec_ms_per_token'],2.)
        self.assertEqual(result['prompts'],4)
        self.assertEqual(paired_summary([]),dict(prompts=0))


if __name__=='__main__':
    unittest.main()
