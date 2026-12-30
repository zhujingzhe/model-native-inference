import json
import unittest
import torch
from common import ROOT, CATEGORIES, norm
from build_masks import counts_for, layer_normalize, overlap
from experiment_runtime import trim_eos
from analyze_results import prefix
from grade_quality import number, word_f1, adapt_unique_entrypoint
from code_sandbox import extract_code
from prepare_code_interface import signature


class Checks(unittest.TestCase):
    def test_disjoint(self):
        dev=json.loads((ROOT/'data/development.json').read_text())
        test=json.loads((ROOT/'data/reserved_test.json').read_text())['test']
        groups=[dev['train'],dev['validation'],test]
        keys=[{(r['dataset'],r['source_id']) for r in group} for group in groups]
        texts=[{norm(r['prompt']) for r in group} for group in groups]
        for i in range(3):
            self.assertEqual(len(keys[i]),len(groups[i]))
            for j in range(i):
                self.assertFalse(keys[i]&keys[j]);self.assertFalse(texts[i]&texts[j])
        for group,n in zip(groups,(16,8,16)):
            for c in CATEGORIES:self.assertEqual(sum(r['category']==c for r in group),n)

    def test_widths(self):
        for w in (50,75,87.5):
            counts=counts_for(w)
            self.assertEqual(len(counts),36);self.assertEqual(counts[-6:],[12288]*6)
            self.assertTrue(all(v%128==0 for v in counts))

    def test_scale_and_overlap(self):
        x=torch.arange(1,25,dtype=torch.float32).reshape(2,12)
        self.assertTrue(torch.allclose(layer_normalize(x),layer_normalize(x*7)))
        self.assertEqual(overlap([torch.arange(8)]*36,[torch.arange(4,12)]*36),.5)

    def test_eos(self):
        self.assertEqual(trim_eos([1,2,3,4],{3}),([1,2,3],True))
        self.assertEqual(trim_eos([1,2],{3}),([1,2],False))

    def test_scoring(self):
        self.assertEqual(number('Thus $1,234.5$.'),1234.5)
        self.assertEqual(number(r'Answer: $\frac{3}{4}$'),.75)
        self.assertIsNone(number('unknown'))
        self.assertEqual(extract_code('Explanation\n```python\ndef f(): return 1\n```'),'def f(): return 1\n')
        self.assertEqual(prefix([1,2,3],[1,2,4]),2)
        self.assertEqual(word_f1('A B','b a'),1.)

    def test_entrypoint_alias_is_not_search(self):
        code='def actual(x): return x + 1'
        changed,alias=adapt_unique_entrypoint(code,['assert expected(1)==2'])
        self.assertEqual(alias,dict(expected='expected',actual='actual'))
        self.assertTrue(changed.startswith(code))
        self.assertIsNone(adapt_unique_entrypoint(code+'\ndef other(x): return x',['assert expected(1)==2'])[1])

    def test_signature_does_not_expose_solution(self):
        result=signature('def foo(x): return x + 987654',['assert foo(0)==987654'])
        self.assertEqual(result,'def foo(x):')
        self.assertNotIn('987654',result)


if __name__=='__main__':unittest.main()
