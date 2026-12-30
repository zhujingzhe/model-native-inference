from collections import Counter
import re
import unittest

import numpy as np

from tasks import dataset, skeletons, canonical
from analyze_control import clustered, centroid_scores, route_models


class ControlTests(unittest.TestCase):
    def test_structure_disjointness_and_counts(self):
        self.assertEqual(len(skeletons()),35)
        rows=dataset();self.assertEqual(len(rows),320)
        self.assertEqual(len({r["id"] for r in rows}),320)
        fit=[r for r in rows if r["role"]=="fit"];test=[r for r in rows if r["role"]=="test"]
        self.assertEqual(len(fit),80);self.assertEqual(len(test),80)
        self.assertFalse({canonical(r["skeleton"]) for r in fit}&{canonical(r["skeleton"]) for r in test})
        self.assertEqual(len({r["skeleton"] for r in fit}),10)
        self.assertEqual(len({r["skeleton"] for r in test}),10)

    def test_independent_text_interpreter(self):
        for row in dataset():
            state=dict(zip(row["names"],row["initial"]))
            for statement in row["code"].splitlines():
                match=re.fullmatch(r"([abxy]) = \(([abxy]) ([+*]) ([0-9])\) % 10;",statement)
                self.assertIsNotNone(match)
                dst,src,operator,n=match.groups();n=int(n)
                state[dst]=(state[src]+n if operator=="+" else state[src]*n)%10
            self.assertEqual(state[row["names"][row["query"]]],row["answer"])

    def test_bags_xor_and_answer_balance(self):
        rows=dataset()
        lookup={(r["group"],r["case"],r["order"],r["query"],r["variant"]):r for r in rows}
        for r in rows:
            self.assertEqual(r["label"],r["order"]^r["query"])
            p=lookup[r["group"],r["case"],1-r["order"],r["query"],r["variant"]]
            self.assertEqual(Counter(r["prompt"]),Counter(p["prompt"]))
            self.assertNotEqual(r["answer"],p["answer"])
            self.assertEqual(len(r["instructions"]),8)
        for split in ("fit","test"):
            hist=[Counter(r["answer"] for r in rows if r["role"]==split and r["label"]==c) for c in range(2)]
            self.assertEqual(hist[0],hist[1]);self.assertEqual(set(hist[0].values()),{4})

    def test_binary_models_on_known_separable_data(self):
        rng=np.random.default_rng(5)
        labels=np.tile([0,1],20)
        x=np.eye(2)[labels]+rng.normal(0,.01,(40,2))
        train=np.arange(40)<20
        scores=centroid_scores(x[train],labels[train],x)
        np.testing.assert_array_equal(scores.argmax(1),labels)
        models,bandwidth=route_models(x,train,labels)
        self.assertGreater(bandwidth,0)
        for score in models.values():
            np.testing.assert_array_equal(score.argmax(1),labels)

    def test_duplicate_views_not_independent(self):
        a=clustered([1,1,0,0],[0,0,1,1],True)
        b=clustered([1,0],[0,1],True)
        self.assertEqual(a["groups"],2);self.assertEqual(a["ci95"],b["ci95"])
        self.assertEqual(a["group_swap_one_sided_p"],b["group_swap_one_sided_p"])


if __name__=="__main__":
    unittest.main()
