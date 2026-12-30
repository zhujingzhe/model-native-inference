import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from probe import dataset, observed_experts
from analyze import grouped_ci, spherical_kmeans, feature_fit, score_fit, module_channels, path_kernel
from intervene import channel_dict


class PilotTests(unittest.TestCase):
    def test_dataset_split_and_answers(self):
        rows=dataset()
        self.assertEqual(len(rows),640)
        self.assertEqual(len({r["id"] for r in rows}),640)
        fit=[r for r in rows if r["role"]=="fit"]
        test=[r for r in rows if r["role"]=="test"]
        self.assertEqual(len(fit),160); self.assertEqual(len(test),160)
        self.assertFalse({tuple(sorted(r["operands"])) for r in fit}&{tuple(sorted(r["operands"])) for r in test})
        self.assertFalse({r["variant"] for r in fit}&{r["variant"] for r in test})
        for row in rows:
            a,b=row["operands"]
            self.assertEqual(row["answer"],[(a+b)%10,(a*b)%10,max(a,b),min(a,b)][row["op"]])

    def test_wrapper_exact_and_only_selected_channels(self):
        torch.manual_seed(8)
        exp=SimpleNamespace(num_experts=4,gate_up_proj=torch.randn(4,24,5),
                            down_proj=torch.randn(4,5,12),act_fn=F.silu)
        x=torch.randn(1,5); ids=torch.tensor([[3,1]]); w=torch.tensor([[.3,.7]])
        obs=SimpleNamespace(enabled=True,intervention=None,acts={})
        expected=torch.zeros_like(x)
        for e,k in [(1,1),(3,0)]:
            g,u=F.linear(x,exp.gate_up_proj[e]).chunk(2,-1)
            out=F.linear(F.silu(g)*u,exp.down_proj[e])*w[0,k]
            expected.index_add_(0,torch.tensor([0]),out)
        result=observed_experts(exp,x,ids,w,observer=obs,li=31,native=None)
        self.assertTrue(torch.equal(result,expected))
        self.assertEqual(set(obs.acts[31]),{1,3})
        obs.intervention=dict(layer=31,channels={0:[0],1:[2,4]},gain=.5)
        altered=observed_experts(exp,x,ids,w,observer=obs,li=31,native=None)
        self.assertFalse(torch.equal(altered,expected))
        obs.intervention["gain"]=1.
        noop=observed_experts(exp,x,ids,w,observer=obs,li=31,native=None)
        self.assertTrue(torch.equal(noop,expected))

    def test_group_bootstrap_not_pseudoreplication(self):
        a=grouped_ci([0,0,1,1],[0,0,1,1])
        b=grouped_ci([0,1],[0,1])
        self.assertEqual(a["groups"],2)
        self.assertEqual(a["mean"],b["mean"])
        self.assertEqual(a["ci95"],b["ci95"])
        self.assertIsNone(grouped_ci([],[])["mean"])

    def test_clusters_deterministic_and_equal_budget(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(40,768)); y=np.tile(np.arange(4),10)
        clusters=spherical_kmeans(x.T)
        np.testing.assert_array_equal(clusters,spherical_kmeans(x.T))
        self.assertTrue(set(clusters).issubset(set(range(8))))
        selected=module_channels(x,y,clusters)
        for rec in selected.values():
            self.assertEqual(len(set(rec["channels"])),16)
        config=dict(experts={"3":dict(task=selected,magnitude=list(range(16)),
                     random={str(i):list(range(i,i+16)) for i in range(5)})})
        for op in range(4):
            for method in ["task","mismatch","magnitude"]+[f"random_{i}" for i in range(5)]:
                self.assertEqual(len(channel_dict(config,op,method)[3]),16)

    def test_simple_centroids(self):
        x=np.repeat(np.eye(4),10,axis=0); y=np.repeat(np.arange(4),10)
        pred=score_fit(feature_fit(x,y),x).argmax(1)
        np.testing.assert_array_equal(pred,y)

    def test_path_kernel(self):
        ids=np.zeros((3,48,8),dtype=np.int16)
        ids[2,:,0]=1
        k=path_kernel(ids)
        self.assertEqual(k[0,1],1.)
        self.assertEqual(k[0,2],0.)
        np.testing.assert_allclose(np.diag(k),1.)


if __name__=="__main__":
    unittest.main()
