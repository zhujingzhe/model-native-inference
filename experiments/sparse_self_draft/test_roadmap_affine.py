import unittest
from types import SimpleNamespace

import torch

from expert_kernels import execute_experts
from quant_draft import pack
from roadmap_affine import ScheduledRunner,execute_affine
from roadmap_r03_r07 import acceptance


class CounterTests(unittest.TestCase):
    def test_k1_is_not_interpreted_as_two_draft_positions(self):
        result=acceptance([dict(rounds=5,accepted=3,bonus=3,tail=0)],1)
        self.assertEqual(result['a1'],.6)
        self.assertIsNone(result['conditional_a2'])
        self.assertEqual(result['attempted'],5)
        self.assertEqual(result['mean_committed'],1.6)

    def test_k2_conditional_survival(self):
        result=acceptance([dict(rounds=5,accepted=5,bonus=2,tail=1)],2)
        self.assertEqual(result['a1'],3/5)
        self.assertEqual(result['conditional_a2'],2/3)
        self.assertEqual(result['mean_committed'],2.)


class ScheduleTests(unittest.TestCase):
    def test_rejection_and_next_round_restart_with_first_budget(self):
        runner=object.__new__(ScheduledRunner)
        calls=[]
        runner.outputs={}
        runner.graphs={}
        for action,q in [('high',1),('low',1),('full',3),('full',1)]:
            key=action,q
            runner.outputs[key]=key
            runner.graphs[key]=SimpleNamespace(replay=lambda key=key:calls.append(key))
        schedule=('high','low')
        for _ in range(3):
            self.assertEqual(runner.replay(schedule,1),('high',1))
            self.assertEqual(runner.replay(schedule,1),('low',1))
            runner.replay('full',3)  # any acceptance/rejection outcome
        runner.replay('full',1)  # serial tail
        self.assertEqual(runner.replay(schedule,1),('high',1))
        self.assertEqual(calls[:3],[('high',1),('low',1),('full',3)])


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class AffineTests(unittest.TestCase):
    @torch.inference_mode()
    def test_fused_writeback_exact_and_graph_inputs_live(self):
        torch.manual_seed(93003)
        h,i=256,640  # include masked final reduction tile
        weights=pack(torch.randn(1,2*i,h,device='cuda',dtype=torch.bfloat16)*.03,
                     torch.randn(1,h,i,device='cuda',dtype=torch.bfloat16)*.03,8)
        x=torch.randn(1,h,device='cuda',dtype=torch.bfloat16)
        ids=torch.zeros((1,1),device='cuda',dtype=torch.long)
        routed=torch.ones((1,1),device='cuda',dtype=torch.bfloat16)
        bias=torch.randn(h,device='cuda',dtype=torch.float32)*.01
        scale=torch.tensor(1.031,device='cuda',dtype=torch.float32)
        for b,s in [(None,None),(bias,None),(None,scale),(bias,scale),
                    (torch.zeros_like(bias),torch.ones_like(scale))]:
            reference=execute_experts(x,ids,routed,**weights).float()
            if s is not None:reference=reference*s
            if b is not None:reference=reference+b
            result=execute_affine(x,ids,routed,weights,b,s)
            torch.testing.assert_close(result,reference.bfloat16(),rtol=0,atol=0)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):execute_affine(x,ids,routed,weights,bias,scale)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):result=execute_affine(x,ids,routed,weights,bias,scale)
        x.mul_(.5);bias.add_(.01);scale.fill_(.973)
        graph.replay()
        ref=(execute_experts(x,ids,routed,**weights).float()*scale+bias).bfloat16()
        torch.testing.assert_close(result,ref,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
