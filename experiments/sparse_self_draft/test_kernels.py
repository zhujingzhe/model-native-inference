"""Local CUDA kernel checks: BF16 rounding, routing, strides, live graph inputs."""
from types import SimpleNamespace
import unittest

import torch
from transformers.integrations.moe import batched_mm_experts_forward

from expert_kernels import execute_experts, fused_experts
from runtime_kernels import rms_norm
from decode_attention import attention, rope_cache
from quant_draft import dequantize, pack


@unittest.skipUnless(torch.cuda.is_available(),'CUDA is required')
class KernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_lowbit_matches_dequantized_reference_and_never_changes_target(self):
        h,i,e,n=256,128,16,3
        m=SimpleNamespace(num_experts=e,
            gate_up_proj=torch.randn(e,2*i,h,device='cuda',dtype=torch.bfloat16)*.03,
            down_proj=torch.randn(e,h,i,device='cuda',dtype=torch.bfloat16)*.03,
            has_gate=True,has_bias=False,is_transposed=False,
            _apply_gate=lambda x:torch.nn.functional.silu(x.chunk(2,-1)[0])*x.chunk(2,-1)[1])
        x=torch.randn(n,h,device='cuda',dtype=torch.bfloat16)
        ids=torch.rand(n,e,device='cuda').topk(8,-1).indices
        weights=torch.rand(n,8,device='cuda').softmax(-1).bfloat16()
        before=fused_experts(m,x,ids,weights)
        for bits in (4,8):
            packed=pack(m.gate_up_proj,m.down_proj,bits)
            ref=SimpleNamespace(**{**vars(m),
                'gate_up_proj':dequantize(packed['wg'],packed['sg'],bits),
                'down_proj':dequantize(packed['wd'],packed['sd'],bits)})
            expected=batched_mm_experts_forward(ref,x,ids[:,:4],weights[:,:4])
            result=execute_experts(x,ids[:,:4],weights[:,:4],**packed)
            self.assertLess(float((expected.float()-result.float()).norm()/expected.float().norm()),.01)
            m.draft_quant=packed;m.draft_full_topk=8
            self.assertTrue(torch.equal(before,fused_experts(m,x,ids,weights)))

    @torch.inference_mode()
    def test_rope_cache_prefix_and_causal_gqa(self):
        for n,start_value in ((1,0),(3,17),(9,490)):
            hq,hk,d,cap=32,4,128,512
            q=torch.randn(1,n,hq,d,device='cuda',dtype=torch.bfloat16)
            k=torch.randn(1,n,hk,d,device='cuda',dtype=torch.bfloat16)
            v=torch.randn_like(k)
            cos=torch.randn(1,n,d,device='cuda',dtype=torch.bfloat16)
            sin=torch.randn_like(cos)
            ck=torch.randn(1,hk,cap,d,device='cuda',dtype=torch.bfloat16)
            cv=torch.randn_like(ck)
            prefix=(ck[:,:,:start_value].clone(),cv[:,:,:start_value].clone())
            start=torch.tensor(start_value,device='cuda')
            rotated=rope_cache(q,k,v,cos,sin,start,ck,cv)
            def ref_rotate(x):
                half=torch.cat((-x[...,d//2:],x[...,:d//2]),dim=-1)
                return x*cos[:,:,None,:]+half*sin[:,:,None,:]
            torch.testing.assert_close(rotated,ref_rotate(q),rtol=0,atol=0)
            torch.testing.assert_close(ck[:,:,start_value:start_value+n],ref_rotate(k).transpose(1,2),rtol=0,atol=0)
            torch.testing.assert_close(cv[:,:,start_value:start_value+n],v.transpose(1,2),rtol=0,atol=0)
            self.assertTrue(torch.equal(prefix[0],ck[:,:,:start_value]))
            self.assertTrue(torch.equal(prefix[1],cv[:,:,:start_value]))
            mask=torch.arange(cap,device='cuda')[None,:] <= start_value+torch.arange(n,device='cuda')[:,None]
            ref=torch.nn.functional.scaled_dot_product_attention(rotated.transpose(1,2),ck.repeat_interleave(hq//hk,1),
                cv.repeat_interleave(hq//hk,1),attn_mask=mask[None,None],scale=d**-.5).transpose(1,2)
            out=attention(rotated,ck,cv,start,d**-.5)
            torch.testing.assert_close(out,ref,rtol=.015,atol=.015)

    @torch.inference_mode()
    def test_rms_native_rounding_and_noncontiguous(self):
        for dim in (128,2048,4096):
            for transpose in (False,True):
                x=torch.randn(2,3,dim,device='cuda',dtype=torch.bfloat16)
                if transpose:
                    x=x.transpose(0,1)
                m=SimpleNamespace(weight=torch.randn(dim,device='cuda',dtype=torch.bfloat16),variance_epsilon=1e-6)
                f=x.float(); normalized=(f*torch.rsqrt(f.square().mean(-1,keepdim=True)+m.variance_epsilon)).bfloat16()
                ref=m.weight*normalized
                result=rms_norm(m,x)
                torch.testing.assert_close(result,ref,rtol=.008,atol=.008)

    @torch.inference_mode()
    def test_expert_routing_strides_and_graph_refresh(self):
        torch.manual_seed(4432)
        h,i,e,n=256,128,16,3
        module=SimpleNamespace(num_experts=e,
            gate_up_proj=torch.randn(e,2*i,h,device='cuda',dtype=torch.bfloat16)*.03,
            down_proj=torch.randn(e,h,i,device='cuda',dtype=torch.bfloat16)*.03,
            has_gate=True,has_bias=False,is_transposed=False,
            _apply_gate=lambda x:torch.nn.functional.silu(x.chunk(2,-1)[0])*x.chunk(2,-1)[1])
        x=torch.randn(n,h,device='cuda',dtype=torch.bfloat16)
        ids=torch.rand(n,e,device='cuda').topk(8,-1).indices
        weights=torch.rand(n,8,device='cuda').softmax(-1).bfloat16()
        for t in (4,8):
            routed,w=ids[:,:t],weights[:,:t]
            # Warmup outside capture, including Triton compilation.
            stream=torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fused_experts(module,x,routed,w)
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output=fused_experts(module,x,routed,w)
            for shift in (1,3):
                ids.add_(shift).remainder_(e)
                x.mul_(.75)
                graph.replay()
                ref=batched_mm_experts_forward(module,x,routed,w)
                error=(ref.float()-output.float()).norm()/ref.float().norm().clamp_min(1e-9)
                self.assertLess(float(error),.01)
                self.assertTrue(torch.isfinite(output).all())


if __name__=='__main__':
    unittest.main()
