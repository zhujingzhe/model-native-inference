"""R03 draft-only affine writeback; R07 fixed schedules over existing graphs."""
import types

import torch
import triton
import triton.language as tl

from expert_kernels import _quant_gate_vector, _quant_down_vector, execute_experts
from runtime_followup import GraphRunner


@triton.jit
def _affine_writeback(Parts, Bias, Scale, Out, H:tl.constexpr,
                      HAS_BIAS:tl.constexpr, HAS_SCALE:tl.constexpr, B:tl.constexpr):
    cols=tl.program_id(0)*B+tl.arange(0,B)
    value=tl.load(Parts+cols,cols<H,other=0).to(tl.float32)
    if HAS_SCALE:
        value=value*tl.load(Scale).to(tl.float32)
    if HAS_BIAS:
        value=value+tl.load(Bias+cols,cols<H,other=0).to(tl.float32)
    tl.store(Out+cols,value,cols<H)


def execute_affine(x, ids, weights, packed, bias=None, scale=None):
    """Single-token, single-expert W8 dense FFN; same three launches as original."""
    assert x.ndim==2 and x.shape[0]==1 and ids.shape==(1,1) and packed['bits']==8
    assert x.dtype==torch.bfloat16 and x.is_contiguous()
    h=x.shape[1];i=packed['wg'].shape[1]//2
    z=torch.empty((1,i),device=x.device,dtype=x.dtype)
    parts=torch.empty_like(x);out=torch.empty_like(x)
    common=dict(H=h,I=i,T=1,RS=ids.stride(0),BITS=8,BO=4,BK=512)
    _quant_gate_vector[(triton.cdiv(i,4),1)](x,packed['wg'],packed['sg'],ids,z,**common,num_warps=4)
    _quant_down_vector[(triton.cdiv(h,4),1)](z,packed['wd'],packed['sd'],ids,weights,parts,
        WS=weights.stride(0),**common,num_warps=4)
    _affine_writeback[(triton.cdiv(h,256),)](parts,bias if bias is not None else parts,
        scale if scale is not None else parts,out,h,bias is not None,scale is not None,256,
        num_warps=4,enable_fp_fusion=False)
    return out


def install_affine(h):
    h.affine_bank={}
    for li,layer in enumerate(h.body.layers):
        m=layer.mlp
        native=types.MethodType(type(m).forward,m)
        ids=torch.zeros((1,1),device='cuda',dtype=torch.long)
        weights=torch.ones((1,1),device='cuda',dtype=torch.bfloat16)
        def forward(module,x,_li=li,_native=native,_ids=ids,_weights=weights):
            if h.action=='full':
                return _native(x)
            packed=h.neuron_bank[h.action][_li]
            affine=h.affine_bank.get(h.action)
            if affine is None or _li>=30:
                return execute_experts(x.reshape(1,-1),_ids,_weights,**packed).reshape_as(x)
            bias,scale=affine
            return execute_affine(x.reshape(1,-1),_ids,_weights,packed,
                None if bias is None else bias[_li],
                None if scale is None else scale[_li]).reshape_as(x)
        m.forward=types.MethodType(forward,m)


class ScheduledRunner(GraphRunner):
    """A tuple action is a fixed two-position schedule; verified KV is unchanged."""
    def prefill(self,ids):
        self.draft_position=0
        return super().prefill(ids)

    def replay(self,action,q):
        if isinstance(action,tuple):
            assert q==1 and len(action)==2
            position=getattr(self,'draft_position',0)
            selected=action[position]
            self.draft_position=(position+1)%2
            return super().replay(selected,q)
        if action=='full' and q>1:
            self.draft_position=0
        return super().replay(action,q)
