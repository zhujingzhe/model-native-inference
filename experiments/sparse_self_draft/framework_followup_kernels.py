"""Dense single-token specialization of the EXISTING W8 reduction kernels.

Only output-row tiling is varied (BK stays 512). No requantization or changed
weights. Compiler layouts can still change rounding: BO1/2 failed bitwise
checks in the recorded screen. For one expert of weight one,
the existing combine kernel is an identity copy and need not be launched.
"""
import torch
import triton

from expert_kernels import _quant_gate_vector, _quant_down_vector, execute_experts


def execute_dense(hidden_states,top_k_index,top_k_weights,wg,wd,sg=None,sd=None,bits=0,bo=4):
    n,h=hidden_states.shape;t=top_k_index.shape[1]
    if not (n==1 and t==1 and wg.shape[0]==1 and bits==8):
        return execute_experts(hidden_states,top_k_index,top_k_weights,wg,wd,sg,sd,bits)
    i=wg.shape[1]//2
    z=torch.empty((1,i),device=hidden_states.device,dtype=hidden_states.dtype)
    result=torch.empty_like(hidden_states)
    common=dict(H=h,I=i,T=1,RS=top_k_index.stride(0),BITS=8,BO=bo,BK=512)
    _quant_gate_vector[(triton.cdiv(i,bo),1)](hidden_states,wg,sg,top_k_index,z,**common,num_warps=4)
    _quant_down_vector[(triton.cdiv(h,bo),1)](z,wd,sd,top_k_index,top_k_weights,result,
        WS=top_k_weights.stride(0),**common,num_warps=4)
    return result
