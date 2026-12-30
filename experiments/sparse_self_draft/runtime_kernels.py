"""Inference-only fused operations shared by target and draft."""
import types

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(X,W,Y,D:tl.constexpr,EPS:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    cols=tl.arange(0,B)
    x=tl.load(X+row*D+cols,cols<D,other=0).to(tl.float32)
    variance=tl.sum(x*x,0)/D
    normalized=(x*tl.rsqrt(variance+EPS)).to(Y.dtype.element_ty)
    weight=tl.load(W+cols,cols<D,other=0)
    # Native Qwen casts the normalized activation BEFORE multiplying weight.
    out=normalized.to(tl.float32)*weight.to(tl.float32)
    tl.store(Y+row*D+cols,out,cols<D)


def rms_norm(module,x):
    contiguous=x.contiguous()
    output=torch.empty_like(contiguous)
    dim=x.shape[-1]
    _rms[(x.numel()//dim,)](contiguous,module.weight,output,dim,module.variance_epsilon,
        triton.next_power_of_2(dim),num_warps=4 if dim<=4096 else 8)
    return output


def install_norms(h):
    count=0
    for module in h.model.modules():
        if type(module).__name__ in ('Qwen3RMSNorm','Qwen3MoeRMSNorm'):
            module.forward=types.MethodType(rms_norm,module)
            count+=1
    assert count>0
    return count
