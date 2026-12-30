"""Group-128 symmetric weight-only quantization of DRAFT FFNs, never target."""
import types

import torch

from expert_kernels import execute_experts


@torch.inference_mode()
def quantize(w,bits):
    assert bits in (4,8) and w.shape[-1]%128==0
    bound=2**(bits-1)-1
    cols=w.shape[-1]
    flat=w.reshape(-1,cols)
    factor=2 if bits==4 else 1
    output=torch.empty((flat.shape[0],cols//factor),device=w.device,dtype=torch.uint8 if bits==4 else torch.int8)
    scale_output=torch.empty((flat.shape[0],cols//128),device=w.device,dtype=torch.bfloat16)
    # Bound conversion workspace even for a 128-expert layer near VRAM capacity.
    for lo in range(0,flat.shape[0],4096):
        hi=min(lo+4096,flat.shape[0])
        groups=flat[lo:hi].float().reshape(hi-lo,-1,128)
        maximum=groups.abs().amax(-1)
        scales=torch.where(maximum>0,maximum/bound,1.).bfloat16()
        q=(groups/scales.float()[...,None]).round().clamp(-bound,bound).to(torch.int8).reshape(hi-lo,cols)
        if bits==4:
            unsigned=(q+8).to(torch.uint8)
            q=unsigned[...,::2] | (unsigned[...,1::2]<<4)
        output[lo:hi].copy_(q)
        scale_output[lo:hi].copy_(scales)
    return output.reshape(*w.shape[:-1],cols//factor),scale_output.reshape(*w.shape[:-1],cols//128)


def dequantize(q,scale,bits):
    if bits==4:
        q=torch.stack([(q&15).to(torch.int16)-8,(q>>4).to(torch.int16)-8],-1).flatten(-2)
    return (q.float().reshape(*scale.shape,128)*scale.float()[...,None]).flatten(-2).bfloat16()


@torch.inference_mode()
def pack(gate_up,down,bits):
    wg,sg=quantize(gate_up,bits)
    wd,sd=quantize(down,bits)
    return dict(wg=wg,wd=wd,sg=sg,sd=sd,bits=bits)


@torch.inference_mode()
def install_draft_quant(h,rate,bits,layers=None):
    assert bits in (4,8)
    limit=h.n if layers is None else layers
    assert 1<=limit<=h.n
    assert h.moe or limit==h.n, 'dense uses one uniform packed representation'
    size=0
    for li,layer in enumerate(h.body.layers):
        if li>=limit:
            break
        if h.moe:
            m=layer.mlp.experts
            packed=pack(m.gate_up_proj,m.down_proj,bits)
            m.draft_quant=packed
            m.draft_full_topk=h.config.num_experts_per_tok
        else:
            gate,up,down=h.packed[rate][li]
            packed=pack(torch.cat([gate,up],0)[None],down[None],bits)
            ids=torch.zeros((1,1),device=gate.device,dtype=torch.long)
            weights=torch.ones((1,1),device=gate.device,dtype=torch.bfloat16)
            m=layer.mlp
            original=m.forward
            def forward(module,x,_li=li,_original=original,_packed=packed,_ids=ids,_weights=weights):
                if h.action=='full' or h.action==_li//(h.n//6):
                    return _original(x)
                assert x.numel()==x.shape[-1], 'quantized dense draft only supports one token'
                return execute_experts(x.reshape(1,-1),_ids,_weights,**_packed).reshape_as(x)
            m.forward=types.MethodType(forward,m)
        size+=sum(t.numel()*t.element_size() for t in packed.values() if isinstance(t,torch.Tensor))
        if (li+1)%12==0:
            print(f'packed draft W{bits}: {li+1}/{limit} layers',flush=True)
    if not h.moe:
        # The installed draft path no longer reads the BF16 sparse copies.
        # Full/rescue paths still use untouched original target parameters.
        h.packed.pop(rate)
    return size
