"""Draft-only W8 Q/K/V/O projections; norms, RoPE, attention and target unchanged."""
import types

import torch

from draft_head_probe import linear_w8
from quant_draft import quantize


@torch.inference_mode()
def install_attention_w8(h):
    size=0
    for layer in h.body.layers:
        for name in ('q_proj','k_proj','v_proj','o_proj'):
            module=getattr(layer.self_attn,name)
            assert module.bias is None
            packed=quantize(module.weight,8)
            original=module.forward
            def forward(self,x,_packed=packed,_original=original):
                if h.action=='full' or x.numel()!=x.shape[-1]:return _original(x)
                return linear_w8(x.contiguous(),*_packed)
            module.forward=types.MethodType(forward,module)
            module.followup_w8=packed
            size+=sum(t.numel()*t.element_size() for t in packed)
    return size
