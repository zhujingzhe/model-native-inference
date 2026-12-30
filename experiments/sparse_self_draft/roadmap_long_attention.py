"""Draft-only window and quantized read-view; BF16 target/cache stay authoritative."""
import types

import torch
import triton
import triton.language as tl
from transformers.cache_utils import StaticCache

from decode_attention import _attention_finish,rope_cache
from roadmap_long_common import CampaignRunner


@triton.jit
def _quant_view(K,V,QK,QV,SK,SV,Start,N:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,CAP:tl.constexpr,OFFSET:tl.constexpr):
    row=tl.program_id(0);head=row//N;position=tl.load(Start)+row%N+OFFSET;d=tl.arange(0,D)
    address=(head*CAP+position)*D+d
    k=tl.load(K+address).to(tl.float32);v=tl.load(V+address).to(tl.float32)
    ks=tl.maximum(tl.max(tl.abs(k),0)/127.,1.e-10).to(tl.float32)
    vs=tl.maximum(tl.max(tl.abs(v),0)/127.,1.e-10).to(tl.float32)
    # Scales stored as FP32 so rounding here and subsequent dequantization agree.
    qk=tl.extra.cuda.libdevice.nearbyint(k/ks).to(tl.int8)
    qv=tl.extra.cuda.libdevice.nearbyint(v/vs).to(tl.int8)
    tl.store(QK+address,qk);tl.store(QV+address,qv)
    tl.store(SK+head*CAP+position,ks);tl.store(SV+head*CAP+position,vs)


def quant_update(cache,view,start,n,offset=0):
    k,v,sk,sv=view;_,hk,capacity,d=k.shape
    _quant_view[(n*hk,)](cache.keys,cache.values,k,v,sk,sv,start,n,hk,d,capacity,offset,num_warps=4)


@triton.jit
def _parts(Q,K,V,SK,SV,Start,Parts,Stats,N:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,D:tl.constexpr,
           CAP:tl.constexpr,SPLITS:tl.constexpr,BS:tl.constexpr,SCALE:tl.constexpr,WINDOW:tl.constexpr,QUANT:tl.constexpr):
    token=tl.program_id(0);head=tl.program_id(1);split=tl.program_id(2)
    last=tl.load(Start)+token;lo=tl.maximum(0,last-WINDOW+1)
    s=lo+split*BS+tl.arange(0,BS);d=tl.arange(0,D);kh=head//(HQ//HK)
    valid=(s<CAP)&(s<=last)&(s<lo+WINDOW)
    q=tl.load(Q+(token*HQ+head)*D+d).to(tl.float32)
    k=tl.load(K+(kh*CAP+s[:,None])*D+d[None,:],valid[:,None],other=0).to(tl.float32)
    v=tl.load(V+(kh*CAP+s[:,None])*D+d[None,:],valid[:,None],other=0).to(tl.float32)
    if QUANT:
        k*=tl.load(SK+kh*CAP+s,valid,other=0)[:,None]
        v*=tl.load(SV+kh*CAP+s,valid,other=0)[:,None]
    logits=tl.sum(k*q[None,:],1)*SCALE;logits=tl.where(valid,logits,float('-inf'))
    maximum=tl.maximum(tl.max(logits,0),-1.e30);prob=tl.exp(logits-maximum)
    row=(token*HQ+head)*SPLITS+split
    tl.store(Parts+row*D+d,tl.sum(prob[:,None]*v,0))
    tl.store(Stats+row*2,maximum);tl.store(Stats+row*2+1,tl.sum(prob,0))


def view_attention(q,k,v,start,scale,window=None,scales=None):
    _,n,hq,d=q.shape;hk=k.shape[1];cap=k.shape[2];window=min(window or cap,cap)
    splits=triton.cdiv(window,128);parts=torch.empty(n,hq,splits,d,device=q.device,dtype=torch.float32)
    stats=torch.empty(n,hq,splits,2,device=q.device,dtype=torch.float32);out=torch.empty_like(q)
    sk,sv=scales if scales is not None else (k,v)
    _parts[(n,hq,splits)](q,k,v,sk,sv,start,parts,stats,n,hq,hk,d,cap,splits,128,scale,window,scales is not None,num_warps=8)
    _attention_finish[(n*hq,)](parts,stats,out,hq,d,splits,triton.next_power_of_2(splits),num_warps=4)
    return out


def install_views(h):
    h.use_quant_view=False;h.quant_views={}
    for layer in h.body.layers:
        module=layer.self_attn;original=module.forward
        def forward(self,hidden_states,position_embeddings,attention_mask,past_key_values=None,_original=original,**kwargs):
            batch,n,_=hidden_states.shape
            supported=batch==1 and n<=9 and isinstance(past_key_values,StaticCache)
            window=512 if str(h.action).endswith('_window') else None
            draft_quant=str(h.action).endswith('_kv8')
            if not supported or (window is None and not draft_quant):
                result=_original(hidden_states,position_embeddings,attention_mask,past_key_values,**kwargs)
                if supported and h.use_quant_view:
                    cache=past_key_values.layers[self.layer_idx]
                    quant_update(cache,h.quant_views[self.layer_idx],cache.cumulative_length,n,offset=-n)
                return result
            shape=(batch,n,-1,self.head_dim)
            q=self.q_norm(self.q_proj(hidden_states).view(shape));k=self.k_norm(self.k_proj(hidden_states).view(shape))
            v=self.v_proj(hidden_states).view(shape);cache=past_key_values.layers[self.layer_idx];start=cache.cumulative_length
            cos,sin=position_embeddings;rotated=rope_cache(q,k,v,cos,sin,start,cache.keys,cache.values)
            if draft_quant:
                view=h.quant_views[self.layer_idx];quant_update(cache,view,start,n)
                qk,qv,sk,sv=view;out=view_attention(rotated,qk,qv,start,self.scaling,scales=(sk,sv))
            else:out=view_attention(rotated,cache.keys,cache.values,start,self.scaling,window=window)
            start.add_(n)
            return self.o_proj(out.reshape(batch,n,-1)),None
        module.forward=types.MethodType(forward,module)


class ViewRunner(CampaignRunner):
    def init_views(self):
        h=self.h
        for li,cache in enumerate(self.cache.layers):
            shape=cache.keys.shape
            h.quant_views[li]=(torch.empty(shape,dtype=torch.int8,device='cuda'),torch.empty(shape,dtype=torch.int8,device='cuda'),
                torch.empty(shape[:-1],dtype=torch.float32,device='cuda'),torch.empty(shape[:-1],dtype=torch.float32,device='cuda'))
        self.quant_graphs={};self.quant_outputs={};h.use_quant_view=True
        for q in self.inputs:
            previous=self.graphs['full',q],self.outputs['full',q]
            self.capture('full',q);self.quant_graphs[q]=self.graphs['full',q];self.quant_outputs[q]=self.outputs['full',q]
            self.graphs['full',q],self.outputs['full',q]=previous
        h.use_quant_view=False

    def replay(self,action,q):
        if action=='full' and self.h.use_quant_view:
            self.quant_graphs[q].replay();return self.quant_outputs[q]
        return super().replay(action,q)

    def prefill(self,ids):
        super().prefill(ids)
        if self.h.use_quant_view:
            # Complete initial read-view construction is charged to prefill P.
            self.start.zero_()
            for li,cache in enumerate(self.cache.layers):quant_update(cache,self.h.quant_views[li],self.start,ids.shape[1])
            self.start.fill_(ids.shape[1])

    def generate(self,ids,n=64,action='full',**kwargs):
        self.h.use_quant_view=str(action).endswith('_kv8')
        try:return super().generate(ids,n,action,**kwargs)
        finally:self.h.use_quant_view=False
