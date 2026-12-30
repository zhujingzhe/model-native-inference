"""Small-Q static-cache GQA: fused RoPE/cache writes and split-K attention.

No KV-head replication. Ordinary prefill and unsupported cache types retain the
native path. The local decode experiment uses batch=1, head_dim=128, Q<=9.
"""
import types

import torch
import triton
import triton.language as tl
from transformers.cache_utils import StaticCache


@triton.jit
def _rope_cache(Q,K,V,Cos,Sin,Start,OutQ,CacheK,CacheV,N:tl.constexpr,HQ:tl.constexpr,
                HK:tl.constexpr,D:tl.constexpr,CAP:tl.constexpr):
    token=tl.program_id(0)
    head=tl.program_id(1)
    d=tl.arange(0,D)
    other=(d+D//2)%D
    sign=tl.where(d<D//2,-1.,1.)
    c=tl.load(Cos+token*D+d).to(tl.float32)
    s=tl.load(Sin+token*D+d).to(tl.float32)
    if head<HQ:
        x=tl.load(Q+(token*HQ+head)*D+d).to(tl.float32)
        rotated=tl.load(Q+(token*HQ+head)*D+other).to(tl.float32)*sign
        a=(x*c).to(tl.bfloat16).to(tl.float32)
        b=(rotated*s).to(tl.bfloat16).to(tl.float32)
        tl.store(OutQ+(token*HQ+head)*D+d,a+b)
    else:
        kh=head-HQ
        x=tl.load(K+(token*HK+kh)*D+d).to(tl.float32)
        rotated=tl.load(K+(token*HK+kh)*D+other).to(tl.float32)*sign
        a=(x*c).to(tl.bfloat16).to(tl.float32)
        b=(rotated*s).to(tl.bfloat16).to(tl.float32)
        position=tl.load(Start)+token
        address=(kh*CAP+position)*D+d
        tl.store(CacheK+address,a+b)
        value=tl.load(V+(token*HK+kh)*D+d)
        tl.store(CacheV+address,value)


@triton.jit
def _attention_parts(Q,K,V,Start,Parts,Stats,N:tl.constexpr,HQ:tl.constexpr,HK:tl.constexpr,
                     D:tl.constexpr,CAP:tl.constexpr,SPLITS:tl.constexpr,BS:tl.constexpr,SCALE:tl.constexpr):
    token=tl.program_id(0)
    head=tl.program_id(1)
    split=tl.program_id(2)
    s=split*BS+tl.arange(0,BS)
    d=tl.arange(0,D)
    kh=head//(HQ//HK)
    last=tl.load(Start)+token
    mask=(s<CAP)&(s<=last)
    q=tl.load(Q+(token*HQ+head)*D+d).to(tl.float32)
    k=tl.load(K+(kh*CAP+s[:,None])*D+d[None,:],mask[:,None],other=0).to(tl.float32)
    logits=tl.sum(k*q[None,:],1)*SCALE
    logits=tl.where(mask,logits,float('-inf'))
    maximum=tl.maximum(tl.max(logits,0),-1.e30)
    prob=tl.exp(logits-maximum)
    denom=tl.sum(prob,0)
    value=tl.load(V+(kh*CAP+s[:,None])*D+d[None,:],mask[:,None],other=0).to(tl.float32)
    numerator=tl.sum(prob[:,None]*value,0)
    row=(token*HQ+head)*SPLITS+split
    tl.store(Parts+row*D+d,numerator)
    tl.store(Stats+row*2,maximum)
    tl.store(Stats+row*2+1,denom)


@triton.jit
def _attention_finish(Parts,Stats,Out,HQ:tl.constexpr,D:tl.constexpr,SPLITS:tl.constexpr,
                      SS:tl.constexpr):
    row=tl.program_id(0)
    s=tl.arange(0,SS)
    d=tl.arange(0,D)
    maximum=tl.load(Stats+(row*SPLITS+s)*2,s<SPLITS,other=-1.e30)
    denom=tl.load(Stats+(row*SPLITS+s)*2+1,s<SPLITS,other=0)
    weight=tl.exp(maximum-tl.max(maximum,0))
    value=tl.load(Parts+(row*SPLITS+s[:,None])*D+d[None,:],s[:,None]<SPLITS,other=0)
    result=tl.sum(value*weight[:,None],0)/tl.sum(denom*weight,0)
    tl.store(Out+row*D+d,result)


def rope_cache(q,k,v,cos,sin,start,cache_k,cache_v):
    _,n,hq,d=q.shape
    hk=k.shape[2];capacity=cache_k.shape[2]
    out=torch.empty_like(q)
    _rope_cache[(n,hq+hk)](q,k,v,cos,sin,start,out,cache_k,cache_v,n,hq,hk,d,capacity,num_warps=4,
                          enable_fp_fusion=False)
    return out


def attention(q,cache_k,cache_v,start,scale):
    _,n,hq,d=q.shape
    hk=cache_k.shape[1];capacity=cache_k.shape[2]
    bs=128; splits=triton.cdiv(capacity,bs)
    parts=torch.empty((n,hq,splits,d),device=q.device,dtype=torch.float32)
    stats=torch.empty((n,hq,splits,2),device=q.device,dtype=torch.float32)
    out=torch.empty_like(q)
    _attention_parts[(n,hq,splits)](q,cache_k,cache_v,start,parts,stats,n,hq,hk,d,capacity,splits,bs,scale,num_warps=8)
    _attention_finish[(n*hq,)](parts,stats,out,hq,d,splits,triton.next_power_of_2(splits),num_warps=4)
    return out


def install_attention(h):
    count=0
    for layer in h.body.layers:
        module=layer.self_attn
        original=module.forward
        def forward(self,hidden_states,position_embeddings,attention_mask,past_key_values=None,_original=original,**kwargs):
            batch,n,_=hidden_states.shape
            if batch!=1 or n>9 or self.head_dim!=128 or not isinstance(past_key_values,StaticCache):
                return _original(hidden_states,position_embeddings=position_embeddings,attention_mask=attention_mask,
                                 past_key_values=past_key_values,**kwargs)
            assert self.sliding_window is None
            shape=(batch,n,-1,self.head_dim)
            q=self.q_norm(self.q_proj(hidden_states).view(shape))
            k=self.k_norm(self.k_proj(hidden_states).view(shape))
            v=self.v_proj(hidden_states).view(shape)
            cache=past_key_values.layers[self.layer_idx]
            start=cache.cumulative_length
            cos,sin=position_embeddings
            rotated=rope_cache(q,k,v,cos,sin,start,cache.keys,cache.values)
            out=attention(rotated,cache.keys,cache.values,start,self.scaling)
            start.add_(n)
            out=self.o_proj(out.reshape(batch,n,-1))
            return out,None
        module.forward=types.MethodType(forward,module)
        count+=1
    return count
