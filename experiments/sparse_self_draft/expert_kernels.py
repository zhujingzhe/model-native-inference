"""Small-batch BF16 MoE: read expert weights in place, without weight gather.

One tile handles an expert's routed token rows. Experts unused by the current
batch exit on the GPU; no Python expert loop or CPU routing synchronization.
This experimental path targets the local Qwen3 MoE shapes, N<=16, top-k<=8.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _weight(W,S,rows,cols,mask,C:tl.constexpr,BITS:tl.constexpr):
    if BITS==0:
        result=tl.load(W+rows*C+cols,mask,other=0)
    else:
        if BITS==8:
            value=tl.load(W+rows*C+cols,mask,other=0).to(tl.float32)
        else:
            packed=tl.load(W+rows*(C//2)+cols//2,mask,other=0).to(tl.int32)
            value=((packed>>((cols%2)*4))&15).to(tl.float32)-8.
        scale=tl.load(S+rows*(C//128)+cols//128,mask,other=0).to(tl.float32)
        result=(value*scale).to(tl.bfloat16)
    return result


@triton.jit
def _gate_up(X,W,S,Ids,Z,N:tl.constexpr,H:tl.constexpr,I:tl.constexpr,T:tl.constexpr,
             RS:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,RT:tl.constexpr,BITS:tl.constexpr):
    expert=tl.program_id(1)
    m=tl.arange(0,BM)
    slots=tl.arange(0,RT)
    ids=tl.load(Ids+m[:,None]*RS+slots[None,:],(m[:,None]<N)&(slots[None,:]<T),other=-1)
    matches=ids==expert
    slot=tl.max(tl.where(matches,slots[None,:]+1,0),1)-1
    active=(m<N)&(slot>=0)
    if tl.sum(active.to(tl.int32),0)>0:
        cols=tl.program_id(0)*BN+tl.arange(0,BN)
        kr=tl.arange(0,BK)
        gate=tl.zeros((BM,BN),tl.float32)
        up=tl.zeros((BM,BN),tl.float32)
        for begin in range(tl.cdiv(H,BK)):
            ks=begin*BK+kr
            x=tl.load(X+m[:,None]*H+ks[None,:],active[:,None]&(ks[None,:]<H),other=0)
            rows=expert*(2*I)+cols[None,:]
            mask=(cols[None,:]<I)&(ks[:,None]<H)
            wg=_weight(W,S,rows,ks[:,None],mask,H,BITS)
            wu=_weight(W,S,rows+I,ks[:,None],mask,H,BITS)
            gate=tl.dot(x,wg,gate)
            up=tl.dot(x,wu,up)
        # Match the separate BF16 linear -> SiLU -> multiply rounding stages.
        g=gate.to(tl.bfloat16).to(tl.float32)
        u=up.to(tl.bfloat16).to(tl.float32)
        a=(g*tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
        z=(a*u).to(tl.bfloat16)
        tl.store(Z+(m[:,None]*T+slot[:,None])*I+cols[None,:],z,active[:,None]&(cols[None,:]<I))


@triton.jit
def _down(Z,W,S,Ids,R,Parts,N:tl.constexpr,H:tl.constexpr,I:tl.constexpr,T:tl.constexpr,
          RS:tl.constexpr,WS:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,RT:tl.constexpr,BITS:tl.constexpr):
    expert=tl.program_id(1)
    m=tl.arange(0,BM)
    slots=tl.arange(0,RT)
    ids=tl.load(Ids+m[:,None]*RS+slots[None,:],(m[:,None]<N)&(slots[None,:]<T),other=-1)
    slot=tl.max(tl.where(ids==expert,slots[None,:]+1,0),1)-1
    active=(m<N)&(slot>=0)
    if tl.sum(active.to(tl.int32),0)>0:
        cols=tl.program_id(0)*BN+tl.arange(0,BN)
        kr=tl.arange(0,BK)
        out=tl.zeros((BM,BN),tl.float32)
        for begin in range(tl.cdiv(I,BK)):
            ks=begin*BK+kr
            z=tl.load(Z+(m[:,None]*T+slot[:,None])*I+ks[None,:],active[:,None]&(ks[None,:]<I),other=0)
            w=_weight(W,S,expert*H+cols[None,:],ks[:,None],(cols[None,:]<H)&(ks[:,None]<I),I,BITS)
            out=tl.dot(z,w,out)
        weights=tl.load(R+m*WS+slot,active,other=0).to(tl.float32)
        weighted=(out.to(tl.bfloat16).to(tl.float32)*weights[:,None]).to(tl.bfloat16)
        tl.store(Parts+(m[:,None]*T+slot[:,None])*H+cols[None,:],weighted,active[:,None]&(cols[None,:]<H))


@triton.jit
def _combine(Parts,Out,H:tl.constexpr,T:tl.constexpr,RT:tl.constexpr,B:tl.constexpr):
    token=tl.program_id(0)
    cols=tl.program_id(1)*B+tl.arange(0,B)
    slots=tl.arange(0,RT)
    values=tl.load(Parts+(token*T+slots[:,None])*H+cols[None,:],(slots[:,None]<T)&(cols[None,:]<H),other=0)
    out=tl.sum(values.to(tl.float32),0)
    tl.store(Out+token*H+cols,out,cols<H)


@triton.jit
def _quant_values(W,rows,cols,mask,C:tl.constexpr,BITS:tl.constexpr):
    if BITS==8:
        values=tl.load(W+rows*C+cols,mask,other=0).to(tl.float32)
    else:
        raw=tl.load(W+rows*(C//2)+cols//2,mask,other=0).to(tl.int32)
        values=((raw>>((cols%2)*4))&15).to(tl.float32)-8.
    return values


@triton.jit
def _quant_gate_vector(X,W,S,Ids,Z,H:tl.constexpr,I:tl.constexpr,T:tl.constexpr,RS:tl.constexpr,
                       BITS:tl.constexpr,BO:tl.constexpr,BK:tl.constexpr):
    pair=tl.program_id(1)
    token=pair//T;slot=pair%T
    expert=tl.load(Ids+token*RS+slot)
    rows=tl.program_id(0)*BO+tl.arange(0,BO)
    groups=tl.arange(0,BK//128)
    within=tl.arange(0,128)
    gate=tl.zeros((BO,BK//128),tl.float32);up=tl.zeros((BO,BK//128),tl.float32)
    for block in range(tl.cdiv(H,BK)):
        gi=block*(BK//128)+groups
        cols=gi[:,None]*128+within[None,:]
        x=tl.load(X+token*H+cols,cols<H,other=0).to(tl.float32)
        mask=(rows[:,None,None]<I)&(cols[None,:,:]<H)
        wr=expert*(2*I)+rows
        wg=_quant_values(W,wr[:,None,None],cols[None,:,:],mask,H,BITS)
        sg=tl.load(S+wr[:,None]*(H//128)+gi[None,:],(rows[:,None]<I)&(gi[None,:]<H//128),other=0).to(tl.float32)
        gate+=tl.sum(wg*x[None,:,:],2)*sg
        wu=_quant_values(W,(wr+I)[:,None,None],cols[None,:,:],mask,H,BITS)
        su=tl.load(S+(wr+I)[:,None]*(H//128)+gi[None,:],(rows[:,None]<I)&(gi[None,:]<H//128),other=0).to(tl.float32)
        up+=tl.sum(wu*x[None,:,:],2)*su
    g=tl.sum(gate,1).to(tl.bfloat16).to(tl.float32)
    u=tl.sum(up,1).to(tl.bfloat16).to(tl.float32)
    a=(g*tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
    tl.store(Z+pair*I+rows,a*u,rows<I)


@triton.jit
def _quant_down_vector(Z,W,S,Ids,R,Parts,H:tl.constexpr,I:tl.constexpr,T:tl.constexpr,
                       RS:tl.constexpr,WS:tl.constexpr,BITS:tl.constexpr,BO:tl.constexpr,BK:tl.constexpr):
    pair=tl.program_id(1)
    token=pair//T;slot=pair%T
    expert=tl.load(Ids+token*RS+slot)
    rows=tl.program_id(0)*BO+tl.arange(0,BO)
    groups=tl.arange(0,BK//128)
    within=tl.arange(0,128)
    accum=tl.zeros((BO,BK//128),tl.float32)
    for block in range(tl.cdiv(I,BK)):
        gi=block*(BK//128)+groups
        cols=gi[:,None]*128+within[None,:]
        z=tl.load(Z+pair*I+cols,cols<I,other=0).to(tl.float32)
        wr=expert*H+rows
        w=_quant_values(W,wr[:,None,None],cols[None,:,:],(rows[:,None,None]<H)&(cols[None,:,:]<I),I,BITS)
        scale=tl.load(S+wr[:,None]*(I//128)+gi[None,:],(rows[:,None]<H)&(gi[None,:]<I//128),other=0).to(tl.float32)
        accum+=tl.sum(w*z[None,:,:],2)*scale
    projected=tl.sum(accum,1).to(tl.bfloat16).to(tl.float32)
    weight=tl.load(R+token*WS+slot).to(tl.float32)
    tl.store(Parts+pair*H+rows,projected*weight,rows<H)


def execute_experts(hidden_states,top_k_index,top_k_weights,wg,wd,sg=None,sd=None,bits=0):
    n,h=hidden_states.shape
    t=top_k_index.shape[1]
    i=wg.shape[1]//2
    experts=wg.shape[0]
    assert 1<=n<=16 and 1<=t<=8
    assert hidden_states.dtype==top_k_weights.dtype==torch.bfloat16
    assert hidden_states.is_contiguous() and wg.is_contiguous() and wd.is_contiguous()
    z=torch.empty((n*t,i),device=hidden_states.device,dtype=hidden_states.dtype)
    parts=torch.empty((n*t,h),device=hidden_states.device,dtype=hidden_states.dtype)
    result=torch.empty_like(hidden_states)
    if bits:
        common=dict(H=h,I=i,T=t,RS=top_k_index.stride(0),BITS=bits,BO=4,BK=512)
        _quant_gate_vector[(triton.cdiv(i,4),n*t)](hidden_states,wg,sg,top_k_index,z,**common,num_warps=4)
        _quant_down_vector[(triton.cdiv(h,4),n*t)](z,wd,sd,top_k_index,top_k_weights,parts,
            WS=top_k_weights.stride(0),**common,num_warps=4)
    else:
        common=dict(N=n,H=h,I=i,T=t,RS=top_k_index.stride(0),BM=16,BK=64,RT=triton.next_power_of_2(t),BITS=0)
        _gate_up[(triton.cdiv(i,32),experts)](hidden_states,wg,wg,top_k_index,z,
            BN=32,**common,num_warps=4,num_stages=3)
        _down[(triton.cdiv(h,64),experts)](z,wd,wd,top_k_index,top_k_weights,parts,
            WS=top_k_weights.stride(0),BN=64,**common,num_warps=4,num_stages=3)
    _combine[(n,triton.cdiv(h,256))](parts,result,h,t,triton.next_power_of_2(t),256,num_warps=4)
    return result


def fused_experts(module,hidden_states,top_k_index,top_k_weights):
    # Full top-k verification and rescued layers ALWAYS use original BF16 weights.
    if hasattr(module,'draft_quant') and top_k_index.shape[1]<module.draft_full_topk:
        return execute_experts(hidden_states,top_k_index,top_k_weights,**module.draft_quant)
    return execute_experts(hidden_states,top_k_index,top_k_weights,module.gate_up_proj,module.down_proj)


def register():
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    ALL_EXPERTS_FUNCTIONS.register('local_fused',fused_experts)
