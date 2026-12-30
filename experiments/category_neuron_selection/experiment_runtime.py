"""Shared graph runtime; all methods share attention/head optimization and prefill."""
import time
import torch
from common import MODEL
from probe import Probe
from runtime_kernels import install_norms
from decode_attention import install_attention
from draft_head_probe import install_draft_head
from framework_followup_attention import install_attention_w8
from neuron_mask_explore import install_channels, release
from roadmap_long_common import CampaignRunner


@torch.inference_mode()
def setup(plans,max_cache=1024):
    torch.set_num_threads(4);torch.manual_seed(100141)
    h=Probe(MODEL)
    for handle in h.handles:handle.remove()
    h.handles=[]
    install_norms(h);install_attention(h)
    head=install_draft_head(h);attention=install_attention_w8(h)
    full=plans['100:fullw8'];packed=install_channels(h,full)
    h.neuron_bank['base']=h.neuron_bank[full['name']];h.neuron_bank[5]=h.neuron_bank[full['name']]
    runner=CampaignRunner(h,1.,5,[4,8],max_cache=max_cache)
    runner.graphs[full['name'],1]=runner.graphs['base',1]
    runner.outputs[full['name'],1]=runner.outputs['base',1]
    return h,runner,dict(head_bytes=head,attention_bytes=attention,full_ffn_bytes=packed)


def trim_eos(tokens,eos):
    for i,t in enumerate(tokens):
        if t in eos:return tokens[:i+1],True
    return tokens,False


@torch.inference_mode()
def direct(runner,ids,action,n=64,natural=False):
    assert ids.shape[1]+n+9<=runner.max_cache
    torch.cuda.synchronize();start=time.perf_counter();runner.prefill(ids)
    torch.cuda.synchronize();p_ms=(time.perf_counter()-start)*1000
    start=time.perf_counter()
    if natural:
        eos=runner.h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
        generated=[int(runner.token.item())]
        while len(generated)<n and generated[-1] not in eos:
            runner.replay(action,1);generated.append(int(runner.token.item()))
        ended=generated[-1] in eos
    else:
        assert n<=runner.history.shape[1]
        runner.history[:,:1].copy_(runner.token)
        for i in range(1,n):
            runner.replay(action,1);runner.history[:,i:i+1].copy_(runner.token)
        torch.cuda.synchronize();d_ms=(time.perf_counter()-start)*1000
        generated=runner.history[0,:n].tolist();ended=False
    if natural:
        torch.cuda.synchronize();d_ms=(time.perf_counter()-start)*1000
    return dict(tokens=generated,prefill_ms=p_ms,decode_ms=d_ms,d_tokens=len(generated)-1,
                eos=ended,truncated=natural and not ended)


def add_plan(h,runner,plan):
    size=install_channels(h,plan);runner.capture(plan['name'],1)
    return size


def remove_plan(h,runner,name):
    release(h,runner,name)
