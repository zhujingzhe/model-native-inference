"""R13/R14/R15/R17/R18 measured component bounds; no oracle deployment claim."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from decode_attention import attention
from draft_head_probe import graph_time
from probe import dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,metadata,setup_dense
from roadmap_long_cost import micro


def measured(fn,rounds=20):
    values=[graph_time(fn,rounds) for _ in range(3)]
    return dict(trials_ms=values,median_ms=float(np.median(values)))


def save_inputs(storage,key):
    def hook(module,args,kwargs):
        args=list(args);kwargs=dict(kwargs)
        if args:args[0]=args[0].clone()
        elif 'hidden_states' in kwargs:kwargs['hidden_states']=kwargs['hidden_states'].clone()
        storage[key]=(args,kwargs)
    return hook


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True);started=time.monotonic()
    shutil.copy2(__file__,args.out/Path(__file__).name)
    dump(args.out/'design.json',dict(context_lengths=['native_short',512,2048,8192],q=[1,3],
        precise_prefix_layers=[0,4,8],scope='CUDA graph component timings and optimistic bounds. Repeated input text controls tensor length only, not long-context task quality.',
        r15_bound='Tprefix_verify_q3 - Tprefix_exact_q1 - 2*(Tprefix_exact_q1-Tprefix_draft_q1), excluding all save/reassembly overhead',
        r14_gate='Only develop a sparse draft attention candidate if measured attention-core cost permits at least 2% lower whole-round time.',
        r17_note='Current cache shared in place; no hypothetical full cache copy is charged to the baseline.'))
    h,sizes=setup_dense();data=json.loads((CAMPAIGN/'dataset.json').read_text())
    seed=h.ids(data['validation'][0]['prompt']);lengths=[seed.shape[1],512,2048,8192]
    results=[]
    for length in lengths:
        capacity=((length+74+127)//128)*128
        ids=seed.repeat(1,(length+seed.shape[1]-1)//seed.shape[1])[:,:length].contiguous()
        runner=CampaignRunner(h,.75,5,[2,8],max_cache=capacity);runner.capture('w75',1)
        total={str(q):micro(runner,ids,'full',q) for q in (1,3)}
        total['draft']=micro(runner,ids,'w75',1)
        cache_bytes=sum(t.numel()*t.element_size() for layer in runner.cache.layers for t in (layer.keys,layer.values))
        entry=dict(length=length,capacity=capacity,total=total,kv_bytes=cache_bytes,
                   kv_new_token_bytes=cache_bytes//capacity,shared_target_and_draft=True)
        numerical=[]
        for q in (1,3):
            query=torch.randn(1,q,32,128,device='cuda',dtype=torch.bfloat16)
            k=torch.randn(1,8,capacity,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
            start=torch.tensor(length-q,device='cuda',dtype=torch.long)
            got=attention(query,k,v,start,128**-.5)
            mask=torch.arange(capacity,device='cuda')[None,:]<=(start+torch.arange(q,device='cuda'))[:,None]
            ref=F.scaled_dot_product_attention(query.transpose(1,2),k,v,attn_mask=mask[None,None],enable_gqa=True).transpose(1,2)
            error=float((got.float()-ref.float()).abs().max());relative=float((got.float()-ref.float()).norm()/ref.float().norm())
            assert error<.02 and relative<.03,(length,q,error,relative)
            numerical.append(dict(q=q,max_abs=error,relative_l2=relative))
        entry['attention_numerics']=numerical
        core={}
        for q in (1,3):
            queries=[torch.randn(1,q,32,128,device='cuda',dtype=torch.bfloat16) for _ in h.body.layers]
            start=torch.tensor(length,device='cuda',dtype=torch.long)
            def call():return [attention(query,layer.keys,layer.values,start,128**-.5) for query,layer in zip(queries,runner.cache.layers)]
            core[str(q)]=measured(call)
        entry['attention_core_all_layers']=core
        if length==lengths[0]:
            components={};prefix_times={};prefix_hidden={}
            for q in (1,3):
                runner.prefill(ids);parts=[runner.token.clone()]
                for _ in range(q-1):parts.append(runner.replay('full',1).clone())
                runner.inputs[q].copy_(torch.cat(parts,1));runner.start.fill_(length)
                inputs={};handles=[]
                for li,layer in enumerate(h.body.layers):
                    for name,module in [('layer',layer),('mlp',layer.mlp),('attention',layer.self_attn)]:
                        handles.append(module.register_forward_pre_hook(save_inputs(inputs,(li,name)),with_kwargs=True))
                handles.append(h.model.lm_head.register_forward_pre_hook(save_inputs(inputs,('head',q)),with_kwargs=True))
                runner.forward('full',q)
                for handle in handles:handle.remove()
                for name in ('mlp','attention'):
                    def call(name=name):
                        h.action='full';outputs=[]
                        for li,layer in enumerate(h.body.layers):
                            if name=='attention':runner.cache.layers[li].cumulative_length.fill_(length)
                            a,kw=inputs[li,name];module=layer.mlp if name=='mlp' else layer.self_attn
                            outputs.append(module(*a,**kw))
                        return outputs
                    components[f'{name}_q{q}']=measured(call)
                a,kw=inputs['head',q]
                h.action='full';components[f'head_q{q}']=measured(lambda:h.model.lm_head(*a,**kw))
                if q==1:
                    h.action='w75';components['draft_head']=measured(lambda:h.model.lm_head(*a,**kw))
                for b in (4,8):
                    for action in (('full','w75') if q==1 else ('full',)):
                        def call(b=b,action=action):
                            h.action=action
                            a,kw=inputs[0,'layer'];x=a[0] if a else kw['hidden_states']
                            for li in range(b):
                                runner.cache.layers[li].cumulative_length.fill_(length)
                                _,kw=inputs[li,'layer'];kw={k:v for k,v in kw.items() if k!='hidden_states'}
                                x=h.body.layers[li](x,**kw)
                            return x
                        value=call()
                        if action=='full':prefix_hidden[b,q]=value[:,0].clone()
                        prefix_times[f'b{b}_{action}_q{q}']=measured(call)
            bounds={}
            for b in (4,8):
                t=lambda a,q:prefix_times[f'b{b}_{a}_q{q}']['median_ms']
                bounds[str(b)]=dict(ideal_ms_saved_per_K2_round=t('full',3)-t('full',1)-2*(t('full',1)-t('w75',1)),
                    first_position_q1_q3_bitwise_equal=torch.equal(prefix_hidden[b,1],prefix_hidden[b,3]),
                    first_position_max_hidden_abs=float((prefix_hidden[b,1].float()-prefix_hidden[b,3].float()).abs().max()))
            entry.update(components=components,prefix_times=prefix_times,r15_optimistic_bounds=bounds)
            entry['r13_free_head_round_fraction']=2*components['draft_head']['median_ms']/(2*total['draft']['median_ms']+total['3']['median_ms'])
        entry['r14_free_draft_attention_round_fraction']=2*core['1']['median_ms']/(2*total['draft']['median_ms']+total['3']['median_ms'])
        results.append(entry);dump(args.out/'measurements.json',results)
        print('COMPONENTS',length,json.dumps({k:v for k,v in entry.items() if k not in ('components','prefix_times')}),flush=True)
        del runner;gc.collect();torch.cuda.empty_cache()
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-started,metadata=metadata(),**sizes))


if __name__=='__main__':main()
