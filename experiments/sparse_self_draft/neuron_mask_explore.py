"""Same-cost static neuron selection; no new quantization or target optimization."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import time
import types

import numpy as np
import torch

from dense_width_explore import paired_run, summaries
from decode_attention import install_attention
from draft_head_probe import install_draft_head
from expert_kernels import execute_experts
from probe import DATASETS, Probe, dump
from quant_draft import pack
from runtime_followup import GraphRunner
from runtime_kernels import install_norms


def rank_channels(scores, counts, block=False):
    """CPU deterministic selection; runtime matrices always densely prepacked."""
    assert tuple(scores.shape) == (36, 12288) and len(counts) == 36
    result=[]
    for li,count in enumerate(counts):
        assert 0 < count <= 12288 and count % 128 == 0
        if block:
            assert count % 256 == 0
            blocks=torch.argsort(scores[li].reshape(48,256).mean(-1),stable=True)[-count//256:]
            ids=(blocks[:,None]*256+torch.arange(256)[None,:]).flatten().sort().values
        else:
            ids=torch.argsort(scores[li],stable=True)[-count:].sort().values
        result.append(ids.long())
    return result


def make_candidates(scores):
    counts=[9216]*30+[12288]*6
    prior=json.loads(Path('results/dense_width_refinement/frozen_policy.json').read_text())['chosen']
    incumbent=[torch.tensor([256*b+c for b in row for c in range(256)],dtype=torch.long) for row in prior['blocks']]
    plans=[dict(name='incumbent',method='existing_frozen_256_block_mask',counts=counts,channels=incumbent)]
    for name,key,block in [
        ('block_activation75','activation',True),
        ('channel_activation75','activation',False),
        ('channel_weighted75','weighted',False),
        ('channel_rms75','rms_contribution',False),
        ('channel_gradient75','decision_gradient',False),
    ]:
        plans.append(dict(name=name,method=key,block=block,counts=counts,
                          channels=rank_channels(scores[key],counts,block)))
    for seed in (1701,1702,1703):
        random_scores=torch.rand(36,12288,generator=torch.Generator().manual_seed(seed))
        plans.append(dict(name=f'random75_{seed}',method='random',seed=seed,counts=counts,
                          channels=rank_channels(random_scores,counts)))
    for key in ('activation','decision_gradient'):
        smaller=[7680]*30+[12288]*6
        plans.append(dict(name=f'channel_{key}625',method=key,counts=smaller,
                          channels=rank_channels(scores[key],smaller)))
    return plans


def public_plan(plan):
    return {k:v for k,v in plan.items() if k!='channels'}


def matched_controls(scores,chosen):
    """Predeclared same-width controls, determined without inspecting test data."""
    counts=chosen['counts']
    return [dict(name=name,method=key,block=block,counts=counts,
                 channels=rank_channels(scores[key],counts,block))
            for name,key,block in [('control_block','activation',True),
                ('control_activation','activation',False),('control_weighted','weighted',False)]]


def same_channels(left,right):
    return all(torch.equal(a,b) for a,b in zip(left['channels'],right['channels']))


@torch.inference_mode()
def install_channels(h,plan):
    if not hasattr(h,'neuron_bank'):
        h.neuron_bank={}
        for li,layer in enumerate(h.body.layers):
            m=layer.mlp
            native=types.MethodType(type(m).forward,m)
            ids=torch.zeros(1,1,device='cuda',dtype=torch.long)
            weights=torch.ones(1,1,device='cuda',dtype=torch.bfloat16)
            def forward(module,x,_li=li,_native=native,_ids=ids,_weights=weights):
                if h.action=='full':
                    return _native(x)
                assert x.numel()==x.shape[-1]
                return execute_experts(x.reshape(1,-1),_ids,_weights,
                    **h.neuron_bank[h.action][_li]).reshape_as(x)
            m.forward=types.MethodType(forward,m)
    assert len(plan['channels'])==h.n
    packed=[];size=0
    for li,layer in enumerate(h.body.layers):
        ids=plan['channels'][li].to(device='cuda',dtype=torch.long)
        assert len(ids)==plan['counts'][li] and len(ids)%128==0
        assert len(torch.unique(ids))==len(ids) and int(ids.min())>=0 and int(ids.max())<12288
        m=layer.mlp
        gate_up=torch.cat([m.gate_proj.weight[ids],m.up_proj.weight[ids]],0)[None].contiguous()
        down=m.down_proj.weight[:,ids][None].contiguous()
        item=pack(gate_up,down,8)
        size+=sum(t.numel()*t.element_size() for t in item.values() if isinstance(t,torch.Tensor))
        packed.append(item)
    h.neuron_bank[plan['name']]=packed
    return size


def release(h,runner,name):
    runner.graphs.pop((name,1),None);runner.outputs.pop((name,1),None)
    h.neuron_bank.pop(name)
    gc.collect()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scores',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--dataset',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(129)
    started=time.monotonic()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip())
    if args.frozen:
        freeze=json.loads(args.frozen.read_text())
        saved=torch.load(args.frozen.parent/'frozen_masks.pt',map_location='cpu',weights_only=True)
        plans=[saved['incumbent'],saved['chosen']]
        data=json.loads(args.dataset.read_text())
        score_data=torch.load(args.scores/'scores.pt',map_location='cpu',weights_only=True)
        controls=matched_controls(score_data['global_scores'],plans[1])
        dump(args.out/'matched_controls.json',[public_plan(p) for p in controls])
        torch.save(controls,args.out/'matched_control_masks.pt')
    else:
        score_data=torch.load(args.scores/'scores.pt',map_location='cpu',weights_only=True)
        plans=make_candidates(score_data['global_scores'])
        data=json.loads((args.scores/'dataset.json').read_text())
        torch.save(plans,args.out/'candidate_masks.pt')
        dump(args.out/'declared_candidates.json',[public_plan(p) for p in plans])
    dump(args.out/'dataset.json',data)
    h=Probe('/data1/hf_models/Qwen3-8B')
    for handle in h.handles:handle.remove()
    h.handles=[]
    install_norms(h);install_attention(h)
    head_bytes=install_draft_head(h)
    incumbent=plans[0]
    size=install_channels(h,incumbent)
    h.neuron_bank['base']=h.neuron_bank['incumbent'];h.neuron_bank[5]=h.neuron_bank['incumbent']
    runner=GraphRunner(h,.75,5,[2])
    runner.graphs['incumbent',1]=runner.graphs['base',1]
    runner.outputs['incumbent',1]=runner.outputs['base',1]
    dump(args.out/'metadata.json',dict(model='/data1/hf_models/Qwen3-8B',code_revision=revision,code_dirty=dirty,
        scores_source=str(args.scores),frozen_source=str(args.frozen),k=2,tokens=64,ignore_eos=True,
        target='unchanged BF16',draft_ffn='W8 group128',draft_head='W8 same for every draft candidate',
        incumbent_ffn_bytes=size,head_bytes=head_bytes,online_neuron_selection=False))
    check_ids=h.ids(data['validation'][0]['prompt'])
    reference=runner.generate(check_ids,64)['tokens']
    assert reference==runner.generate(check_ids,64,eager=True)['tokens']
    if not args.frozen:
        scout=[r for d in DATASETS for r in [x for x in data['validation'] if x['dataset']==d][:2]]
        screen=[]
        for plan in plans:
            if plan['name']!='incumbent':
                size=install_channels(h,plan);runner.capture(plan['name'],1)
            assert reference==runner.generate(check_ids,64)['tokens']
            records=paired_run(h,runner,scout,plan)
            result=dict(policy=public_plan(plan),ffn_bytes=size,summary=summaries(records),records=records)
            screen.append(result);dump(args.out/'screen.json',screen)
            print('SCREEN '+plan['name']+' '+json.dumps(result['summary']['overall']),flush=True)
            if plan['name']!='incumbent':release(h,runner,plan['name'])
        top=sorted(screen,key=lambda r:r['summary']['overall']['speedup'],reverse=True)[:2]
        names={'incumbent','channel_activation75',*[r['policy']['name'] for r in top]}
        validation=[]
        for plan in [p for p in plans if p['name'] in names]:
            if plan['name']!='incumbent':
                install_channels(h,plan);runner.capture(plan['name'],1)
            records=paired_run(h,runner,data['validation'],plan,repeats=3)
            result=dict(policy=public_plan(plan),summary=summaries(records),records=records)
            validation.append(result);dump(args.out/'validation.json',validation)
            print('VALIDATION '+plan['name']+' '+json.dumps(result['summary']['overall']),flush=True)
            if plan['name']!='incumbent':release(h,runner,plan['name'])
        winner=max(validation,key=lambda r:r['summary']['overall']['speedup'])
        chosen=next(p for p in plans if p['name']==winner['policy']['name'])
        torch.save(dict(incumbent=incumbent,chosen=chosen),args.out/'frozen_masks.pt')
        dump(args.out/'frozen_policy.json',dict(chosen=public_plan(chosen),incumbent=public_plan(incumbent),
             chosen_validation=winner['summary'],selection='Validation only: same K2/W8/head and target; masks prepacked offline',
             candidates=[public_plan(p) for p in plans]))
        print('FROZEN '+chosen['name'],flush=True)
    else:
        chosen=plans[1]
        if chosen['name']!='incumbent':install_channels(h,chosen);runner.capture(chosen['name'],1)
        assert reference==runner.generate(check_ids,64)['tokens']
        dump(args.out/'frozen_policy.json',freeze)
        unique_plans=[incumbent,chosen]
        methods=[('baseline','full'),('incumbent','incumbent'),('result',chosen['name'])]
        aliases={}
        for control in controls:
            identical=next((p for p in unique_plans if same_channels(control,p)),None)
            if identical:
                aliases[control['name']]=next(label for label,action in methods if action==identical['name'])
            else:
                install_channels(h,control);runner.capture(control['name'],1)
                unique_plans.append(control);methods.append((control['name'],control['name']))
        dump(args.out/'control_aliases.json',aliases)
        records=[]
        with (args.out/'test.jsonl').open('w') as stream:
            for i,row in enumerate(data['test']):
                ids=h.ids(row['prompt'])
                for _,action in methods:runner.generate(ids,64,action=action,k=0 if action=='full' else 2)
                for repeat in range(3):
                    outputs={};offset=(i+repeat)%len(methods)
                    for label,action in methods[offset:]+methods[:offset]:
                        outputs[label]=runner.generate(ids,64,action=action,k=0 if action=='full' else 2)
                    for label,source in aliases.items():outputs[label]=outputs[source]
                    record=dict(id=row['id'],dataset=row['dataset'],repeat=repeat,**outputs)
                    records.append(record);stream.write(json.dumps(record)+'\n');stream.flush()
                print(f'test {i+1}/{len(data["test"])}',flush=True)
        result=dict(chosen=summaries(records),incumbent=summaries(records,'incumbent'),
            chosen_vs_incumbent=summaries([dict(r,baseline=r['incumbent']) for r in records]))
        for control in controls:
            name=control['name']
            result[name]=summaries(records,name)
            result['chosen_vs_'+name]=summaries([dict(r,baseline=r[name]) for r in records])
        dump(args.out/'summary.json',result)
        print('TEST SUMMARY '+json.dumps({k:v['overall'] for k,v in result.items()}),flush=True)
        profiles=[]
        for d in DATASETS:
            row=next(r for r in data['validation'] if r['dataset']==d)
            for label,action in [('incumbent','incumbent'),('chosen',chosen['name'])]:
                profiles.append(dict(dataset=d,id=row['id'],method=label,
                    result=runner.generate(h.ids(row['prompt']),64,action=action,k=2,profile=True)))
        dump(args.out/'stage_profiles.json',profiles)
    dump(args.out/'completion.json',dict(status='complete',mode='test' if args.frozen else 'validation',
        seconds=time.monotonic()-started,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=='__main__':main()
