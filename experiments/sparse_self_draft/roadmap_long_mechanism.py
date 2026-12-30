"""R08: single-step FFN interventions with fixed-input future/KV controls."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from probe import DATASETS,Probe,branch_cache,dump,prefix_agreement
from roadmap_long_common import CAMPAIGN,metadata


def clone_cache(h,cache):return branch_cache(cache,cache.get_seq_length(),h.config)


@torch.inference_mode()
def future(h,cache,inputs):
    cache=clone_cache(h,cache);logits=[]
    for value in inputs:
        y,_,cache=h.step(torch.tensor([[value]],device='cuda'),cache)
        logits.append(y[0,-1].clone())
    return logits


def differences(actual,reference):
    return [dict(top1=int(a.argmax()),reference_top1=int(b.argmax()),top1_equal=bool(a.argmax()==b.argmax()),
        max_logit_difference=float((a.float()-b.float()).abs().max()),
        logit_l2=float((a.float()-b.float()).norm()),
        reference_margin=float(b.float().topk(2).values.diff().abs()),
        actual_margin=float(a.float().topk(2).values.diff().abs())) for a,b in zip(actual,reference)]


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True);torch.set_num_threads(4);torch.manual_seed(9303208)
    began=time.monotonic();shutil.copy2(__file__,args.out/Path(__file__).name)
    design=dict(layers=[6,18,29],channels=128,positions=[0,16],future_steps=4,
        methods=['activation_boundary','gradient_boundary','random','high_activation'],
        operation='Zero selected post-gating activations at one position only; every subsequent step is native target.',
        primary='Current top1 unchanged, future fixed-input prediction changes; stratify BF16 ties/margins. Restore KV to test mediation.',
        scope='Native q1 in all arms, no q1/qN comparison. Diagnostic interventions, not an online deployable mask selector.',
        expansion='Require effects outside BF16 ties and matched random controls, then test a future-aware selection in actual sparse rollout before speed/novelty claims.')
    dump(args.out/'design.json',design)
    data=json.loads((CAMPAIGN/'dataset.json').read_text());rows=[]
    for split,count in [('train',3),('validation',2)]:
        for domain in DATASETS:
            rows.extend([dict(r,campaign_split=split) for r in data[split] if r['dataset']==domain][:count])
    dump(args.out/'dataset.json',dict(contexts=rows))
    scores=torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']
    h=Probe('/data1/hf_models/Qwen3-8B')
    for handle in h.handles:handle.remove()
    h.handles=[];h.action='full';h.capture=False
    groups={}
    for layer in design['layers']:
        act=scores['activation'][layer].argsort(stable=True);grad=scores['decision_gradient'][layer].argsort(stable=True)
        gen=torch.Generator().manual_seed(9303208+layer)
        groups[layer]={'activation_boundary':act[3072:3200], 'gradient_boundary':grad[3072:3200],
                       'random':torch.randperm(12288,generator=gen)[:128], 'high_activation':act[-128:]}
    dump(args.out/'groups.json',{str(l):{n:v.tolist() for n,v in gs.items()} for l,gs in groups.items()})
    records=[];checked_restore=0;positions=0
    eos=h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    with (args.out/'interventions.jsonl').open('w') as stream:
        for ri,row in enumerate(rows):
            ids=h.ids(row['prompt']);_,_,cache=h.step(ids[:,:-1],None);inp=ids[:,-1:]
            for pos in range(max(design['positions'])+1):
                prefix=clone_cache(h,cache)
                ref,_,next_cache=h.step(inp,clone_cache(h,prefix));reference=ref[0,-1].clone()
                current=int(reference.argmax())
                if pos in design['positions']:
                    positions+=1;future_inputs=[];reference_future=[];fc=clone_cache(h,next_cache);value=current
                    for _ in range(design['future_steps']):
                        future_inputs.append(value);y,_,fc=h.step(torch.tensor([[value]],device='cuda'),fc)
                        reference_future.append(y[0,-1].clone());value=int(y[0,-1].argmax())
                    prefix_length=prefix.get_seq_length()
                    saved=[(l.keys.clone(),l.values.clone()) for l in prefix.layers] if positions==1 else None
                    for layer in design['layers']:
                        for name,indices in groups[layer].items():
                            mask=torch.ones(12288,device='cuda',dtype=torch.bfloat16);mask[indices.cuda()]=0
                            activation_energy=[]
                            def intervene(module,inputs):
                                x=inputs[0];activation_energy.append(float(x[...,indices.to(x.device)].float().square().sum()))
                                return (x*mask,)
                            handle=h.body.layers[layer].mlp.down_proj.register_forward_pre_hook(intervene)
                            y,_,perturbed=h.step(inp,clone_cache(h,prefix));handle.remove()
                            out=[y[0,-1].clone(),*future(h,perturbed,future_inputs)]
                            diff=differences(out,[reference,*reference_future])
                            same_current=diff[0]['top1_equal'];changed_future=any(not x['top1_equal'] for x in diff[1:])
                            kerr=verr=denom=0.
                            earlier_equal=True
                            for li,(a,b) in enumerate(zip(perturbed.layers,next_cache.layers)):
                                dk=(a.keys[...,-1,:].float()-b.keys[...,-1,:].float()).square().sum()
                                dv=(a.values[...,-1,:].float()-b.values[...,-1,:].float()).square().sum()
                                kerr+=float(dk);verr+=float(dv)
                                denom+=float(b.keys[...,-1,:].float().square().sum()+b.values[...,-1,:].float().square().sum())
                                if li<=layer:earlier_equal &= bool(dk==0 and dv==0)
                            assert earlier_equal,'FFN intervention unexpectedly changed same/earlier-layer KV'
                            record=dict(id=row['id'],dataset=row['dataset'],split=row['campaign_split'],position=pos,
                                layer=layer,method=name,group_activation_energy=activation_energy[0],
                                current_top1_equal=same_current,future_changed=changed_future,
                                current_untied=diff[0]['reference_margin']>0 and diff[0]['actual_margin']>0,
                                future_untied_flip=any(not d['top1_equal'] and d['reference_margin']>0 and d['actual_margin']>0 for d in diff[1:]),
                                native_continuation_prefix=prefix_agreement([d['top1'] for d in diff],[d['reference_top1'] for d in diff]),
                                kv_relative_l2=((kerr+verr)/max(denom,1e-12))**.5,
                                same_and_earlier_layer_kv_exact=earlier_equal,differences=diff)
                            if same_current and changed_future:
                                controls={}
                                for restore in ('both','keys','values'):
                                    mixed=clone_cache(h,perturbed)
                                    for a,b in zip(mixed.layers,next_cache.layers):
                                        if restore in ('both','keys'):a.keys=b.keys
                                        if restore in ('both','values'):a.values=b.values
                                    observed=future(h,mixed,future_inputs)
                                    controls[restore]=differences(observed,reference_future)
                                    if restore=='both':assert all(torch.equal(a,b) for a,b in zip(observed,reference_future))
                                record['restore_controls']=controls;checked_restore+=1
                            records.append(record);stream.write(json.dumps(record)+'\n');stream.flush()
                    if saved:
                        assert all(torch.equal(l.keys,k) and torch.equal(l.values,v) for l,(k,v) in zip(prefix.layers,saved))
                cache=next_cache;inp=torch.tensor([[current]],device='cuda')
                if current in eos:break
            print('CONTEXTS',ri+1,len(rows),'positions',positions,'trials',len(records),'mediated_cases',checked_restore,flush=True)
    summary={}
    for split in ('train','validation'):
        summary[split]={}
        for name in design['methods']:
            rs=[r for r in records if r['split']==split and r['method']==name]
            eligible=[r for r in rs if r['current_top1_equal']]
            summary[split][name]=dict(trials=len(rs),current_unchanged=len(eligible),
                future_flip=sum(r['future_changed'] for r in eligible),
                untied_future_flip=sum(r['future_untied_flip'] for r in eligible),
                current_and_future_untied_flip=sum(r['future_untied_flip'] and r['current_untied'] for r in eligible),
                mean_kv_relative_l2=float(np.mean([r['kv_relative_l2'] for r in rs])))
    dump(args.out/'summary.json',summary)
    dump(args.out/'completion.json',dict(status='complete',positions=positions,trials=len(records),
        restored_cases=checked_restore,seconds=time.monotonic()-began,metadata=metadata(),
        note='All retained; token interventions within a prompt are dependent. Presence of mediated cases does not establish a better neuron ranking or deployment gain.'))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
