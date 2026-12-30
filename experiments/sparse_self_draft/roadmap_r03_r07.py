"""Predeclared mean-compensation and two-position scheduling experiments."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import numpy as np
import torch

from decode_attention import install_attention
from draft_head_probe import install_draft_head
from expert_kernels import execute_experts
from neuron_mask_explore import install_channels, public_plan
from probe import DATASETS, Probe, dump
from roadmap_affine import ScheduledRunner, install_affine
from roadmap_r00 import clear_future, same_prefix, snapshot
from roadmap_r02 import plan
from runtime_analyze import paired_summary
from runtime_kernels import install_norms


@torch.inference_mode()
def calibrate(h, plans, rows, out):
    """Native trajectories, same 24 prompts/eight positions as frozen rank scores."""
    began=time.monotonic()
    for handle in h.handles:handle.remove()
    h.handles=[];h.action='full';h.capture=False
    enabled=[False];count=[0];handles=[]
    a_sum=torch.zeros((36,12288),device='cuda',dtype=torch.float32)
    residual={name:torch.zeros((36,4096),device='cuda',dtype=torch.float32) for name in ('w625','w75')}
    stats={name:torch.zeros((36,4),device='cuda',dtype=torch.float64) for name in residual}
    ids=torch.zeros((1,1),device='cuda',dtype=torch.long)
    weights=torch.ones((1,1),device='cuda',dtype=torch.bfloat16)
    for li,layer in enumerate(h.body.layers):
        def activation(module,inputs,_li=li):
            if enabled[0]:a_sum[_li].add_(inputs[0][0,-1].float())
        def output(module,inputs,y,_li=li):
            if not enabled[0]:return
            x=inputs[0][0,-1:].contiguous();target=y[0,-1].float()
            for name in residual:
                pred=execute_experts(x,ids,weights,**h.neuron_bank[name][_li])[0].float()
                diff=pred-target
                residual[name][_li].add_(diff)
                stats[name][_li].add_(torch.stack((diff.square().sum(),pred.square().sum(),
                                                 (pred*target).sum(),target.square().sum())).double())
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(activation))
        handles.append(layer.mlp.register_forward_hook(output))
    eos=h.model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    trace=[]
    for row in rows:
        inputs=h.ids(row['prompt'])
        enabled[0]=False
        _,_,cache=h.step(inputs[:,:-1],None)
        token=inputs[:,-1:];generated=[]
        for _ in range(8):
            enabled[0]=True
            logits,_,cache=h.step(token,cache)
            enabled[0]=False;count[0]+=1
            value=int(logits[0,-1].argmax());generated.append(value)
            token=torch.tensor([[value]],device='cuda')
            if value in eos:break
        trace.append(dict(id=row['id'],tokens=generated,positions=len(generated)))
        print('CALIBRATION',len(trace),len(rows),flush=True)
    for handle in handles:handle.remove()
    assert count[0]==192, f'Calibration differs from frozen score coverage: {count[0]}'
    mean=a_sum/count[0]
    fitted={};diagnostics=[]
    by_name={p['name']:p for p in plans}
    for name in residual:
        bias=torch.zeros((36,4096),device='cuda',dtype=torch.float32)
        scale=torch.ones(36,device='cuda',dtype=torch.float32)
        for li,layer in enumerate(h.body.layers):
            if li<30:
                removed=torch.ones(12288,device='cuda',dtype=torch.bool)
                removed[by_name[name]['channels'][li].cuda()]=False
                bias[li]=layer.mlp.down_proj.weight[:,removed].float()@mean[li,removed]
                scale[li]=(stats[name][li,2]/stats[name][li,1].clamp_min(1e-12)).float()
            s=stats[name][li];b=bias[li]
            corrected=s[0]+2*(b*residual[name][li]).sum()+count[0]*b.square().sum()
            scaled=scale[li].double().square()*s[1]-2*scale[li].double()*s[2]+s[3]
            diagnostics.append(dict(width=name,layer=li,bias_l2=float(b.norm()),scale=float(scale[li]),
                uncorrected_relative_mse=float(s[0]/s[3]),bias_relative_mse=float(corrected/s[3]),
                scale_relative_mse=float(scaled/s[3]),
                note='native single-position inputs; affine errors before final BF16 store rounding'))
        fitted[name]=dict(bias=bias.cpu(),scale=scale.cpu(),positions=count[0])
    torch.save(fitted,out/'coefficients.pt')
    torch.save(mean.cpu(),out/'signed_activation_mean.pt')
    dump(out/'calibration_trace.json',trace)
    dump(out/'calibration_diagnostics.json',diagnostics)
    dump(out/'calibration_metadata.json',dict(seconds=time.monotonic()-began,prompts=len(rows),positions=count[0],
        trajectory='native BF16 target / SDPA; same source prompts and first eight positions as neuron_calibration',
        fitting='signed removed-channel mean; scalar least squares for W8 output; no validation labels'))
    return fitted


def methods():
    return {
        'ar':dict(action='full',k=0),
        'uniform75':dict(action='w75',k=2),
        'r02':dict(action='r02',k=2),
        'bare625':dict(action='w625',k=2),
        'bare875':dict(action='w875',k=2),
        'bare6354':dict(action='w6354',k=2),
        'bias625':dict(action='bias625',k=2),
        'scale625':dict(action='scale625',k=2),
        'bias75':dict(action='bias75',k=2),
        'high_low':dict(action=('w875','w625'),k=2),
        'low_high':dict(action=('w625','w875'),k=2),
        'k1_75':dict(action='w75',k=1),
    }


def acceptance(outputs,k):
    if k==0:return None
    rounds=sum(r['rounds'] for r in outputs);accepted=sum(r['accepted'] for r in outputs)
    bonus=sum(r['bonus'] for r in outputs)
    first=accepted-bonus if k==2 else accepted
    assert 0<=bonus<=first<=rounds
    return dict(rounds=rounds,attempted=rounds*k,accepted=accepted,bonus=bonus,
        first_reject=rounds-first,second_reject=first-bonus if k==2 else None,
        a1=first/rounds,conditional_a2=bonus/first if k==2 and first else None,
        mean_committed=1+accepted/rounds,tail=sum(r['tail'] for r in outputs))


def summarize(records,definitions):
    grouped=defaultdict(list)
    for r in records:grouped[r['id']].append(r)
    result={}
    for method,cfg in definitions.items():
        entry=dict(acceptance=acceptance([r['outputs'][method] for r in records],cfg['k']))
        comparisons=list(dict.fromkeys(['uniform75','r02','ar',
                            'bare625' if method in ('bias625','scale625') else 'uniform75']))
        for ref in comparisons:
            if ref not in definitions:continue
            rows=[]
            for key,rs in grouped.items():
                a=[r['outputs'][ref] for r in rs];b=[r['outputs'][method] for r in rs]
                rows.append(dict(id=key,dataset=rs[0]['dataset'],d_tokens=63,
                    baseline_ms=float(np.median([x['decode_ms'] for x in a])),
                    spec_ms=float(np.median([x['decode_ms'] for x in b])),
                    equal=all(x['tokens']==y['tokens'] for x,y in zip(a,b)),
                    baseline_repeat_stable=all(x['tokens']==a[0]['tokens'] for x in a),
                    spec_repeat_stable=all(x['tokens']==b[0]['tokens'] for x in b)))
            entry['vs_'+ref]=paired_summary(rows)
            if ref=='uniform75':
                entry['per_prompt']=rows
                entry['by_dataset']={d:paired_summary([r for r in rows if r['dataset']==d]) for d in DATASETS}
        result[method]=entry
    return result


@torch.inference_mode()
def evaluate(h,runner,rows,definitions,repeats,out,phase):
    records=[];names=list(definitions)
    with (out/f'{phase}.jsonl').open('w') as stream:
        for i,row in enumerate(rows):
            ids=h.ids(row['prompt'])
            order=names.copy();random.Random(9300307+i).shuffle(order)
            for name in order:runner.generate(ids,64,**definitions[name])
            for repeat in range(repeats):
                offset=(i+5*repeat)%len(order)
                outputs={}
                for name in order[offset:]+order[:offset]:
                    outputs[name]=runner.generate(ids,64,**definitions[name])
                    value=outputs[name]
                    assert len(value['tokens'])==64 and value['d_tokens']==63
                    if value['rounds']:
                        assert value['accepted']+value['rounds']+value['tail']==63
                        assert value['bonus']+value['rejected']==value['rounds']
                record=dict(id=row['id'],dataset=row['dataset'],repeat=repeat,outputs=outputs)
                records.append(record);stream.write(json.dumps(record)+'\n');stream.flush()
            print(phase.upper(),i+1,len(rows),flush=True)
    summary=summarize(records,definitions);dump(out/f'{phase}_summary.json',summary)
    for method,row in summary.items():
        print('SUMMARY',phase,method,json.dumps(row['vs_uniform75']),flush=True)
    return summary


@torch.inference_mode()
def draft_cost(runner,ids,action,k):
    runner.prefill(ids);prefix=ids.shape[1];seed=runner.token.clone()
    def call():
        runner.draft_position=0;runner.start.fill_(prefix);runner.token.copy_(seed)
        for _ in range(k):runner.replay(action,1)
    for _ in range(5):call()
    values=[]
    for _ in range(3):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):call()
        b.record();b.synchronize();values.append(a.elapsed_time(b)/20)
    return dict(median_ms=float(np.median(values)),trials_ms=values,k=k,
                note='actual sequential draft blocks; GPU events include input/cursor reset kernels')


@torch.inference_mode()
def plumbing(h,runner,ids,reference):
    ar=runner.generate(ids,64)
    assert ar['tokens']==reference,'Installing draft-only features changed target tokens'
    baseline=runner.generate(ids,64,action='w75',k=2)
    repeated=runner.generate(ids,64,action=('w75','w75'),k=2)
    assert baseline['tokens']==repeated['tokens']
    assert all(baseline[key]==repeated[key] for key in ('rounds','accepted','bonus','tail'))
    checks=[]
    for action in [('w875','w625'),('w625','w875'),'bias625','bias75']:
        runner.prefill(ids);prefix=ids.shape[1]
        original=snapshot(runner,prefix);block=[runner.token.clone()]
        for _ in range(2):block.append(runner.replay(action,1).clone())
        runner.inputs[3].copy_(torch.cat(block,1));runner.start.fill_(prefix)
        # Capture logits for a single eager verifier call; main timings use graphs.
        logits=[]
        handle=h.model.lm_head.register_forward_hook(lambda m,a,y:logits.append(y.clone()))
        runner.forward('full',3)
        intact=same_prefix(runner,original,prefix)
        clear_future(runner,prefix);runner.start.fill_(prefix)
        runner.forward('full',3);handle.remove()
        clean=torch.equal(logits[0],logits[1])
        assert intact and clean
        checks.append(dict(action=action,committed_prefix_exact=intact,cleared_future_logits_exact=clean))
    return dict(target_tokens_unchanged=True,uniform_schedule_tokens_and_counts_exact=True,state_checks=checks)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--frozen',type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    for file in [Path(__file__).name,'roadmap_affine.py','test_roadmap_affine.py','R03_R07_PROTOCOL.md']:
        shutil.copy2(file,args.out/('PROTOCOL.md' if file.endswith('PROTOCOL.md') else file))
    torch.set_num_threads(4);torch.manual_seed(9300307);began=time.monotonic()
    train=json.loads(Path('results/neuron_calibration/dataset.json').read_text())['train']
    data=json.loads(Path('results/r02_budget_20260930/dataset.json').read_text())
    train_keys={(r['dataset'],str(r['source_id'])) for r in train}
    val_keys={(r['dataset'],str(r['source_id'])) for r in data['validation']}
    assert not train_keys&val_keys
    assert not {' '.join(r['prompt'].split()).casefold() for r in train}&{' '.join(r['prompt'].split()).casefold() for r in data['validation']}
    dump(args.out/'dataset.json',dict(train=train,validation=data['validation']))
    scores=torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']['activation']
    if args.frozen:
        plans=torch.load(args.frozen/'plans.pt',map_location='cpu',weights_only=True)
    else:
        plans=[plan(name,[width]*5,scores) for name,width in [('w625',7680),('w75',9216),('w875',10752),('w6354',7808)]]
        prior=torch.load('results/r02_budget_20260930/chosen.pt',map_location='cpu',weights_only=True)
        plans.append(dict(prior,name='r02'))
    torch.save(plans,args.out/'plans.pt');dump(args.out/'declared_plans.json',[public_plan(p) for p in plans])
    h=Probe('/data1/hf_models/Qwen3-8B');sizes={}
    for p in plans:sizes[p['name']]=install_channels(h,p)
    if args.frozen:
        coefficients=torch.load(args.frozen/'coefficients.pt',map_location='cpu',weights_only=True)
        torch.save(coefficients,args.out/'coefficients.pt')
    else:coefficients=calibrate(h,plans,train,args.out)
    install_norms(h);install_attention(h);head_bytes=install_draft_head(h)
    h.neuron_bank['base']=h.neuron_bank['w75'];h.neuron_bank[5]=h.neuron_bank['w75']
    runner=ScheduledRunner(h,.75,5,[1,2])
    check_ids=h.ids(data['validation'][0]['prompt'])
    reference=runner.generate(check_ids,64)['tokens']
    install_affine(h)
    for action,source,key in [('bias625','w625','bias'),('scale625','w625','scale'),('bias75','w75','bias')]:
        h.neuron_bank[action]=h.neuron_bank[source]
        value=coefficients[source][key].cuda()
        h.affine_bank[action]=(value,None) if key=='bias' else (None,value)
    for action in ['w625','w75','w875','w6354','r02','bias625','scale625','bias75']:
        runner.capture(action,1)
    dump(args.out/'checks.json',plumbing(h,runner,check_ids,reference))
    definitions=methods()
    if args.frozen:
        policy=json.loads((args.frozen/'policy.json').read_text())
        chosen=set(['ar','uniform75','r02',policy['r03'],policy['r07']])
        if policy['r03']=='bias625':chosen.add('bare625')
        definitions={k:v for k,v in definitions.items() if k in chosen}
    dump(args.out/'methods.json',definitions)
    dump(args.out/'metadata.json',dict(command=os.sys.argv,model='/data1/hf_models/Qwen3-8B',
        code_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        code_status=subprocess.check_output(['git','status','--short'],text=True),
        packages={p:importlib.metadata.version(p) for p in ('torch','triton','transformers','numpy')},
        gpu_before=subprocess.check_output(['nvidia-smi'],text=True),physical_gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
        packed_ffn_bytes=sizes,head_bytes=head_bytes,affine_bytes={key:sum(t.numel()*t.element_size() for t in value if t is not None) for key,value in h.affine_bank.items()},
        tokens=64,d_tokens=63,ignore_eos=True,baseline='uniform75 / R02 fixed secondary',
        strict_greedy_equivalence=False,validation_globally_unseen=False,calibration_positions=192,
        setup_seconds=time.monotonic()-began,repeat_source=str(args.frozen)))
    costs={name:draft_cost(runner,check_ids,cfg['action'],cfg['k']) for name,cfg in definitions.items() if cfg['k']}
    dump(args.out/'draft_costs.json',costs)
    for name,row in costs.items():print('COST',name,row['median_ms'],flush=True)
    if not args.frozen:
        scout=[r for d in DATASETS for r in [r for r in data['validation'] if r['dataset']==d][:2]]
        screen=evaluate(h,runner,scout,definitions,1,args.out,'screen')
        selected=lambda names:max(names,key=lambda name:screen[name]['vs_uniform75']['speedup'])
        policy=dict(r03=selected(['bias625','bias75']),r07=selected(['high_low','low_high']),
                    frozen_at=time.time(),selection='Predeclared two candidates per direction, 8-prompt D time only',test_opened=False)
    dump(args.out/'policy.json',policy)
    summary=evaluate(h,runner,data['validation'],definitions,3,args.out,'validation')
    profiles=[]
    for d in DATASETS:
        row=next(r for r in data['validation'] if r['dataset']==d)
        for name in dict.fromkeys(['uniform75','r02',policy['r03'],policy['r07']]):
            profiles.append(dict(id=row['id'],dataset=d,method=name,
                result=runner.generate(h.ids(row['prompt']),64,profile=True,**definitions[name])))
    dump(args.out/'stage_profiles.json',profiles)
    gates={}
    for direction in ('r03','r07'):
        name=policy[direction];s=summary[name]
        cost_ratio=costs[name]['median_ms']/costs['uniform75']['median_ms']
        gates[direction]=dict(method=name,latency_reduction=s['vs_uniform75']['latency_reduction'],
            speedup_ci95=s['vs_uniform75']['speedup_ci95'],vs_r02_ci95=s['vs_r02']['speedup_ci95'],
            draft_cost_ratio=cost_ratio,passed=(s['vs_uniform75']['latency_reduction']>=.02 and
                s['vs_uniform75']['speedup_ci95'][0]>1 and s['vs_r02']['speedup_ci95'][0]>1 and
                (direction=='r03' or abs(cost_ratio-1)<=.02)))
    dump(args.out/'completion.json',dict(status='complete',gates=gates,seconds=time.monotonic()-began,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu_after=subprocess.check_output(['nvidia-smi'],text=True),
        note='Validation only. Expansion requires both independent processes to pass.'))
    print('GATES',json.dumps(gates),flush=True)


if __name__=='__main__':main()
