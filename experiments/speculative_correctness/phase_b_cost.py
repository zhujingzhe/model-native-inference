"""Optimistic all-acceptance cost gate before expensive recovery training."""
import argparse
import json
import random
import statistics
import time
import torch
from recovery_common import ROOT, SOURCE, save
from recovery_runtime import setup
from neuron_mask_explore import install_channels
from phase_a import position_at


@torch.inference_mode()
def stage_cost(runner, ids, reference, action, k, anchor, repeats=7):
    prefix=position_at(runner,ids,reference,anchor+1)
    initial=torch.tensor([[reference[anchor]]],device='cuda')
    block=torch.tensor([reference[anchor:anchor+k+1]],device='cuda')
    records=[]
    for repeat in range(repeats+2):
        runner.start.fill_(prefix);runner.token.copy_(initial)
        a,b,c,d=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        a.record()
        for j in range(k):runner.replay(action,1)
        b.record()
        runner.inputs[k+1].copy_(block);runner.start.fill_(prefix)
        c.record();runner.replay('full',k+1);d.record();d.synchronize()
        if repeat>=2:records.append(dict(draft_ms=a.elapsed_time(b),verify_ms=c.elapsed_time(d)))
    draft=statistics.median(r['draft_ms'] for r in records)
    verify=statistics.median(r['verify_ms'] for r in records)
    # Separate fidelity pass; the host reads below are NOT in GPU cost spans.
    runner.start.fill_(prefix);runner.token.copy_(initial)
    draft_tokens=[]
    for j in range(k):
        runner.replay(action,1);draft_tokens.append(int(runner.token.item()))
    expected=reference[anchor+1:anchor+k+1]
    accepted=next((j for j,(x,y) in enumerate(zip(draft_tokens,expected)) if x!=y),k)
    return dict(k=k,anchor=anchor,draft_gpu_ms=draft,verify_gpu_ms=verify,
        optimistic_ms_per_token=(draft+verify)/(k+1),
        verification_only_ms_per_token=verify/(k+1),trials=records,
        separate_fidelity=dict(draft_tokens=draft_tokens,target_tokens=expected,
                               accepted_prefix=accepted,first_token_equal=draft_tokens[0]==expected[0]))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    gate=json.loads((ROOT/'stage_a_gate.json').read_text());assert gate['stage_A_passed']
    out=ROOT/'results'/a.out;out.mkdir(parents=True,exist_ok=False)
    source=json.loads((SOURCE/'data/development.json').read_text())['validation']
    rows=[r for r in source if r['category'] in ('math','code')]
    save(out/'design.json',dict(prompts=[r['id'] for r in rows],widths=[50,75,87.5],ks=[4,8],
        repeats=3,end_to_end_widths=[75],selection='all16 existing math/code development prompts; no fresh test',
        primary_cost_width=75,target_style=gate['selected_style'],
        gate='For each K, compare category75 optimistic all-acceptance GPU cost to original native fullW8K8 wall D/token. If both are slower, stop C/D.',
        optimism='No CPU, no synchronization, no tail, perfect draft acceptance. Empirical workload-specific cost model, not a universal theorem.'))
    h,runner,plans=setup();runner.capture_style(gate['selected_style'])
    sizes={}
    for width in (50,75,87.5):
        for tag in ('global','category:math','category:code'):
            name=f'{width:g}:{tag}';sizes[name]=install_channels(h,plans[name]);runner.capture(name,1)
    save(out/'memory.json',dict(packed_ffn_bytes=sizes,allocated_bytes=torch.cuda.memory_allocated(),
                                note='All comparison banks resident, not minimal deployment memory.'))
    profiles=[];records=[]
    with (out/'records.jsonl').open('x') as stream:
        for ri,row in enumerate(rows):
            ids=torch.tensor([row['input_ids']],device='cuda');runner.select_style('native')
            reference=runner.generate(ids,n=128,action='full')['tokens']
            methods={'ar':('native','full',0),'original_fullw8_k8':('native','100:fullw8',8),
                     'repaired_fullw8_k8':(gate['selected_style'],'100:fullw8',8)}
            # End-to-end confirmation focuses on the frozen recovery width.
            # All three widths still receive same-prefix fidelity/component
            # measurements below; do not benchmark discarded deployments.
            for width in (75,):
                for tag in ('global','category:'+row['category']):
                    for k in (4,8):
                        action=f'{width:g}:{tag}';methods[f'{width:g}:{tag.split(":")[0]}:k{k}']=(gate['selected_style'],action,k)
            for name,(style,action,k) in methods.items():
                runner.select_style(style);runner.generate(ids,n=16,action=action,k=k)
            for repeat in range(3):
                order=list(methods);random.Random(100230+ri+100*repeat).shuffle(order);outputs={}
                for name in order:
                    style,action,k=methods[name];runner.select_style(style)
                    value=runner.generate(ids,n=64,action=action,k=k)
                    if style==gate['selected_style']:assert value['tokens']==reference[:64],(row['id'],name)
                    outputs[name]=value
                record=dict(id=row['id'],category=row['category'],repeat=repeat,outputs=outputs)
                records.append(record);stream.write(json.dumps(record)+'\n');stream.flush()
            runner.select_style(gate['selected_style'])
            for width in (50,75,87.5):
                for tag in ('global','category:'+row['category']):
                    action=f'{width:g}:{tag}'
                    for k in (4,8):
                        for anchor in (0,32,64):
                            profiles.append(dict(id=row['id'],category=row['category'],width=width,
                                method=tag.split(':')[0],**stage_cost(runner,ids,reference,action,k,anchor)))
            save(out/'profiles.json',profiles)
            print('B_COST',ri+1,len(rows),flush=True)
    timing={}
    for name in records[0]['outputs']:
        medians=[statistics.median(r['outputs'][name]['decode_ms']/63 for r in records if r['id']==row['id']) for row in rows]
        timing[name]=statistics.mean(medians)
    upper={}
    baseline=timing['original_fullw8_k8']
    for k in (4,8):
        xs=[x for x in profiles if x['width']==75 and x['method']=='category' and x['k']==k]
        cost=statistics.mean(x['optimistic_ms_per_token'] for x in xs)
        upper[str(k)]=dict(optimistic_ms_per_token=cost,original_baseline_ms_per_token=baseline,
            optimistic_speedup=baseline/cost,verification_only_ms_per_token=statistics.mean(x['verification_only_ms_per_token'] for x in xs))
    stop=all(x['optimistic_speedup']<=1.0 for x in upper.values())
    result=dict(stage_B_cost_gate_passed=not stop,stop_training=stop,prompts=len(rows),
                decode_ms_per_token=timing,category75_all_acceptance=upper,
                next_stage='stop_cost_ceiling' if stop else 'C_recovery_training',
                scope='Existing development prompts, same prototype, original fast baseline retained. No causal-neuron, new-test, service, or universal impossibility claim.')
    save(out/'summary.json',result);save(ROOT/'stage_b_gate.json',result)
    print('B_GATE',json.dumps(result),flush=True)


if __name__=='__main__':main()
