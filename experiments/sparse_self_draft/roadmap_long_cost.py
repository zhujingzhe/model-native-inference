"""R12/R18/R19/R30: fixed K, verification cost, graph fusion and ngram."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from probe import dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,evaluate,metadata,setup_dense
from runtime_followup import GraphRunner


@torch.inference_mode()
def micro(runner,ids,action,q):
    runner.prefill(ids);prefix=ids.shape[1];tokens=[runner.token.clone()]
    for _ in range(q-1):tokens.append(runner.replay('full',1).clone())
    seed=torch.cat(tokens,1);runner.inputs[q].copy_(seed)
    def call():
        runner.start.fill_(prefix);runner.inputs[q].copy_(seed);runner.replay(action,q)
    for _ in range(5):call()
    values=[]
    for _ in range(3):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):call()
        b.record();b.synchronize();values.append(a.elapsed_time(b)/20)
    return dict(trials_ms=values,median_ms=float(np.median(values)),q=q,prefix_tokens=prefix)


def definitions():
    return dict(ar=dict(),uniform75=dict(action='w75',k=2),r02=dict(action='r02',k=2),
        k1=dict(action='r02',k=1),k3=dict(action='r02',k=3),k4=dict(action='r02',k=4),
        fused75=dict(action='w75',k=2,fused=True),
        ngram=dict(action='full',k=2,proposal='only'),hybrid=dict(action='w75',k=2,proposal='hybrid'))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--frozen',type=Path)
    args=p.parse_args();args.out.mkdir(exist_ok=False,parents=True);began=time.monotonic()
    for f in ('roadmap_long_cost.py','roadmap_long_common.py','LONG_ROADMAP_PROTOCOL.md'):
        shutil.copy2(f,args.out/f)
    h,sizes=setup_dense();data=json.loads((CAMPAIGN/'dataset.json').read_text());dump(args.out/'dataset.json',data)
    runner=CampaignRunner(h,.75,5,[1,2,3,4,8]);runner.capture('w75',1);runner.capture('r02',1)
    runner.capture_draft('w75',2)
    ids=h.ids(data['validation'][0]['prompt'])
    checks={}
    for k in (1,2,3,4):
        old=GraphRunner.generate(runner,ids,action='r02',k=k)
        new=runner.generate(ids,action='r02',k=k)
        checks[f'original_K{k}']=all(old[x]==new[x] for x in ('tokens','rounds','accepted','bonus','tail'))
    base=runner.generate(ids,action='w75',k=2);fused=runner.generate(ids,action='w75',k=2,fused=True)
    checks['fused_exact']=all(base[x]==fused[x] for x in ('tokens','accept_histogram','tail'))
    assert all(checks.values());dump(args.out/'checks.json',checks)
    dump(args.out/'metadata.json',dict(metadata(),**sizes,setup_seconds=time.monotonic()-began))
    costs={str(q):micro(runner,ids,'full',q) for q in (1,2,3,4,5,9)}
    costs['draft75']=micro(runner,ids,'w75',1);costs['draft_r02']=micro(runner,ids,'r02',1)
    dump(args.out/'costs.json',costs)
    methods=definitions()
    if args.frozen:
        policy=json.loads((args.frozen/'policy.json').read_text())
        names=set(['ar','uniform75','r02',*policy['selected'].values()])
        methods={k:v for k,v in methods.items() if k in names}
    else:
        scout=[r for d in ('gsm8k','mbpp','dolly','alpaca_zh') for r in [r for r in data['validation'] if r['dataset']==d][:2]]
        screen=evaluate(h,runner,scout,methods,args.out,'screen',1)
        best=max(('k1','r02','k3','k4'),key=lambda n:screen[n]['vs_r02']['speedup'])
        policy=dict(selected=dict(r12=best,r19='fused75',r30='hybrid'),frozen_at=time.time(),test_opened=False,
                    primary_controls=dict(r12='r02',r19='uniform75',r30='uniform75'))
    dump(args.out/'policy.json',policy);dump(args.out/'methods.json',methods)
    summary=evaluate(h,runner,data['validation'],methods,args.out)
    profiles=[]
    for domain in ('gsm8k','mbpp','dolly','alpaca_zh'):
        row=next(r for r in data['validation'] if r['dataset']==domain)
        for name in methods:
            if name!='ar':profiles.append(dict(id=row['id'],method=name,result=runner.generate(h.ids(row['prompt']),profile=True,**methods[name])))
    dump(args.out/'stage_profiles.json',profiles)
    gates={}
    for direction,name in policy['selected'].items():
        s=summary[name]['vs_'+policy['primary_controls'][direction]]
        gates[direction]=dict(method=name,comparison=s,passed=s['latency_reduction']>=.02 and s['speedup_ci95'][0]>1)
    dump(args.out/'completion.json',dict(status='complete',gates=gates,seconds=time.monotonic()-began,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    print('GATES',json.dumps(gates),flush=True)


if __name__=='__main__':main()
