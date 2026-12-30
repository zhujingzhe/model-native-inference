"""R01 equal-count mixed-state masks and position-matched failure-neighborhood control."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from probe import dump
from roadmap_long_calibration import allocations
from roadmap_long_common import CAMPAIGN
from roadmap_r02 import plan


def main():
    torch.set_num_threads(2);began=time.monotonic();out=CAMPAIGN/'mixed_scores';out.mkdir(exist_ok=False)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    root=CAMPAIGN/'mixed_trace';manifest=json.loads((root/'manifest.json').read_text());rows=[]
    for record in manifest:
        if record['split']!='train':continue
        trace=torch.load(root/record['path'],map_location='cpu',weights_only=True)
        acts=[];positions=[];failure=[];tokens=[]
        for r in trace['rounds']:
            if not r['valid_pre_eos']:continue
            for j in range(2):
                acts.append(r['activation'][j]);positions.append((r['position']+j,j));tokens.append(r['proposed'][j])
                failure.append(r['accepted']==j)
        rows.append(dict(id=trace['id'],dataset=trace['dataset'],activation=torch.stack(acts),
                         positions=np.array(positions),failure=np.array(failure),tokens=tokens))
    scores={};selection={}
    def aggregate(name,indices):
        value=torch.zeros(36,12288);total=0;sel=[]
        for row,idx in zip(rows,indices):
            if len(idx):value+=row['activation'][idx].float().abs().sum(0)
            total+=len(idx);sel.append(dict(id=row['id'],indices=list(map(int,idx))))
        scores[name]=value/total;selection[name]=dict(count=total,prompts=sum(bool(len(i)) for i in indices),selections=sel)
    for budget in (192,768):
        counts=allocations([len(r['activation']) for r in rows],budget)
        for scheme in ('front','uniform','random'):
            indices=[]
            for ri,(r,count) in enumerate(zip(rows,counts)):
                n=len(r['activation'])
                idx=np.arange(count) if scheme=='front' else np.rint(np.linspace(0,n-1,count)).astype(int) if scheme=='uniform' else np.sort(np.random.default_rng(9303201+ri).choice(n,count,replace=False))
                assert len(set(idx.tolist()))==count;indices.append(idx)
            aggregate(f'mixed_{scheme}{budget}',indices)
    frequency={t:sum(r['tokens'].count(t) for r in rows) for r in rows for t in r['tokens']}
    pools=[];capacities=[]
    for r in rows:
        neighbors=set(j for i in np.flatnonzero(r['failure']) for j in range(max(0,i-2),min(len(r['failure']),i+3)))
        other=set(range(len(r['failure'])))-neighbors
        pools.append((sorted(neighbors),sorted(other)));capacities.append(min(len(neighbors),len(other)))
    budget=min(192,sum(capacities));counts=allocations(capacities,budget) if budget else [0]*len(rows)
    failure_indices=[];matched_indices=[]
    for ri,(r,(failure,other),count) in enumerate(zip(rows,pools,counts)):
        chosen=np.sort(np.random.default_rng(9303201+100+ri).choice(failure,count,replace=False)).tolist() if count else []
        controls=[];available=set(other)
        for i in chosen:
            # Matching uses prompt, draft position, token-frequency band and generated-position proximity.
            pos,j=r['positions'][i];freq=np.log1p(frequency[r['tokens'][i]])
            candidate=min(available,key=lambda k:(int(r['positions'][k,1]!=j),
                abs(np.log1p(frequency[r['tokens'][k]])-freq)+abs(r['positions'][k,0]-pos)/16,k))
            controls.append(candidate);available.remove(candidate)
        failure_indices.append(chosen);matched_indices.append(controls)
    if budget:
        aggregate(f'mixed_failure{budget}',failure_indices);aggregate(f'mixed_matched{budget}',matched_indices)
    torch.save(dict(scores=scores,plans=[plan(name,[9216]*5,value) for name,value in scores.items()]),out/'scores.pt')
    dump(out/'selection.json',selection)
    dump(out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,training_positions=sum(len(r['activation']) for r in rows),
        failure_neighborhood_budget=budget,failure_control_pair_capacities=capacities,
        scope='Within mixed draft input states only. Native and mixed trajectories/attention shapes are not claimed interchangeable.',
        limitation='Failure-neighborhood pairs are bounded by real distinct eligible positions; no replacement or copied samples to claim192/768. Matching is nearest available, not exact token identity.',
        failure_768_feasible=sum(capacities)>=768))
    print('MIXED_SCORES',list(scores),budget,capacities,flush=True)


if __name__=='__main__':main()
