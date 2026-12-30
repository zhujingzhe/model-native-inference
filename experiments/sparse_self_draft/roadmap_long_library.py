"""R09/R10 limited mask-library counterfactuals, explicitly non-deployable oracle."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from neuron_mask_explore import install_channels,release
from probe import DATASETS,dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,metadata,setup_dense
from roadmap_r02 import plan
from runtime_followup import accept_with_bonus


def fit(out):
    torch.set_num_threads(2);root=CAMPAIGN/'calibration'
    traces=json.loads((root/'traces.json').read_text());means=[]
    for trace in traces:
        r=torch.load(root/trace['path'],map_location='cpu',weights_only=True)
        idx=torch.linspace(0,len(r['tokens'])-1,32).round().long()
        means.append(r['activation'][idx].float().abs().mean(0))
    means=torch.stack(means);x=means[:,:30];x=x/x.norm(dim=-1,keepdim=True);x=x.flatten(1)
    x=x-x.mean(0);gram=x@x.T
    val,vec=torch.linalg.eigh(gram);embed=vec[:,-12:]*val[-12:].clamp_min(0).sqrt()
    # Deterministic farthest-first seeding; no dataset labels used for clustering.
    centers=[int(embed.square().sum(1).argmax())]
    for _ in range(3):centers.append(int(torch.cdist(embed,embed[centers]).min(1).values.argmax()))
    cent=embed[centers].clone()
    for _ in range(30):
        labels=torch.cdist(embed,cent).argmin(1)
        new=torch.stack([embed[labels==i].mean(0) if (labels==i).any() else cent[i] for i in range(4)])
        if torch.equal(cent,new):break
        cent=new
    assert len(labels.unique())==4
    cfgs=[plan('library_global',[9216]*5,means.mean(0))]
    cfgs += [plan(f'cluster{i}',[9216]*5,means[labels==i].mean(0)) for i in range(4)]
    base=cfgs[0];random=[]
    for i,cfg in enumerate(cfgs[1:]):
        channels=[];gen=torch.Generator().manual_seed(9303209+i)
        for li,(fixed,cluster) in enumerate(zip(base['channels'],cfg['channels'])):
            mask=torch.zeros(12288,dtype=torch.bool);mask[fixed]=True
            removed=int((~mask[cluster]).sum());kept=mask.nonzero().flatten();dropped=(~mask).nonzero().flatten()
            mask[kept[torch.randperm(len(kept),generator=gen)[:removed]]]=False
            mask[dropped[torch.randperm(len(dropped),generator=gen)[:removed]]]=True
            channels.append(mask.nonzero().flatten())
        random.append(dict(base,name=f'random{i}',channels=channels))
    torch.save(dict(plans=cfgs,random=random,labels=labels),out/'plans.pt')
    dump(out/'clusters.json',[dict(id=r['id'],dataset=r['dataset'],cluster=int(k)) for r,k in zip(traces,labels)])


@torch.inference_mode()
def rollout(runner,ids,actions,period,seed):
    runner.prefill(ids);generated=runner.token[0].tolist();steps=[];tail=0;chosen=actions[0]
    rng=np.random.default_rng(seed);n=64
    def branch(action,prefix,first):
        runner.start.fill_(prefix);runner.token.copy_(first);runner.inputs[3][:,:1].copy_(first)
        proposals=[]
        for j in range(2):proposals.append(runner.replay(action,1).clone())
        runner.inputs[3][:,1:].copy_(torch.cat(proposals,1));runner.start.fill_(prefix)
        target=runner.replay('full',3).clone()
        proposed=torch.cat(proposals,1)[0].tolist();verified=target[0].tolist()
        new,accepted=accept_with_bonus(proposed,verified)
        return dict(action=action,accepted=accepted,new=new,first_target=verified[0])
    while len(generated)<n:
        prefix=ids.shape[1]+len(generated)-1;runner.start.fill_(prefix)
        if n-len(generated)<3:
            runner.replay('full',1);generated.append(int(runner.token.item()));tail+=1;continue
        first=runner.token.clone();choices=[];r=len(steps)
        refresh=(r==0 or (isinstance(period,int) and r%period==0))
        if isinstance(period,str) and period.startswith('random'):
            refresh=(r%int(period[6:])==0)
            if refresh:chosen=actions[int(rng.integers(len(actions)))]
        elif period=='failure':
            if r and steps[-1]['accepted']<2:chosen=actions[(actions.index(chosen)+1)%len(actions)]
        elif refresh:
            before=[(l.keys[:,:,:prefix].clone(),l.values[:,:,:prefix].clone()) for l in runner.cache.layers] if r==0 else None
            choices=[branch(a,prefix,first) for a in actions]
            assert len({c['first_target'] for c in choices})==1
            if before:
                assert all(torch.equal(k,l.keys[:,:,:prefix]) and torch.equal(v,l.values[:,:,:prefix]) for (k,v),l in zip(before,runner.cache.layers))
            chosen=max(choices,key=lambda c:c['accepted'])['action']
        selected=branch(chosen,prefix,first)
        steps.append(dict(position=len(generated),**selected,counterfactuals=choices))
        generated.extend(selected['new']);runner.token.fill_(generated[-1])
    return dict(tokens=generated,steps=steps,rounds=len(steps),accepted=sum(s['accepted'] for s in steps),tail=tail)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--fit-only',action='store_true');args=p.parse_args()
    if args.fit_only:
        args.out.mkdir(parents=True,exist_ok=False);fit(args.out);return
    began=time.monotonic();shutil.copy2(__file__,args.out/Path(__file__).name)
    dump(args.out/'design.json',dict(k=2,screen_prompts=8,training_positions=768,
        library='global +4 unsupervised clusters from24 training prompt activation means; dataset labels excluded',
        random_library='4 random masks with layerwise overlap to global exactly matched to learned4',
        periods=[1,4,16,'prompt','random1','random4','random16','failure'],
        oracle='Look at current block acceptance, choose max with deterministic global-first tie break, replay to commit correct KV. This greedy oracle is not a global-optimal trajectory bound.',
        latency='Counterfactual execution time is not deployment time. Idealized no-selector estimate uses measured common draft/verify cost; no speed claim.',
        followup='Only train a selector if the learned-library current-block oracle has material room beyond best fixed, and beyond random-library oracle. Otherwise stop this library.'))
    payload=torch.load(args.out/'plans.pt',map_location='cpu',weights_only=True)
    h,sizes=setup_dense();runner=CampaignRunner(h,.75,5,[2]);runner.capture('w75',1);runner.capture('r02',1)
    base=payload['plans'][0];sizes['packed_ffn_bytes'][base['name']]=install_channels(h,base);runner.capture(base['name'],1)
    data=json.loads((CAMPAIGN/'dataset.json').read_text())
    scout=[r for d in DATASETS for r in [r for r in data['validation'] if r['dataset']==d][:2]]
    costs=json.loads((CAMPAIGN/'cost/costs.json').read_text())
    records=[]
    for group,plans in [('cluster',payload['plans'][1:]),('random',payload['random'])]:
        for cfg in plans:
            sizes['packed_ffn_bytes'][cfg['name']]=install_channels(h,cfg);runner.capture(cfg['name'],1)
        actions=[base['name']]+[cfg['name'] for cfg in plans]
        for ri,row in enumerate(scout):
            ids=h.ids(row['prompt'])
            fixed={a:runner.generate(ids,64,a,2) for a in actions+(['w75','r02'] if group=='cluster' else [])}
            periods=(1,4,16,'prompt','random1','random4','random16','failure') if group=='cluster' else (1,'prompt','random1')
            policies={str(period):rollout(runner,ids,actions,period,9303210+ri) for period in periods}
            record=dict(id=row['id'],dataset=row['dataset'],group=group,fixed=fixed,policies=policies)
            records.append(record);dump(args.out/'records.json',records)
            print('LIBRARY',group,ri+1,len(scout),{k:v['rounds'] for k,v in policies.items()},flush=True)
        for cfg in plans:release(h,runner,cfg['name'])
        gc.collect();torch.cuda.empty_cache()
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,metadata=metadata(),**sizes))


if __name__=='__main__':main()
