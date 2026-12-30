"""R04 bounded joint swaps on three layers, fitted on training traces only."""
import argparse
import json
from pathlib import Path
import time

from safetensors import safe_open
import torch

from probe import dump
from roadmap_long_common import CAMPAIGN
from roadmap_r02 import plan


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);began=time.monotonic()
    (args.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    root=CAMPAIGN/'calibration';traces=json.loads((root/'traces.json').read_text())
    layers=(6,18,29);activation={li:[] for li in layers}
    for trace in traces:
        r=torch.load(root/trace['path'],map_location='cpu',weights_only=True)
        idx=torch.linspace(0,len(r['tokens'])-1,8).round().long()
        for li in layers:activation[li].append(r['activation'][idx,li].float())
    old=torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']
    base=plan('activation',[9216]*5,old['activation'])
    names=('activation','weighted','gradient','independent_swap','joint_swap','random_swap')
    plans={name:dict(base,name=name,channels=[i.clone() for i in base['channels']]) for name in names}
    for name,key in [('weighted','weighted'),('gradient','decision_gradient')]:
        for li in layers:plans[name]['channels'][li]=old[key][li].argsort(stable=True)[-9216:].sort().values
    model=Path('/data1/hf_models/Qwen3-8B');index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    details=[]
    for li in layers:
        key=f'model.layers.{li}.mlp.down_proj.weight'
        with safe_open(model/index[key],framework='pt',device='cpu') as reader:w=reader.get_tensor(key).float()
        a=torch.cat(activation[li]);n=len(a);keep=torch.zeros(12288,dtype=torch.bool);keep[base['channels'][li]]=True
        full=a@w.T;res=(a*(~keep))@w.T
        cross=((a.T@res)*w.T).sum(1)/n;self_cost=a.square().mean(0)*w.square().sum(0)
        kept=keep.nonzero().flatten();dropped=(~keep).nonzero().flatten()
        remove=kept[(self_cost[kept]+2*cross[kept]).argsort()[:256]]
        add=dropped[(self_cost[dropped]-2*cross[dropped]).argsort()[:256]]
        pool=torch.cat([remove,add]);ap=a[:,pool];wp=w[:,pool]
        gram=(ap.T@ap/n)*(wp.T@wp);c=cross[pool].clone();diagonal=gram.diag()
        available_r=torch.ones(256,dtype=torch.bool);available_a=available_r.clone();joint=keep.clone();steps=[]
        for step in range(128):
            delta=(diagonal[:256]+2*c[:256])[:,None]+(diagonal[256:]-2*c[256:])[None,:]-2*gram[:256,256:]
            delta[~available_r,:]=float('inf');delta[:,~available_a]=float('inf')
            flat=int(delta.argmin());i,j=flat//256,flat%256
            steps.append(dict(step=step,remove=int(remove[i]),add=int(add[j]),predicted_delta=float(delta[i,j])))
            joint[remove[i]]=False;joint[add[j]]=True;available_r[i]=False;available_a[j]=False
            c+=gram[:,i]-gram[:,256+j]
        independent=keep.clone();independent[remove[:128]]=False;independent[add[:128]]=True
        gen=torch.Generator().manual_seed(9303204+li);random=keep.clone()
        random[kept[torch.randperm(len(kept),generator=gen)[:128]]]=False
        random[dropped[torch.randperm(len(dropped),generator=gen)[:128]]]=True
        for name,mask in [('joint_swap',joint),('independent_swap',independent),('random_swap',random)]:
            plans[name]['channels'][li]=mask.nonzero().flatten();assert mask.sum()==9216
        errors={}
        for name,cfg in plans.items():
            mask=torch.zeros_like(keep);mask[cfg['channels'][li]]=True
            errors[name]=float(((a*(~mask))@w.T).square().sum()/full.square().sum())
        actual=float(((a*(~joint))@w.T).square().sum()/n-res.square().sum()/n)
        predicted=sum(s['predicted_delta'] for s in steps)
        assert abs(actual-predicted)<max(.1,abs(actual)*.003),(li,actual,predicted)
        details.append(dict(layer=li,training_positions=n,training_relative_mse=errors,steps=steps,
                            actual_group_delta=actual,predicted_group_delta=predicted))
        print('JOINT',li,errors,flush=True)
    torch.save(list(plans.values()),args.out/'plans.pt')
    dump(args.out/'fit.json',dict(layers=list(layers),data='24 training prompts × 8 evenly spaced native positions; no development input',
        scope='128 swaps, candidate pool256 kept+256 omitted, exact empirical contribution Gram on that pool; no full-model Hessian',
        controls=list(names),details=details,seconds=time.monotonic()-began,
        followup='Evaluate true mixed draft inputs and full closed-loop D before any improvement claim. Training reconstruction is not a generalization result.'))


if __name__=='__main__':main()
