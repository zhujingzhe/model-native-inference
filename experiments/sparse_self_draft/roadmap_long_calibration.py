"""R01 native calibration coverage; retain traces for R04/R09/R10/R16."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from probe import DATASETS,Probe,dump
from roadmap_long_common import CAMPAIGN,metadata


def allocations(lengths,budget):
    counts=[0]*len(lengths)
    while sum(counts)<budget:
        changed=False
        for i,limit in enumerate(lengths):
            if counts[i]<limit and sum(counts)<budget:counts[i]+=1;changed=True
        if not changed:raise ValueError(f'only {sum(lengths)} real positions for {budget}')
    return counts


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);began=time.monotonic();torch.set_num_threads(4)
    torch.manual_seed(9303201)
    for f in ('roadmap_long_calibration.py','LONG_ROADMAP_PROTOCOL.md'):shutil.copy2(f,args.out/f)
    data=json.loads((CAMPAIGN/'dataset.json').read_text());dump(args.out/'dataset.json',data)
    dump(args.out/'design.json',dict(advance='actual argmax, native BF16 SDPA',max_tokens=128,stop_at_eos=True,
        budgets=[192,768],schemes=['front','uniform','random'],prompt_weight='round-robin allocation capped by available real positions',
        primary='uniform192 vs front192, same 24 prompts, ranking/width/kernel fixed',
        note='These native-state candidates isolate position coverage. Mixed-KV calibration is a separate follow-up. No legacy trajectory equivalence assumed.'))
    h=Probe('/data1/hf_models/Qwen3-8B')
    for handle in h.handles:handle.remove()
    h.handles=[];h.action='full';h.capture=False
    selected_layers=(6,18,29);enabled=[False];acts={};local={};handles=[]
    for li,layer in enumerate(h.body.layers):
        def capture(module,inputs,_li=li):
            if enabled[0]:acts[_li]=inputs[0][0,-1].detach().cpu()
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(capture))
        if li in selected_layers:
            def mlp(module,inputs,output,_li=li):
                if enabled[0]:local[_li]=(inputs[0][0,-1].detach().cpu(),output[0,-1].detach().cpu())
            handles.append(layer.mlp.register_forward_hook(mlp))
    eos=h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    traces=[];paths=[]
    for ri,row in enumerate(data['train']):
        ids=h.ids(row['prompt']);enabled[0]=False;_,_,cache=h.step(ids[:,:-1],None)
        token=ids[:,-1:];activation=[];xs=[];ys=[];tokens=[];margins=[];inputs=[]
        for pos in range(128):
            enabled[0]=True;inputs.append(int(token.item()));logits,_,cache=h.step(token,cache);enabled[0]=False
            value=int(logits[0,-1].argmax());top=logits[0,-1].float().topk(2).values
            tokens.append(value);margins.append(float(top[0]-top[1]))
            activation.append(torch.stack([acts[i] for i in range(36)]))
            xs.append(torch.stack([local[i][0] for i in selected_layers]));ys.append(torch.stack([local[i][1] for i in selected_layers]))
            token=torch.tensor([[value]],device='cuda')
            if value in eos:break
        a=torch.stack(activation)
        path=args.out/f'prompt_{ri:02d}.pt';paths.append(path)
        torch.save(dict(id=row['id'],dataset=row['dataset'],layers=list(selected_layers),
                        activation=a,x=torch.stack(xs),y=torch.stack(ys),tokens=tokens,inputs=inputs,
                        margins=margins),path)
        traces.append(dict(id=row['id'],dataset=row['dataset'],tokens=tokens,positions=len(tokens),
                           eos=tokens[-1] in eos,path=path.name))
        print('NATIVE_TRACE',ri+1,len(data['train']),len(tokens),flush=True)
        del activation,xs,ys,a,cache
    for handle in handles:handle.remove()
    dump(args.out/'traces.json',traces)
    lengths=[r['positions'] for r in traces];score={};by_domain={};selection={}
    for budget in (192,768):
        counts=allocations(lengths,budget)
        for scheme in ('front','uniform','random'):
            name=f'{scheme}{budget}';sums=torch.zeros(36,12288);ds={d:torch.zeros_like(sums) for d in DATASETS};dn={d:0 for d in DATASETS};selection[name]=[]
            for ri,(path,count) in enumerate(zip(paths,counts)):
                r=torch.load(path,map_location='cpu',weights_only=True);length=len(r['tokens'])
                if scheme=='front':idx=np.arange(count)
                elif scheme=='uniform':idx=np.rint(np.linspace(0,length-1,count)).astype(int)
                else:idx=np.sort(np.random.default_rng(9303201+ri).choice(length,count,replace=False))
                assert len(set(idx.tolist()))==count
                values=r['activation'][idx].float().abs().sum(0)
                sums.add_(values);ds[r['dataset']].add_(values);dn[r['dataset']]+=count
                selection[name].append(dict(id=r['id'],indices=idx.tolist()))
            score[name]=sums/budget;by_domain[name]={d:ds[d]/dn[d] for d in DATASETS}
    torch.save(dict(scores=score,by_domain=by_domain),args.out/'scores.pt')
    dump(args.out/'selection.json',selection)
    old=torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']['activation']
    overlaps={}
    for name,value in score.items():
        a=old[:30].argsort(-1)[:,-9216:];b=value[:30].argsort(-1)[:,-9216:]
        overlaps[name]=float(np.mean([len(set(x.tolist())&set(y.tolist()))/9216 for x,y in zip(a,b)]))
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,
        real_positions=sum(lengths),lengths=lengths,eos_prompts=sum(t['eos'] for t in traces),
        retained_channel_overlap_vs_legacy=overlaps,metadata=metadata(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
    print('DONE',sum(lengths),overlaps,flush=True)


if __name__=='__main__':main()
