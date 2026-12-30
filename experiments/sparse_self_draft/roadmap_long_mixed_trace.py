"""Observed mixed-KV draft states; diagnostic hooks are never latency evidence."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch
import torch.nn.functional as F

from probe import dump
from roadmap_long_common import CAMPAIGN,CampaignRunner,metadata,setup_dense
from runtime_followup import accept_with_bonus


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    shutil.copy2(__file__,args.out/Path(__file__).name)
    dump(args.out/'design.json',dict(action='legacy w75',k=2,tokens=64,
        train='same 24 training prompts',validation='32 campaign development prompts; reserved test unopened',
        score='native BF16 gate/up reconstructed at observed mixed draft MLP inputs, not the quantized internal activation',
        residual='verifier MLP output minus draft MLP output at the same input position; historical first-position residual is available only after previous verification',
        observation='eager hooks; compare exact token/counter outputs to captured uninstrumented execution per prompt; no hook time used for speed claims',
        features='draft head margin, position, previous acceptance; per-layer MLP input/output norm and cosine; selected layer inputs/outputs',
        history_candidates='top128 only from already completed committed verification rows; never the current verification',
        eos='decode length remains64 for comparability; mark pre-EOS rows for fitting'))
    h,sizes=setup_dense();runner=CampaignRunner(h,.75,5,[2]);runner.capture('w75',1)
    data=json.loads((CAMPAIGN/'dataset.json').read_text());layers=(6,18,29)
    active=[False];train=[False];storage={};handles=[]
    for li,layer in enumerate(h.body.layers):
        def hook(module,inputs,output,_li=li):
            if not active[0]:return
            x=inputs[0][0];y=output[0]
            if h.action!='full':
                a=x.float();b=y.float()
                storage['features'][_li]=torch.stack([a.norm(dim=-1),b.norm(dim=-1),F.cosine_similarity(a,b,dim=-1)],-1)[0]
                if train[0]:
                    storage['activation'][_li]=(F.silu(module.gate_proj(x))*module.up_proj(x))[0]
            if _li in layers:storage['local'][_li]=(x.clone(),y.clone())
        handles.append(layer.mlp.register_forward_hook(hook))
    def head_hook(module,inputs,output):
        if not active[0]:return
        logits=output[0];top=logits.float().topk(128)
        storage['head']=(inputs[0][0].clone(),top.indices,top.values[:,0]-top.values[:,1])
    handles.append(h.model.lm_head.register_forward_hook(head_hook))
    def observed(action,q):
        storage.clear();storage.update(features={},activation={},local={})
        active[0]=True;tokens=runner.forward(action,q).clone();active[0]=False
        hidden,top,margin=storage['head']
        result=dict(tokens=tokens[0].cpu(),head=hidden.cpu(),top=top.cpu(),margin=margin.cpu(),
                    x=torch.stack([storage['local'][li][0] for li in layers],1).cpu(),
                    y=torch.stack([storage['local'][li][1] for li in layers],1).cpu())
        if action!='full':
            result['features']=torch.stack([storage['features'][li] for li in range(36)]).cpu()
            if train[0]:result['activation']=torch.stack([storage['activation'][li] for li in range(36)]).cpu()
        return result
    eos=h.model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    manifest=[]
    for split in ('train','validation'):
        train[0]=split=='train'
        for ri,row in enumerate(data[split]):
            ids=h.ids(row['prompt']);reference=runner.generate(ids,64,'w75',2)
            runner.prefill(ids);generated=runner.token[0].tolist();rounds=[];history_top=set();valid=generated[0] not in eos
            while len(generated)<64:
                prefix=ids.shape[1]+len(generated)-1;runner.start.fill_(prefix)
                if 64-len(generated)<3:
                    runner.replay('full',1);generated.append(int(runner.token.item()));continue
                first=runner.token.clone();draft=[];start_position=len(generated)
                available=sorted(history_top);old_accept=rounds[-1]['accepted'] if rounds else -1
                for j in range(2):draft.append(observed('w75',1))
                proposed=[int(d['tokens'][0]) for d in draft]
                runner.inputs[3].copy_(torch.cat([first,runner.token.new_tensor([proposed])],1));runner.start.fill_(prefix)
                verify=observed('full',3);new,accepted=accept_with_bonus(proposed,verify['tokens'].tolist())
                rounds.append(dict(position=start_position,previous_accepted=old_accept,accepted=accepted,valid_pre_eos=valid,
                    proposed=proposed,target=verify['tokens'],draft_x=torch.cat([d['x'] for d in draft]),
                    draft_y=torch.cat([d['y'] for d in draft]),target_x=verify['x'][:2],target_y=verify['y'][:2],
                    draft_hidden=torch.cat([d['head'] for d in draft]),draft_margin=torch.cat([d['margin'] for d in draft]),
                    target_margin=verify['margin'],features=torch.stack([d['features'] for d in draft]),
                    historical_candidates=available,
                    **(dict(activation=torch.stack([d['activation'] for d in draft])) if train[0] else {})))
                history_top.update(verify['top'][:accepted+1].flatten().tolist())
                generated.extend(new);runner.token.fill_(new[-1]);valid=valid and not any(t in eos for t in new)
            assert generated==reference['tokens'],(split,row['id'],'eager observer changed trajectory')
            assert len(rounds)==reference['rounds'] and sum(r['accepted'] for r in rounds)==reference['accepted']
            filename=f'{split}_{ri:02d}.pt'
            torch.save(dict(id=row['id'],dataset=row['dataset'],layers=list(layers),tokens=generated,rounds=rounds),args.out/filename)
            manifest.append(dict(id=row['id'],dataset=row['dataset'],split=split,path=filename,rounds=len(rounds),
                pre_eos_rounds=sum(r['valid_pre_eos'] for r in rounds),equal_graph=True))
            dump(args.out/'manifest.json',manifest);print('MIXED_TRACE',split,ri+1,len(data[split]),len(rounds),flush=True)
    for handle in handles:handle.remove()
    dump(args.out/'completion.json',dict(status='complete',seconds=time.monotonic()-began,metadata=metadata(),**sizes))


if __name__=='__main__':main()
