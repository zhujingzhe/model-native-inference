import argparse
import json
import random
import time
import torch
from pilot_common import ROOT,SEED,MODEL,save
from student import build,window_logits,kl_loss,export


def schedule(rows,seed,steps=128):
    rng=random.Random(seed);result=[];order=[]
    for _ in range(steps*8):
        if not order:order=list(rows);rng.shuffle(order)
        row=order.pop();result.append(dict(id=row['id'],anchor=rng.randrange(row['windows'])))
    return result


@torch.no_grad()
def evaluate(model,records,jobs):
    losses=[];agreement=[]
    for j in jobs:
        draft,target=window_logits(model,records[j['id']],j['anchor'])
        losses.append(float(kl_loss(draft,target)));agreement.append(float((draft.argmax(-1)==target.argmax(-1)).float().mean()))
    return dict(kl=sum(losses)/len(losses),top1=sum(agreement)/len(agreement),windows=len(jobs))


def main():
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=['math','code'],required=True)
    p.add_argument('--mask',choices=['global','category'],required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    started=time.time();name=f'{a.domain}_{a.mask}'+('_smoke' if a.smoke else '')
    out=ROOT/'training'/name;out.mkdir(parents=True,exist_ok=False)
    index=json.loads((ROOT/'teacher/index.json').read_text())
    rows=[r for r in index if r['category']==a.domain]
    train=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='validation']
    if not a.smoke:assert len(train)==128 and len(dev)==32
    jobs=schedule(train,SEED,steps=1 if a.smoke else 128)
    devjobs=[dict(id=r['id'],anchor=t) for r in dev for t in (0,(r['windows']-1)//2)]
    needed={j['id'] for j in jobs+devjobs}
    records={r['id']:torch.load(ROOT/'teacher'/r['path'],map_location='cpu',weights_only=True) for r in rows if r['id'] in needed}
    model,plan,params=build(a.domain,a.mask)
    torch.save(dict(step=0,lora={k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad},
        seed=SEED,initialization='same shapes and reset CUDA RNG in every paired job'),out/'checkpoint_000.pt')
    metadata=dict(domain=a.domain,mask=a.mask,seed=SEED,model=MODEL,steps=0,
        trainable_parameters=sum(p.numel() for p in params),rank=16,alpha=32,dropout=0,
        learning_rate=1e-4,weight_decay=0,clip=1.,windows_per_update=8,window_length=4,
        training_execution='BF16 differentiable SDPA; teacher original optimized BF16 q1',
        deployment='existing W8 group128; unchanged repaired selective_lt verifier',
        data_ids=[r['id'] for r in train],plan_name=plan['name'])
    save(out/'metadata.json',metadata);save(out/'schedule.json',jobs)
    torch.save(plan,out/'mask.pt')
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    curve=[];checks={}
    if devjobs:
        checks['before']=evaluate(model,records,devjobs);save(out/'bf16_validation.json',checks)
        print('VALID_BEFORE',checks['before'],flush=True)
    for step in range(1,2 if a.smoke else 129):
        tick=time.time();optimizer.zero_grad(set_to_none=True);losses=[];agrees=[]
        for job in jobs[(step-1)*8:step*8]:
            draft,target=window_logits(model,records[job['id']],job['anchor'])
            loss=kl_loss(draft,target);assert torch.isfinite(loss)
            (loss/8).backward();losses.append(float(loss.detach()))
            agrees.append(float((draft.detach().argmax(-1)==target.argmax(-1)).float().mean()))
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        assert float(grad)>0
        optimizer.step()
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        row=dict(step=step,kl=sum(losses)/8,top1=sum(agrees)/8,grad_norm=float(grad),seconds=time.time()-tick)
        curve.append(row);save(out/'curve.json',curve)
        if step%8==0 or step==1:print('TRAIN',name,row,flush=True)
        if step%32==0 or a.smoke:
            torch.save(dict(step=step,lora={k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad},
                optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),out/f'checkpoint_{step:03d}.pt')
    if devjobs:
        checks['after']=evaluate(model,records,devjobs);save(out/'bf16_validation.json',checks)
        print('VALID_AFTER',checks['after'],flush=True)
    metadata['steps']=len(curve);save(out/'metadata.json',metadata)
    if not a.smoke:export(model,plan,out,metadata)
    save(out/'completion.json',dict(steps=len(curve),seconds=time.time()-started,metadata=metadata,
        all_gradients_finite=True,only_lora_trainable=True,exported=not a.smoke,
        peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    print('COMPLETE',name,'seconds',time.time()-started,flush=True)


if __name__=='__main__':main()
