"""R11/R13/R16 held-prompt diagnostics from frozen observed draft traces."""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from probe import DATASETS,dump
from roadmap_long_common import CAMPAIGN


def reduced_ridge(x,y,rank=4,bias=True):
    x=x.double();y=y.double();xm=x.mean(0) if bias else x.new_zeros(x.shape[1]);ym=y.mean(0) if bias else y.new_zeros(y.shape[1])
    x=x-xm;y=y-ym;yy=y@y.T;values,vectors=torch.linalg.eigh(yy)
    basis=y.T@vectors[:,-rank:]/values[-rank:].clamp_min(1.e-12).sqrt()
    kernel=x@x.T;reg=.01*kernel.diag().mean().clamp_min(1.e-12)
    coef=torch.linalg.solve(kernel+torch.eye(len(x),dtype=x.dtype)*reg,y@basis)
    u=x.T@coef
    return dict(u=u.float(),v=basis.T.float(),xmean=xm.float(),ymean=ym.float(),rank=rank,ridge_fraction=.01)


def predict(x,model):return (x-model['xmean'])@model['u']@model['v']+model['ymean']


def roc_auc_score(y,p):
    order=np.argsort(p,kind='stable');s=p[order];starts=np.r_[0,np.flatnonzero(np.diff(s))+1];ends=np.r_[starts[1:],len(s)]
    ranks=np.empty(len(s),dtype=float)
    for a,b in zip(starts,ends):ranks[a:b]=(a+1+b)/2
    pos=int(y.sum());neg=len(y)-pos
    return (ranks[y[order]==1].sum()-pos*(pos+1)/2)/(pos*neg)


def logistic_fit(x,y,xdev):
    mean=x.mean(0);scale=x.std(0);scale[scale<1.e-12]=1
    z=torch.tensor(np.c_[(x-mean)/scale,np.ones(len(x))],dtype=torch.float64)
    zd=torch.tensor(np.c_[(xdev-mean)/scale,np.ones(len(xdev))],dtype=torch.float64)
    target=torch.tensor(y,dtype=torch.float64);w=torch.zeros(z.shape[1],dtype=torch.float64)
    penalty=torch.ones_like(w);penalty[-1]=0
    for iteration in range(80):
        prob=torch.sigmoid(z@w);grad=z.T@(prob-target)+penalty*w
        hessian=z.T@(z*(prob*(1-prob))[:,None])+torch.diag(penalty+1.e-10)
        step=torch.linalg.solve(hessian,grad);w-=step
        if float(step.abs().max())<1.e-9:break
    assert float(grad.abs().max())<1.e-5,(iteration,float(grad.abs().max()))
    return torch.sigmoid(zd@w).numpy(),dict(mean=mean.tolist(),scale=scale.tolist(),coef=w[:-1].tolist(),intercept=float(w[-1]),iterations=iteration+1)


def metrics(y,p):
    p=np.clip(p,1.e-12,1-1.e-12)
    return dict(n=len(y),failure_rate=float(np.mean(y)),auc=float(roc_auc_score(y,p)) if len(set(y))>1 else None,
                brier=float(np.mean((y-p)**2)),log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))))


def main():
    torch.set_num_threads(2);began=time.monotonic();root=CAMPAIGN/'mixed_trace';out=CAMPAIGN/'mixed_analysis';out.mkdir(exist_ok=False)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    manifest=json.loads((root/'manifest.json').read_text());traces={s:[] for s in ('train','validation')}
    for row in manifest:traces[row['split']].append(torch.load(root/row['path'],map_location='cpu',weights_only=True))
    dump(out/'design.json',dict(train='24 frozen calibration prompts',validation='32 disjoint campaign development prompts',
        r11='fixed L2 logistic C1, training-only standardization, margin/position/previous acceptance/token-frequency baseline vs module features and matched random features; failure label only along surviving prefix',
        r16='first draft position only; target-output minus draft-output. Previous residual is usable after prior verification; all static/ridge fits on training prompts only; ridge .01 mean Gram diagonal, rank4.',
        r13='training prompt+generated-token frequency shortlist sizes4096/16384, and only past committed verifier top128; target recall at surviving draft positions',
        bootstrap='2000 prompt-resampled domain-stratified replicates, development only, not independent final test',
        gates='R11 require AUC increase>=.02 and CI>0 over simple baseline before feature-cost/online policy work. R16 require held-prompt predictive improvement over static mean before online correction.'))
    freq=Counter();data=json.loads((CAMPAIGN/'dataset.json').read_text());tok=AutoTokenizer.from_pretrained('/data1/hf_models/Qwen3-8B',local_files_only=True)
    for r in data['train']:freq.update(tok.encode(r['prompt'],add_special_tokens=False))
    for r in traces['train']:freq.update(r['tokens'])
    vocab=151936;order=sorted(range(vocab),key=lambda i:(-freq[i],i));shortlists={str(n):set(order[:n]) for n in (4096,16384)}
    dataset={};residual={};heads=[]
    for split,rows in traces.items():
        examples=[];res=[]
        for ri,row in enumerate(rows):
            previous=None;ema=None;running=[]
            for bi,r in enumerate(row['rounds']):
                if not r['valid_pre_eos']:continue
                current=(r['target_y'][0]-r['draft_y'][0]).float()
                if previous is not None:res.append(dict(id=row['id'],dataset=row['dataset'],target=current,previous=previous.clone(),ema=ema.clone(),prompt_mean=torch.stack(running).mean(0)))
                previous=current;ema=current if ema is None else .5*ema+.5*current;running.append(current)
                for j in range(2):
                    if j>r['accepted']:continue
                    token=r['proposed'][j];target=int(r['target'][j]);margin=float(r['draft_margin'][j])
                    simple=[margin,np.log1p(margin),r['position']/64,j,r['previous_accepted']/2,np.log1p(freq[token])]
                    module=r['features'][j].float().flatten().tolist()
                    examples.append(dict(id=row['id'],dataset=row['dataset'],y=int(token!=target),simple=simple,module=module))
                    history=set(r['historical_candidates'])
                    heads.append(dict(split=split,id=row['id'],dataset=row['dataset'],position=j,token=token,target=target,
                        draft_correct=token==target,history_size=len(history),history_recall=target in history,
                        **{f'frequency{n}_recall':target in ids for n,ids in shortlists.items()},
                        union4096_recall=target in history|shortlists['4096']))
        dataset[split]=examples;residual[split]=res
    # Cheap failure predictors, no token-level train/dev split.
    train=dataset['train'];dev=dataset['validation'];y=np.array([e['y'] for e in train]);yd=np.array([e['y'] for e in dev])
    simple={s:np.array([e['simple'] for e in ex]) for s,ex in dataset.items()}
    module={s:np.array([e['module'] for e in ex]) for s,ex in dataset.items()}
    predictions={};models={};probe={}
    for name in ('simple','module_only','simple_module','simple_random'):
        matrices={}
        for si,s in enumerate(('train','validation')):
            if name=='simple':matrices[s]=simple[s]
            elif name=='module_only':matrices[s]=module[s]
            else:
                extra=module[s] if name=='simple_module' else np.random.default_rng(9303211+si).normal(size=module[s].shape)
                matrices[s]=np.concatenate([simple[s],extra],1)
        p,model=logistic_fit(matrices['train'],y,matrices['validation'])
        predictions[name]=p;probe[name]=dict(overall=metrics(yd,p),by_domain={d:metrics(yd[[e['dataset']==d for e in dev]],p[[e['dataset']==d for e in dev]]) for d in DATASETS})
        models[name]=model
    rng=np.random.default_rng(9303211);deltas=[]
    groups={d:sorted({e['id'] for e in dev if e['dataset']==d}) for d in DATASETS}
    indices={key:np.array([i for i,e in enumerate(dev) if e['id']==key]) for ids in groups.values() for key in ids}
    for _ in range(2000):
        ix=np.concatenate([indices[key] for ids in groups.values() for key in rng.choice(ids,len(ids),replace=True)])
        if len(set(yd[ix]))<2:continue
        deltas.append(roc_auc_score(yd[ix],predictions['simple_module'][ix])-roc_auc_score(yd[ix],predictions['simple'][ix]))
    delta=probe['simple_module']['overall']['auc']-probe['simple']['overall']['auc'];ci=np.quantile(deltas,[.025,.975]).tolist()
    dump(out/'risk.json',dict(methods=probe,module_auc_increment=delta,prompt_bootstrap_ci95=ci,passed=delta>=.02 and ci[0]>0,
        train_examples=len(train),dev_examples=len(dev),models=models))
    print('RISK',delta,ci,flush=True)
    # Residual prediction, first position only; equal residual targets for all controls.
    tr=residual['train'];va=residual['validation'];res_results=[];ridge_models={}
    for li,layer in enumerate((6,18,29)):
        yt=torch.stack([r['target'][li] for r in tr]);xt=torch.stack([r['previous'][li] for r in tr]);mean=yt.mean(0)
        m=reduced_ridge(xt,yt);ridge_models[layer]=m
        xv=torch.stack([r['previous'][li] for r in va]);yv=torch.stack([r['target'][li] for r in va]);gen=torch.Generator().manual_seed(9303216+layer)
        predictions_res=dict(zero=torch.zeros_like(yv),static=mean.expand_as(yv),previous=xv,
            ema=torch.stack([r['ema'][li] for r in va]),prompt_mean=torch.stack([r['prompt_mean'][li] for r in va]),
            shuffled_previous=xv[torch.randperm(len(xv),generator=gen)],rank4=predict(xv,m))
        per_prompt=[]
        for key in sorted({r['id'] for r in va}):
            ix=torch.tensor([i for i,r in enumerate(va) if r['id']==key]);den=float(yv[ix].square().sum())
            per_prompt.append(dict(id=key,dataset=va[int(ix[0])]['dataset'],target_energy=den,
                errors={name:float((pred[ix]-yv[ix]).square().sum()) for name,pred in predictions_res.items()}))
        overall={name:float((pred-yv).square().sum()/yv.square().sum()) for name,pred in predictions_res.items()}
        res_results.append(dict(layer=layer,relative_mse=overall,per_prompt=per_prompt));print('RESIDUAL',layer,overall,flush=True)
    torch.save(ridge_models,out/'residual_rank4.pt');dump(out/'residual.json',dict(layers=res_results,train_transitions=len(tr),dev_transitions=len(va),
        shuffled_scope='Shuffled development residuals are a diagnostic negative control with future access, not a deployable predictor.'))
    head_summary={}
    for d in ['all',*DATASETS]:
        hs=[r for r in heads if r['split']=='validation' and (d=='all' or r['dataset']==d)]
        head_summary[d]=dict(n=len(hs),**{k:float(np.mean([r[k] for r in hs])) for k in
            ('draft_correct','history_size','history_recall','frequency4096_recall','frequency16384_recall','union4096_recall')})
    dump(out/'head_recall.json',dict(summary=head_summary,rows=heads));dump(out/'frequency.json',dict(shortlist4096=order[:4096],shortlist16384=order[:16384],nonzero_tokens=len(freq)))
    dump(out/'completion.json',dict(status='complete',seconds=time.monotonic()-began))


if __name__=='__main__':main()
