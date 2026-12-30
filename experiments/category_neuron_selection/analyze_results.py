"""Prompt-level paired statistics; repeated timings are not extra samples."""
import argparse
from collections import defaultdict
import json
import numpy as np
from common import ROOT, CATEGORIES, MODEL, save
from pathlib import Path


def prefix(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b))


def eos_trim(tokens,eos):
    for i,t in enumerate(tokens):
        if t in eos:return tokens[:i+1]
    return tokens


def summarize(records):
    eos=json.loads((Path(MODEL)/'generation_config.json').read_text())['eos_token_id']
    eos=set(eos if isinstance(eos,list) else [eos])
    by_width=defaultdict(list)
    for r in records:by_width[str(r['width'])].append(r)
    result={}
    for width,rs in by_width.items():
        domains={}
        for domain in ('all',*CATEGORIES):
            rr=[r for r in rs if domain=='all' or r['category']==domain]
            if not rr:continue
            groups=defaultdict(list)
            for r in rr:groups[r['id']].append(r)
            # Extra K8 methods exist only for the frozen math secondary study.
            methods=sorted(set.intersection(*(set(r['outputs']) for r in rr)));names=list(groups)
            # Each row of times is one prompt's median across repetitions.
            times={m:np.array([np.median([r['outputs'][m]['decode_ms'] for r in groups[key]]) for key in names]) for m in methods}
            totals={m:np.array([np.median([r['outputs'][m]['decode_ms']+r['outputs'][m]['prefill_ms'] for r in groups[key]]) for key in names]) for m in methods}
            rng=np.random.default_rng(100143)
            strata=[[i for i,key in enumerate(names) if groups[key][0]['category']==c] for c in CATEGORIES]
            samples=np.concatenate([rng.choice(s,size=(2000,len(s)),replace=True) for s in strata if s],axis=1)
            stats={}
            for method in methods:
                outputs=[r['outputs'][method] for r in rr]
                rounds=sum(o.get('rounds',0) for o in outputs);accepted=sum(o.get('accepted',0) for o in outputs)
                refs=[m for m in ('ar','global','global_k8','global_route','fullw8_k8','direct_global','direct_fullw8') if m in methods]
                comparisons={}
                for ref in refs:
                    speed=times[ref].sum()/times[method].sum()
                    boot=times[ref][samples].sum(1)/times[method][samples].sum(1)
                    comparisons[ref]=dict(speedup=float(speed),latency_reduction=1-1/float(speed),
                        speedup_ci95=np.quantile(boot,[.025,.975]).tolist(),
                        total_speedup=float(totals[ref].sum()/totals[method].sum()),
                        mean_saved_ms=float(np.mean(times[ref]-times[method])))
                first=[groups[key][0] for key in names]
                stats[method]=dict(n_prompts=len(names),n_measurements=len(rr),mean_decode_ms=float(times[method].mean()),
                    mean_total_ms=float(totals[method].mean()),mean_committed=(accepted+rounds)/rounds if rounds else None,
                    rounds=rounds,accepted=accepted,comparisons=comparisons,
                    exact_sequence_vs_ar=sum(r['outputs'][method]['tokens']==r['outputs']['ar']['tokens'] for r in first),
                    exact_trimmed_sequence_vs_ar=sum(eos_trim(r['outputs'][method]['tokens'],eos)==eos_trim(r['outputs']['ar']['tokens'],eos) for r in first),
                    eos_within_fixed_budget=sum(any(t in eos for t in r['outputs'][method]['tokens']) for r in first),
                    mean_tokens_until_eos_or_cap=float(np.mean([len(eos_trim(r['outputs'][method]['tokens'],eos)) for r in first])),
                    mean_prefix_fraction_vs_ar=float(np.mean([prefix(r['outputs'][method]['tokens'],r['outputs']['ar']['tokens'])/len(r['outputs']['ar']['tokens']) for r in first])),
                    repeat_stable=sum(all(r['outputs'][method]['tokens']==group[0]['outputs'][method]['tokens'] for r in group) for group in groups.values()))
            domains[domain]=stats
        result[width]=domains
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--select',action='store_true');a=p.parse_args()
    folder=ROOT/'results'/a.out;assert (folder/'complete.json').exists()
    rows=[json.loads(line) for line in (folder/'records.jsonl').read_text().splitlines()]
    result=summarize(rows);save(folder/'summary.json',result)
    if a.out=='test':
        freeze=json.loads((ROOT/'frozen.json').read_text());policy=freeze['math_secondary']
        aliases={'category_k4':'category','global_k4':'global'}
        projected=[]
        for r in rows:
            methods={m:r['outputs'][m] for m in ('ar','fullw8_k8')}
            for name,key in (('category_route','chosen_category'),('global_route','chosen_global')):
                selected=policy[key] if r['category']=='math' else 'fullw8_k8'
                methods[name]=r['outputs'][aliases.get(selected,selected)]
            projected.append(dict(r,outputs=methods))
        save(folder/'routing_policy_estimate.json',dict(summary=summarize(projected),frozen_policy=policy,
            note='Projection using frozen per-category actions and already measured timings, NOT another serving run. Math uses dev-selected policy; all other tasks full-W8 K8. No hindsight mask selection or classifier cost included.'))
    for width,domains in result.items():
        for method,s in domains['all'].items():
            print(width,method,round(s['mean_decode_ms'],3),'commit',s['mean_committed'],
                'vs global',s['comparisons'].get('global',{}).get('speedup'),'exact',s['exact_sequence_vs_ar'])
    if a.select:
        candidates=[(s['comparisons']['global']['speedup'],float(w),m) for w,d in result.items() for m,s in d['all'].items() if m in ('category','blend')]
        best=max(candidates)
        save(ROOT/'development_choice.json',dict(width=best[1],variant=best[2],screen_speedup_vs_global=best[0],
            selection='largest aggregate D speedup versus matched global, on 12 development prompts only; needs independent confirmation'))
        print('DEVELOPMENT CHOICE',best)


if __name__=='__main__':main()
