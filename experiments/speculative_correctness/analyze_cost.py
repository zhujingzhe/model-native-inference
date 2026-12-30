"""Prompt-paired cost and timing evidence, never repeats-as-independent samples."""
import argparse
import json
import statistics
import numpy as np
from recovery_common import ROOT, save


def paired_speedup(base, candidate, seed=100240, stratified=True):
    base=np.asarray(base,dtype=float);candidate=np.asarray(candidate,dtype=float)
    assert base.shape==candidate.shape and np.all(candidate>0)
    rng=np.random.default_rng(seed)
    # Inputs are ordered math first then code, equal group sizes.
    if stratified:
        mid=len(base)//2;assert len(base)%2==0
        ids=np.concatenate([rng.integers(0,mid,(10000,mid)),rng.integers(mid,len(base),(10000,mid))],axis=1)
    else:
        ids=rng.integers(0,len(base),(10000,len(base)))
    ratios=base[ids].mean(1)/candidate[ids].mean(1)
    return dict(speedup=float(base.mean()/candidate.mean()),
        latency_reduction=float(1-candidate.mean()/base.mean()),
        ci95=np.quantile(ratios,[.025,.975]).tolist(),prompts=len(base),
        bootstrap_unit='prompt, stratified math/code' if stratified else 'prompt')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    out=ROOT/'results'/a.run
    records=[json.loads(s) for s in (out/'records.jsonl').read_text().splitlines()]
    profiles=json.loads((out/'profiles.json').read_text())
    rows=sorted({(r['category'],r['id']) for r in records},key=lambda x:(x[0]!='math',x[1]))
    methods=list(records[0]['outputs']);timings={}
    for m in methods:
        timings[m]=[statistics.median(r['outputs'][m]['decode_ms']/63 for r in records if r['id']==key) for _,key in rows]
    comparisons={m:{ref:paired_speedup(timings[ref],values) for ref in ('ar','original_fullw8_k8','repaired_fullw8_k8')}
                 for m,values in timings.items()}
    domains={}
    for category in ('math','code'):
        selected=[i for i,(c,_) in enumerate(rows) if c==category]
        domains[category]={m:{ref:paired_speedup([timings[ref][i] for i in selected],
            [values[i] for i in selected],stratified=False) for ref in ('ar','original_fullw8_k8','repaired_fullw8_k8')}
            for m,values in timings.items()}
    costs={}
    for k in (4,8):
        per_prompt=[statistics.mean(x['optimistic_ms_per_token'] for x in profiles
                    if x['id']==key and x['method']=='category' and x['width']==75 and x['k']==k) for _,key in rows]
        verify_only=[statistics.mean(x['verification_only_ms_per_token'] for x in profiles
                    if x['id']==key and x['method']=='category' and x['width']==75 and x['k']==k) for _,key in rows]
        costs[str(k)]=dict(optimistic=paired_speedup(timings['original_fullw8_k8'],per_prompt),
            optimistic_vs_ar=paired_speedup(timings['ar'],per_prompt),
            verification_only=paired_speedup(timings['original_fullw8_k8'],verify_only),
            ideal_gpu_ms_per_token=statistics.mean(per_prompt),verify_gpu_ms_per_token=statistics.mean(verify_only),
            max_draft_ms_per_draft_token_to_match_ar=(statistics.mean(timings['ar'])-statistics.mean(verify_only))*(k+1)/k,
            caveat='Separate GPU spans with zero CPU/tail and perfect acceptance: optimistic empirical model, not measured deployment speedup.')
    result=dict(timing=comparisons,per_domain_timing=domains,cost_ceiling=costs,
        per_prompt_ms_per_token={m:dict(zip([key for _,key in rows],v)) for m,v in timings.items()},
        timing_repeats=3,quality_heldout_used=False,
        correct_target_scope='row_linears candidates tested against q1 AR; original_fullw8 may differ and is only the retained fast performance control')
    save(out/'paired_analysis.json',result)
    print(json.dumps(costs,indent=2))


if __name__=='__main__':main()
