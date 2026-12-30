"""Pilot prompt-paired statistics; repeated timings and tokens are not independent samples."""
from collections import defaultdict
import json
import time
import numpy as np
from pilot_common import ROOT,SEED,MODEL,save,usage,earlier_usage


def summarize(path):
    records=[json.loads(s) for s in (path/'records.jsonl').read_text().splitlines()]
    groups=defaultdict(list)
    for r in records:groups[r['id']].append(r)
    ids=sorted(groups);names=list(records[0]['outputs'])
    for rows in groups.values():
        for name in names:
            assert all(r['outputs'][name]['tokens']==rows[0]['outputs'][name]['tokens'] for r in rows)
    summary={}
    for domain in ('math','code','equal_domain'):
        used=[key for key in ids if domain=='equal_domain' or groups[key][0]['category']==domain]
        domains=['math','code'] if domain=='equal_domain' else [domain]
        strata=[np.array([i for i,key in enumerate(used) if groups[key][0]['category']==c]) for c in domains]
        rng=np.random.default_rng(SEED)
        samples=[rng.choice(s,(10000,len(s)),replace=True) for s in strata]
        vals={}
        for name in names:
            v=[];p=[];total=[];d_total=[]
            for key in used:
                outputs=[r['outputs'][name] for r in groups[key]]
                v.append(np.median([x['decode_ms']/x['d_tokens'] if x['d_tokens'] else 0. for x in outputs]))
                p.append(np.median([x['prefill_ms'] for x in outputs]))
                total.append(np.median([x['prefill_ms']+x['decode_ms'] for x in outputs]))
                d_total.append(np.median([x['decode_ms'] for x in outputs]))
            vals[name]=dict(D=np.array(v),D_total=np.array(d_total),P=np.array(p),request=np.array(total))
        result={}
        for name in names:
            r={metric:float(np.mean([v[s].mean() for s in strata])) for metric,v in vals[name].items()}
            def comparison(ref):
                metric='D_total' if path.name=='natural' else 'D'
                a,b=vals[ref][metric],vals[name][metric]
                point=np.mean([a[s].mean() for s in strata])/np.mean([b[s].mean() for s in strata])
                boot=np.mean([a[s].mean(1) for s in samples],axis=0)/np.mean([b[s].mean(1) for s in samples],axis=0)
                values=dict(D_speedup=float(point),ci95=np.quantile(boot,[.025,.975]).tolist(),D_latency_reduction=1-1/float(point),cost_metric=metric)
                for key in ('P','request'):
                    aa,bb=vals[ref][key],vals[name][key]
                    pp=np.mean([aa[s].mean() for s in strata])/np.mean([bb[s].mean() for s in strata])
                    boots=np.mean([aa[s].mean(1) for s in samples],axis=0)/np.mean([bb[s].mean(1) for s in samples],axis=0)
                    values[key+'_speedup']=float(pp);values[key+'_ci95']=np.quantile(boots,[.025,.975]).tolist()
                return values
            r['versus']={ref:comparison(ref) for ref in ('ar','fullw8_k8')}
            if 'category' in name:r['versus'][name.replace('category','global')]=comparison(name.replace('category','global'))
            if name.startswith('trained_'):r['versus']['un'+name]=comparison('un'+name)
            # Count acceptance on each prompt once, not three repeated decodes.
            accepted=rounds=0;hist=defaultdict(int)
            for key in used:
                x=groups[key][0]['outputs'][name]
                accepted+=x.get('accepted',0);rounds+=x.get('rounds',0)
                for n,count in enumerate(x.get('accept_histogram',[])):hist[n]+=count
            r.update(prompts=len(used),mismatches=sum(not r['outputs'][name]['equal_ar'] for key in used for r in groups[key]),
                pooled_mean_committed_per_round=1+accepted/rounds if rounds and hist else None,
                rounds=rounds,accept_histogram=dict(hist))
            per_domain=[]
            for category in domains:
                outputs=[groups[key][0]['outputs'][name] for key in used if groups[key][0]['category']==category]
                nr=sum(x.get('rounds',0) for x in outputs)
                if nr and hist:per_domain.append(1+sum(x.get('accepted',0) for x in outputs)/nr)
            r['mean_committed_per_round']=float(np.mean(per_domain)) if per_domain else None
            r['acceptance_aggregation']='within-domain pooled rounds; equal-weight domain means in equal_domain'
            if path.name=='natural':
                outputs=[groups[key][0]['outputs'][name] for key in used]
                r.update(eos=sum(x['eos'] for x in outputs),truncated=sum(x['truncated'] for x in outputs),
                    output_tokens=[len(x['tokens']) for x in outputs])
                # All these requests finish far enough from the cap that the
                # natural runner cannot have entered its final AR-tail branch.
                # Include EOS-cropped final blocks: these are useful emitted tokens.
                per_domain_useful=[]
                if rounds and all(len(x['tokens'])<=2048-9 for x in outputs):
                    for category in domains:
                        xx=[groups[key][0]['outputs'][name] for key in used if groups[key][0]['category']==category]
                        per_domain_useful.append(sum(x['d_tokens'] for x in xx)/sum(x['rounds'] for x in xx))
                r['mean_useful_committed_per_round']=float(np.mean(per_domain_useful)) if per_domain_useful else None
            result[name]=r
        summary[domain]=result
    return dict(summary=summary,records=len(records),prompts=len(ids),
        estimator='median repeats per prompt; fixed-length comparison uses D ms/token, natural comparison uses D total ms; 10000 paired prompt bootstraps; domains equally weighted',
        development_only=True,seed_count=1)


def profile_summary(path):
    records=[json.loads(s) for s in (path/'records.jsonl').read_text().splitlines()]
    summary={}
    for domain in ('math','code'):
        selected=[r for r in records if r['category']==domain];result={}
        for method in selected[0]['outputs']:
            stages=[s for r in selected for s in r['outputs'][method]['stages']]
            if not stages:continue
            mean=lambda key:float(np.mean([s[key] for s in stages]))
            draft,verify,wall=mean('draft_gpu_ms'),mean('verify_gpu_ms'),mean('round_wall_ms')
            committed=1+mean('accepted')
            result[method]=dict(rounds=len(stages),draft_gpu_ms=draft,verify_gpu_ms=verify,
                round_wall_ms=wall,other_wall_ms=wall-draft-verify,committed_per_round=committed,
                wall_ms_per_round_committed_token=wall/committed,
                all_accept_gpu_cost_lower_bound=(draft+verify)/(int(method[-1])+1))
        summary[domain]=result
    return dict(summary=summary,prompts=len(records),profiling_only=True,
        note='instrumented times excluded from speedup; ideal GPU cost excludes host/launch and assumes full acceptance')


def eos_coverage():
    from pathlib import Path
    eos=json.loads((Path(MODEL)/'generation_config.json').read_text())['eos_token_id']
    eos=set(eos if isinstance(eos,list) else [eos]);result={}
    for n in (64,256):
        path=ROOT/f'results/performance_{n}/records.jsonl'
        if not (path.parent/'completion.json').exists():continue
        rows=[r for r in map(json.loads,path.read_text().splitlines()) if r['repeat']==0]
        result[str(n)]={}
        for domain in ('math','code'):
            selected=[r for r in rows if r['category']==domain]
            lengths=[];found=0
            for r in selected:
                tokens=r['outputs']['ar']['tokens']
                location=next((i+1 for i,t in enumerate(tokens) if t in eos),None)
                found+=location is not None;lengths.append(location if location is not None else n)
            result[str(n)][domain]=dict(prompts=len(selected),eos_within_limit=found,
                after_eos_output_positions=sum(n-i for i in lengths),
                after_eos_fraction=sum(n-i for i in lengths)/(n*len(selected)),
                mean_length_capped_at_limit=float(np.mean(lengths)))
    return dict(results=result,eos_token_ids=sorted(eos),
        note='Fixed-length runs intentionally ignore EOS; post-EOS work is not real natural-request work. This diagnostic alone does not prove the cause of timing differences.')


def main():
    out={}
    for name in ('performance_64','performance_256','natural'):
        path=ROOT/'results'/name
        if (path/'completion.json').exists():
            value=summarize(path);save(path/'analysis.json',value);out[name]=value
    profile=ROOT/'results/profile_256'
    if (profile/'completion.json').exists():save(profile/'analysis.json',profile_summary(profile))
    save(ROOT/'results/eos_coverage.json',eos_coverage())
    training={}
    for d in ('math','code'):
        for m in ('global','category'):
            p=ROOT/'training'/f'{d}_{m}'
            if (p/'completion.json').exists():training[f'{d}_{m}']=dict(completion=json.loads((p/'completion.json').read_text()),validation=json.loads((p/'bf16_validation.json').read_text()))
    save(ROOT/'summary.json',dict(results=out,training=training,gpu_hours=usage(time.time()),earlier_gpu_hours=earlier_usage(),limit=6.,final_holdout_used=False))
    for name,value in out.items():
        print(name)
        for domain in ('math','code','equal_domain'):
            r=value['summary'][domain]
            print(domain,{m:dict(D_ms=round(v['D'],4),vs_full=round(v['versus']['fullw8_k8']['D_speedup'],4),committed=v['mean_committed_per_round']) for m,v in r.items()})


if __name__=='__main__':main()
