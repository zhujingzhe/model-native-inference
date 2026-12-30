"""Read-only raw-data analysis; writes only a new named followup summary."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

import numpy as np

ROOT=Path(__file__).resolve().parent/'results/framework_followup_20260930'


def load(name,file):return json.loads((ROOT/name/file).read_text())


def profiling(name):
    status=load(name,'proposer_status.json')[0]
    stages=defaultdict(list)
    for r in status['stages']:
        ids=r.get('req_ids',[r.get('req_id','')])
        if any(s.startswith('warm-') for s in ids):continue
        stage=r['stage']
        if stage=='execute_model':
            stage+=':verify' if r['speculative_lengths'] else ':prefill_or_tail'
        stages[stage].append(r)
    out={k:dict(count=len(v),gpu_stream_total_ms=sum(r['gpu_stream_ms'] for r in v),
        gpu_stream_median_ms=statistics.median(r['gpu_stream_ms'] for r in v)) for k,v in stages.items()}
    rounds=[r for r in status['rounds'] if not r['req_id'].startswith('warm-')]
    observed=[r for r in rounds if 'accepted_draft_tokens' in r]
    out['proposal']=dict(count=len(rounds),observed_verifications=len(observed),
        mean_committed=statistics.mean(r['committed_after_verification'] for r in observed) if observed else None,
        median_host_fields={k:statistics.median(r[k] for r in rounds) for k in
            ('gather_host_enqueue_ms','draft_host_enqueue_ms','tolist_host_wait_ms','host_wall_ms')})
    out['notes']='Diagnostic spans only. sample_tokens contains proposal stages; CPU waits overlap GPU. No additive CPU+GPU attribution.'
    return out


def metrics(records):
    groups=defaultdict(list)
    for r in records:groups[r['id']].append(r)
    gaps=[];max_gaps=[]
    for r in records:
        a=r['arrival_seconds'];g=[1000*(y-x) for x,y in zip(a,a[1:]) if y>x]
        gaps+=g;max_gaps.append(max(g,default=0))
    return dict(prompts=len(groups),records=len(records),
        total_ms=statistics.mean(statistics.median(r['total_ms'] for r in rs) for rs in groups.values()),
        d_ms_per_token=statistics.mean(statistics.median(r['decode_ms']/r['d_tokens'] for r in rs) for rs in groups.values()),
        ttft_prompt_median_p50_ms=statistics.median(statistics.median(r['prefill_ms'] for r in rs) for rs in groups.values()),
        positive_chunk_gap_p95_ms=float(np.percentile(gaps,95)) if gaps else 0,
        request_max_chunk_gap_p50_ms=statistics.median(max_gaps),
        repeat_stable=sum(all(r['tokens']==rs[0]['tokens'] for r in rs) for rs in groups.values()))


def comparison(base,name):
    a=load(base,'records.json');b=load(name,'records.json')
    return compare_records(a,b,base,name)


def compare_records(a,b,base,name):
    ag=defaultdict(list);bg=defaultdict(list)
    for r in a:ag[r['id']].append(r)
    for r in b:bg[r['id']].append(r)
    assert ag.keys()==bg.keys()
    pairs=[]
    for key in sorted(ag):
        ar,br=ag[key],bg[key]
        assert len({r['d_tokens'] for r in ar+br})==1
        pairs.append(dict(id=key,dataset=ar[0]['dataset'],
            a=statistics.median(r['total_ms'] for r in ar),b=statistics.median(r['total_ms'] for r in br),
            equal=all(r['tokens']==ar[0]['tokens'] for r in ar+br)))
    av=np.array([r['a'] for r in pairs]);bv=np.array([r['b'] for r in pairs]);strata=defaultdict(list)
    for i,r in enumerate(pairs):strata[r['dataset']].append(i)
    rng=np.random.default_rng(20260930)
    idx=np.concatenate([rng.choice(v,(10000,len(v))) for v in strata.values()],axis=1)
    ratios=av[idx].sum(1)/bv[idx].sum(1)
    return dict(base=base,candidate=name,base_metrics=metrics(a),candidate_metrics=metrics(b),
        speedup=float(av.sum()/bv.sum()),total_latency_reduction=1-float(bv.sum()/av.sum()),
        prompt_bootstrap_ci95=np.percentile(ratios,[2.5,97.5]).tolist(),
        identical_prompts=sum(r['equal'] for r in pairs),per_prompt=pairs,
        scope='existing development prompts; CI excludes cross-process/time uncertainty')


def confirmation():
    original=[];candidate=[];blocks=[]
    for block in (1,2,3):
        old=f'b{block}_original';new=f'b{block}_attention'
        for name in (old,new):assert load(name,'completion.json')['status']=='complete'
        original+=load(old,'records.json');candidate+=load(new,'records.json')
        value=comparison(old,new);value.pop('per_prompt');blocks.append(value)
    primary=compare_records(original,candidate,'original_three_processes','attention_three_processes')
    result=dict(primary=primary,blocks=blocks,controls={})
    for name in ('native32','dflash32'):
        result['controls'][name]=compare_records(load(name,'records.json'),candidate,name,'attention_three_processes')
    return result


def quality():
    rows={}
    for name in ('quality_original','quality_attention'):
        assert load(name,'completion.json')['status']=='complete'
        rows[name]=[json.loads(line) for line in (ROOT/name/'records.jsonl').read_text().splitlines()]
        assert len(rows[name])==112 and len({r['id'] for r in rows[name]})==112
        assert all(r['correct']==bool(r['parsed_correct'] and r['eos']) for r in rows[name])
    a={r['id']:r for r in rows['quality_original']};b={r['id']:r for r in rows['quality_attention']}
    assert a.keys()==b.keys()
    changes=[]
    for key,old in a.items():
        new=b[key]
        assert (old['gold'],old['kind'])==(new['gold'],new['kind'])
        if old['tokens']!=new['tokens']:
            prefix=next((i for i,(x,y) in enumerate(zip(old['tokens'],new['tokens'])) if x!=y),min(len(old['tokens']),len(new['tokens'])))
            changes.append(dict(id=key,first_divergence=prefix,original_correct=old['correct'],candidate_correct=new['correct'],
                original_tokens=len(old['tokens']),candidate_tokens=len(new['tokens'])))
    return dict(n=112,scope='existing112 development regression, original frozen parser; NOT independent quality acceptance',
        summaries={name:dict(correct=sum(r['correct'] for r in rs),eos=sum(r['eos'] for r in rs),truncated=sum(r['truncated'] for r in rs)) for name,rs in rows.items()},
        identical_prompts=sum(a[k]['tokens']==b[k]['tokens'] for k in a),
        repairs=[k for k in a if not a[k]['correct'] and b[k]['correct']],
        new_errors=[k for k in a if a[k]['correct'] and not b[k]['correct']],changes=changes,
        quality_2pp_proven=False,strict_lossless_proven=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--profile');p.add_argument('--base');p.add_argument('--candidate')
    p.add_argument('--confirmation',action='store_true')
    p.add_argument('--quality',action='store_true')
    p.add_argument('--out',required=True);args=p.parse_args()
    value=quality() if args.quality else confirmation() if args.confirmation else profiling(args.profile) if args.profile else comparison(args.base,args.candidate)
    out=ROOT/args.out;assert not out.exists(),out
    out.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k!='per_prompt'},indent=2))


if __name__=='__main__':main()
