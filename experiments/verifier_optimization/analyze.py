"""Separate length panels, prompt medians, domain-stratified paired bootstrap."""
import argparse
from collections import defaultdict
import json
import statistics as S
from common import ROOT, save
from analyze_cost import paired_speedup


def summarize(records):
    groups=defaultdict(list)
    for r in records:groups[(r['category'],r['id'])].append(r)
    keys=sorted(groups,key=lambda k:(k[0]!='math',k[1]))
    assert set(c for c,_ in keys)=={'math','code'}
    assert sum(c=='math' for c,_ in keys)==sum(c=='code' for c,_ in keys)
    assert all(len(rs)==3 and {r['repeat'] for r in rs}=={0,1,2} for rs in groups.values())
    methods=list(records[0]['outputs']);prompts={}
    for method in methods:
        values=[]
        for category,key in keys:
            xs=[r['outputs'][method] for r in groups[category,key]]
            values.append(dict(id=key,category=category,
                 p_ms=S.median(x['prefill_ms'] for x in xs),
                 d_ms=S.median(x['decode_ms'] for x in xs),
                 total_ms=S.median(x['decode_ms']+x['prefill_ms'] for x in xs),
                 ms_token=S.median(x['decode_ms']/x['d_tokens'] for x in xs),
                 matches_ar=all(x['equal_ar'] for x in xs),
                 repeat_stable=all(x['tokens']==xs[0]['tokens'] for x in xs)))
        prompts[method]=values
    panels={}
    for domain in ('overall','math','code'):
        ids=[i for i,(c,key) in enumerate(keys) if domain=='overall' or c==domain]
        panel={}
        for method in methods:
            selected=[prompts[method][i] for i in ids]
            rounds=sum(r['outputs'][method]['rounds'] for r in records if domain=='overall' or r['category']==domain)
            accepted=sum(r['outputs'][method]['accepted'] for r in records if domain=='overall' or r['category']==domain)
            panel[method]=dict(prompts=len(ids),mean_p_ms=S.mean(v['p_ms'] for v in selected),
                mean_d_ms=S.mean(v['d_ms'] for v in selected),mean_total_ms=S.mean(v['total_ms'] for v in selected),
                mean_ms_token=S.mean(v['ms_token'] for v in selected),
                mismatch_prompts=sum(not v['matches_ar'] for v in selected),
                repeat_unstable_prompts=sum(not v['repeat_stable'] for v in selected),
                mean_committed=1+accepted/rounds if rounds else None,
                comparisons={})
            for baseline in ('ar','native_fullw8_k8','slow_fullw8_k8','lt_fullw8_k8','lt_global75_k4','lt_global75_k8'):
                panel[method]['comparisons'][baseline]={metric:paired_speedup(
                    [prompts[baseline][i][metric] for i in ids],[prompts[method][i][metric] for i in ids],
                    stratified=domain=='overall') for metric in ('d_ms','total_ms')}
        panels[domain]=panel
    return dict(panels=panels,per_prompt=prompts,bootstrap_replicates=10000,
                timing_repeats=3,independent_holdout=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    out=ROOT/'results'/a.run
    records=[json.loads(s) for s in (out/'records.jsonl').read_text().splitlines()]
    done=json.loads((out/'completion.json').read_text());assert len(records)==done['records']==48
    result=summarize(records);save(out/'summary.json',result)
    for name,values in result['panels']['overall'].items():
        print(name,round(values['mean_ms_token'],4),values['comparisons']['ar']['d_ms'],flush=True)


if __name__=='__main__':main()
