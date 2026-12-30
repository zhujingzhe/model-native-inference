"""Post-hoc reporting only: no new policy search or model execution."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pilot import dump, stats


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted, last = {}, 0.0
    for i, name in enumerate(ordered):
        last = max(last, min(1.0, pvalues[name]*(len(ordered)-i)))
        adjusted[name] = last
    return adjusted


def analyze(path):
    path = Path(path)
    summary = json.loads((path/'summary.json').read_text())
    policy = json.loads((path/'frozen_policy.json').read_text())
    data = json.loads((path/'dataset.json').read_text())
    rows = json.loads((path/'test.json').read_text())
    prompts = {r['id']:r for r in data['test_a']+data['test_b']}
    names = list(summary['metrics'])
    summary['per_language'] = {g:{n:stats([r for r in rows if r['language']==g],n) for n in names}
                               for g in ('en','zh')}
    summary['per_depth'] = {str(g):{n:stats([r for r in rows if r['steps']==g],n) for n in names}
                            for g in (1,2,4,8)}
    summary['gate_activation_rates'] = {n:sum(r[n+'_active'] for r in rows)/len(rows)
                                        for n in names if n.endswith(('_confidence','_module'))}
    summary['format_repairs'] = {n:sum(not r['baseline']['valid_digit'] and r[n]['correct'] for r in rows)
                                 for n in names}
    summary['correct_answer_logp_changes'] = {n:dict(
        mean=float(np.mean([r[n]['logp']-r['baseline']['logp'] for r in rows])),
        fraction_positive=float(np.mean([r[n]['logp']>r['baseline']['logp'] for r in rows]))) for n in names}
    summary['selected'] = {f:{k:v for k,v in p.items() if k!='channels'} for f,p in policy['selected'].items()}
    summary['selection_accuracy'] = {}
    for split, filename in [('calibration','calibration.json'),('validation','validation.json')]:
        records=json.loads((path/filename).read_text())
        summary['selection_accuracy'][split] = {'n':len(records),'baseline':sum(r['baseline']['correct'] for r in records)}
        for family,p in policy['selected'].items():
            key=p['name'] if split=='calibration' else family
            summary['selection_accuracy'][split][family]=sum(r[key]['correct'] for r in records)
    cases={}
    for name in ('causal_uniform','causal_module','random_uniform','magnitude_uniform'):
        cases[name]={}
        for repair in (True,False):
            matched=[r for r in rows if r[name]['correct']==repair and r['baseline']['correct']!=repair]
            cases[name]['repairs' if repair else 'regressions']=[{
                'id':r['id'],'task':r['task'],'language':r['language'],'steps':r['steps'],
                'prompt':prompts[r['id']]['prompt'],'answer':r['answer'],
                'baseline':r['baseline'],'intervention':r[name]} for r in matched[:8]]
    dump(path/'case_studies.json',cases)
    attribution=np.load(path/'attribution.npz')
    ex=attribution['exposures'].sum(0)
    width=summary['metadata']['width']
    score=attribution['scores'].reshape(-1,len(ex),width)
    mean=score.sum(0)/np.maximum(ex[:,None],1)
    variance=np.maximum(0,(score*score).sum(0)/np.maximum(ex[:,None],1)-mean*mean)
    se=np.sqrt(variance/np.maximum(ex[:,None]-1,1))
    with (path/'causal_candidate_neurons.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['layer_one_based','expert_zero_based','channel_zero_based','discovery_exposure',
                         'mean_gain_derivative','standard_error','fallback_to_magnitude','gain'])
        for e,channels in enumerate(policy['selected']['causal']['channels']):
            for c in channels:
                writer.writerow([policy['layer']+1,e if len(ex)>1 else '',c,int(ex[e]),
                                 float(mean[e,c]),float(se[e,c]),bool(ex[e]<4),policy['selected']['causal']['gain']])
    dump(path/'analysis.json',summary)
    print(path)
    for n,m in summary['metrics'].items():
        print(f"{n:24} {m['correct']:3}/{m['n']}  delta={m['delta_pp']:+.3f}pp "
              f"repairs={m['repaired']} broken={m['broken']} p={m['mcnemar_exact_p']:.5g}")
    print('selected',summary['selected'])
    print('A/B', {s:{n:m['correct'] for n,m in d.items()} for s,d in summary['per_split'].items()})
    print('direct comparisons',summary['direct_comparisons'])
    print('fallback fraction',summary['causal_fallback_coordinate_fraction'])
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('directories',nargs='+')
    args=p.parse_args()
    results={Path(d).name:analyze(d) for d in args.directories}
    if len(results)==2:
        primary={model+'/'+control:s['direct_comparisons']['causal_vs_'+control+'_uniform']['mcnemar_exact_p']
                 for model,s in results.items() for control in ('random','magnitude')}
        adjusted=holm(primary)
        combined=dict(primary_unadjusted=primary,primary_holm_adjusted=adjusted,
                      criterion='causal uniform vs random/magnitude uniform; 2 models x 2 comparisons')
        dump(Path(args.directories[0]).parent/'v3_primary_comparisons.json',combined)
        print('PRIMARY HOLM',adjusted)


if __name__=='__main__':
    main()
