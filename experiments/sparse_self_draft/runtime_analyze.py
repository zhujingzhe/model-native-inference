"""Prompt-paired analysis of the closed-loop runtime follow-up."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from probe import dump


def paired_summary(rows):
    if not rows:
        return dict(prompts=0)
    full=np.asarray([r['baseline_ms'] for r in rows])
    spec=np.asarray([r['spec_ms'] for r in rows])
    rng=np.random.default_rng(765431)
    # Resample prompts, not repeated timings, and preserve domain composition.
    strata=defaultdict(list)
    for i,r in enumerate(rows):
        strata[r['dataset']].append(i)
    indices=np.concatenate([rng.choice(v,size=(10000,len(v)),replace=True) for v in strata.values()],axis=1)
    ratios=full[indices].sum(1)/spec[indices].sum(1)
    tokens=sum(r['d_tokens'] for r in rows)
    return dict(prompts=len(rows),baseline_ms_per_token=float(full.sum()/tokens),
        spec_ms_per_token=float(spec.sum()/tokens),speedup=float(full.sum()/spec.sum()),
        speedup_ci95=np.percentile(ratios,[2.5,97.5]).tolist(),
        latency_reduction=1-float(spec.sum()/full.sum()),
        identical_prompts=sum(r['equal'] for r in rows),
        baseline_repeat_stable=sum(r['baseline_repeat_stable'] for r in rows),
        spec_repeat_stable=sum(r['spec_repeat_stable'] for r in rows))


def analyze(path):
    path=Path(path)
    assert json.loads((path/'completion.json').read_text())['status']=='complete'
    policy=json.loads((path/'frozen_policy.json').read_text())
    raw=[json.loads(s) for s in (path/'test.jsonl').read_text().splitlines()]
    grouped=defaultdict(list)
    for r in raw:
        grouped[r['id']].append(r)
    rows=[]
    for key,records in grouped.items():
        base,spec=records[0]['baseline'],records[0]['spec']
        assert len({r['repeat'] for r in records})==len(records)
        for r in records:
            assert len(r['baseline']['tokens'])==len(r['spec']['tokens'])==r['baseline']['d_tokens']+1
            s=r['spec']
            assert s['accepted']+s['rounds']+s['tail']==s['d_tokens']
            assert s['bonus']+s['rejected']==s['rounds']
        rows.append(dict(id=key,dataset=records[0]['dataset'],d_tokens=base['d_tokens'],
            baseline_ms=float(np.median([r['baseline']['decode_ms'] for r in records])),
            spec_ms=float(np.median([r['spec']['decode_ms'] for r in records])),
            equal=all(r['equal'] for r in records),
            no_eos=not any(r[label]['eos_present'] for r in records for label in ('baseline','spec')),
            baseline_repeat_stable=all(r['baseline']['tokens']==base['tokens'] for r in records),
            spec_repeat_stable=all(r['spec']['tokens']==spec['tokens'] for r in records)))
    result=dict(policy=policy,overall=paired_summary(rows),
        by_dataset={d:paired_summary([r for r in rows if r['dataset']==d]) for d in sorted({r['dataset'] for r in rows})},
        identical_subset=paired_summary([r for r in rows if r['equal']]),
        no_eos_subset=paired_summary([r for r in rows if r['no_eos']]),
        repeated_records=len(raw),per_prompt=rows)
    rounds=sum(r['spec']['rounds'] for r in raw)
    result['acceptance']=dict(rounds=rounds,
        mean_accepted_per_round=sum(r['spec']['accepted'] for r in raw)/rounds,
        bonus_fraction=sum(r['spec']['bonus'] for r in raw)/rounds,
        mean_committed_per_round=1+sum(r['spec']['accepted'] for r in raw)/rounds,
        tail_tokens=sum(r['spec']['tail'] for r in raw))
    result['eos_prompt_counts']={label:sum(any(r[label]['eos_present'] for r in rs) for rs in grouped.values())
                                for label in ('baseline','spec')}
    result['prefill_median_ms']={label:float(np.median([r[label]['prefill_ms'] for r in raw]))
                                 for label in ('baseline','spec')}
    val=json.loads((path/'validation.json').read_text())
    result['validation']={cfg:dict(
        speedup=sum(r['baseline']['decode_ms'] for r in val if r['config']==cfg)/
                sum(r['result']['decode_ms'] for r in val if r['config']==cfg),
        identical=sum(r['equal'] for r in val if r['config']==cfg)) for cfg in sorted({r['config'] for r in val})}
    profile_path=path/'stage_profiles.json'
    if profile_path.exists():
        stages=[s for p in json.loads(profile_path.read_text()) for s in p['result']['stages']]
        if stages:
            result['instrumented_rounds']=dict(count=len(stages),
                **{key:float(np.median([s[key] for s in stages])) for key in ('draft_gpu_ms','verify_gpu_ms','round_wall_ms')},
                residual_median_ms=float(np.median([s['round_wall_ms']-s['draft_gpu_ms']-s['verify_gpu_ms'] for s in stages])))
    # Verify current train/validation/test isolation by both source IDs and text.
    data=json.loads((path/'dataset.json').read_text())
    old=[r for name in ('dense_main','moe_main') for rs in json.loads((path.parent/name/'dataset.json').read_text()).values() for r in rs]
    old_keys={(r['dataset'],r['source_id']) for r in old}
    old_text={' '.join(r['prompt'].split()).casefold() for r in old}
    seen_keys,seen_text=set(),set()
    for rs in data.values():
        for r in rs:
            key=(r['dataset'],r['source_id']); text=' '.join(r['prompt'].split()).casefold()
            assert key not in old_keys|seen_keys and text not in old_text|seen_text
            seen_keys.add(key); seen_text.add(text)
    expected={r['id'] for r in data['test']}
    assert set(grouped)==expected
    repeats=1 if json.loads((path/'metadata.json').read_text())['smoke'] else 3
    assert all(len(v)==repeats for v in grouped.values())
    result['audit']=dict(disjoint_from_previous=True,validation_test_disjoint=True,
        complete_test_coverage=True,split_counts={k:dict(Counter(r['dataset'] for r in v)) for k,v in data.items()},
        policy_precedes_test=(path/'frozen_policy.json').stat().st_mtime<=(path/'test.jsonl').stat().st_mtime)
    dump(path/'runtime_analysis.json',result)
    print(path)
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_prompt','policy')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',nargs='+')
    for arg in parser.parse_args().paths:
        analyze(arg)
