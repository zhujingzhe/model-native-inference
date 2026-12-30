"""Read-only raw-result checks; write one evidence inventory after completed runs."""
import json
import math
import os
import subprocess
import sys
from common import ROOT, PREVIOUS, save, regression_rows


def jsonl(path):return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    result=ROOT/'results'
    same_prefix=json.loads((result/'real_lt/records.json').read_text())
    same_prefix=[r for r in same_prefix if r['style']=='selective_lt']
    assert len(same_prefix)==8
    assert all(r['exact'] and r['kv_exact'] and r['history_immutable'] and r['max_abs']==0 for r in same_prefix)
    old={r['id']:r for r in jsonl(PREVIOUS/'results/a_regression_resume2/records.jsonl')}
    rows=jsonl(result/'regression/records.jsonl')
    assert len(rows)==96 and {r['id'] for r in rows}=={r['id'] for r in regression_rows()}
    for row in rows:
        ref=row['reference']['tokens'];assert len(ref)==64 and ref==old[row['id']]['reference']['tokens']
        assert row['ar_repeat_equal']
        assert all(v['tokens']==ref for v in row['outputs'].values())
    states=json.loads((result/'state/state_tests.json').read_text())
    assert len(states)==36
    for r in states:
        assert all(r[k] for k in ('prefix_immutable','committed_equal','next_after_rollback_equal','future_clear_exact'))
    natural=json.loads((result/'state/natural.json').read_text());assert len(natural)==6
    for r in natural:
        ref=r['reference']['tokens'];assert r['fullw8']['tokens']==ref
        if 'category75' in r:assert r['category75']['tokens']==ref
        assert len(ref)<=2048 and r['reference']['eos'] and not r['reference']['truncated']
    synthetic=json.loads((result/'state/synthetic_eos.json').read_text());assert len(synthetic)==3
    assert all(r['actual']==r['expected'] and r['actual'][-1]==r['eos_token'] for r in synthetic)
    panels={}
    for n in (64,256):
        records=jsonl(result/f'perf{n}/records.jsonl');assert len(records)==48
        ids={r['id'] for r in records};assert len(ids)==16
        for key in ids:assert sorted(r['repeat'] for r in records if r['id']==key)==[0,1,2]
        for r in records:
            ref=r['outputs']['ar']['tokens'];assert len(ref)==n
            for name,v in r['outputs'].items():
                assert len(v['tokens'])==n and v['d_tokens']==n-1
                assert v['prefill_ms']>0 and v['decode_ms']>0
                if name!='native_fullw8_k8':assert v['tokens']==ref,(n,r['id'],name)
        summary=json.loads((result/f'perf{n}/summary.json').read_text())
        assert all(v['repeat_unstable_prompts']==0 for v in summary['panels']['overall'].values())
        panels[str(n)]=dict(records=len(records),prompts=len(ids),
                            native_fast_mismatch_prompts=summary['panels']['overall']['native_fullw8_k8']['mismatch_prompts'])
    costs=json.loads((result/'cost_gate/profiles.json').read_text())
    assert len(costs)==96 and len({r['id'] for r in costs})==16
    assert len({(r['id'],r['k'],r['anchor']) for r in costs})==96
    assert {(r['k'],r['anchor']) for r in costs}=={(k,a) for k in (4,8) for a in (0,32,64)}
    for r in costs:
        assert math.isclose(r['optimistic_ms_per_token'],(r['draft_gpu_ms']+r['verify_gpu_ms'])/(r['k']+1))
        assert len(r['trials'])==7 and r['draft_gpu_ms']>0 and r['verify_gpu_ms']>0
    runs=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*_status.json')]
    assert all('ended' in r and r['exit_code']==0 and 'stopped_reason' not in r for r in runs)
    tests=[]
    for args in (['-m','unittest','test_projections','-v'],
                 ['-m','unittest','discover','-s',str(PREVIOUS),'-p','test_recovery.py','-v']):
        p=subprocess.run([sys.executable,*args],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
        assert p.returncode==0,p.stderr
        tests.append(dict(command=[sys.executable,*args],stdout=p.stdout,stderr=p.stderr,exit_code=p.returncode))
    save(ROOT/'EVIDENCE_CHECK.json',dict(passed=True,regression_prompts=96,regression_draft_configs=3,
         directed_state_tests=36,natural_regression_prompts=6,synthetic_eos_tests=3,
         same_prefix_exact_cases=8,cost_profiles=len(costs),cpu_test_runs=tests,timing=panels,completed_runs=len(runs),
         scope='historical regression and development performance only; no independent final holdout, no universal proof'))
    print('Evidence checks passed')


if __name__=='__main__':main()
