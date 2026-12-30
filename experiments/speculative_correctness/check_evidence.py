"""One final consistency check of completed A and a stopping B cost gate."""
import argparse
from collections import Counter
import json
import os
import subprocess
import time
from recovery_common import ROOT, PYTHON, save, budget_usage


def read(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--state',default='a_state');p.add_argument('--cost',default='b_cost');a=p.parse_args()
    state=ROOT/'results'/a.state;cost=ROOT/'results'/a.cost
    gate=read(state/'summary.json');assert gate['stage_A_passed']
    regression=ROOT/'results'/gate['regression_run']
    rows=[json.loads(s) for s in (regression/'records.jsonl').read_text().splitlines()]
    assert len(rows)==96 and len({r['id'] for r in rows})==96
    assert all(r['reference_repeat_equal'] and r['reference_matches_old'] for r in rows)
    for r in rows:
        for method in ('row_linears:fullw8_k8','row_linears:category_k4'):
            assert r['outputs'][method]['tokens']==r['reference']['tokens']
    diagnostics=read(regression/'diagnostics.json');assert len(diagnostics)==24
    assert all(r['styles']['row_linears']['logits']['exact'] for r in diagnostics)
    assert all(v['prefix_immutable'] and v['future_clear_exact'] and v['graph_eager_logits']['exact']
               for r in diagnostics for v in r['styles'].values())
    directed=read(state/'state_tests.json');assert len(directed)==36
    assert all(r[k] for r in directed for k in ('prefix_immutable','committed_equal','next_after_rollback_equal','future_clear_exact'))
    natural=read(state/'natural_regression.json');assert len(natural)==6
    assert all(r['reference']['tokens']==r['fullw8']['tokens'] for r in natural)
    assert all(r['reference']['tokens']==r['category']['tokens'] for r in natural if 'category' in r)
    synthetic=read(state/'synthetic_eos.json');assert len(synthetic)==3
    assert all(r['actual_tokens']==r['expected_tokens'] for r in synthetic)
    records=[json.loads(s) for s in (cost/'records.jsonl').read_text().splitlines()]
    assert len(records)==48 and set(Counter(r['id'] for r in records).values())=={3}
    assert Counter(r['category'] for r in records)=={'math':24,'code':24}
    for key in {r['id'] for r in records}:
        repeated=[r for r in records if r['id']==key]
        assert {r['repeat'] for r in repeated}=={0,1,2}
        for method in repeated[0]['outputs']:
            assert all(r['outputs'][method]['tokens']==repeated[0]['outputs'][method]['tokens'] for r in repeated)
    for r in records:
        assert len(r['outputs'])==7
        ref=r['outputs']['ar']['tokens']
        assert len(ref)==64
        for name,value in r['outputs'].items():
            assert value['d_tokens']==63 and value['decode_ms']>0 and value['prefill_ms']>0
            if name!='original_fullw8_k8':assert value['tokens']==ref
    profiles=read(cost/'profiles.json');assert len(profiles)==576
    assert len({(r['id'],r['width'],r['method'],r['k'],r['anchor']) for r in profiles})==576
    assert all(len(r['trials'])==7 and r['draft_gpu_ms']>0 and r['verify_gpu_ms']>0 for r in profiles)
    summary=read(cost/'summary.json');assert summary['stop_training']
    analysis=read(cost/'paired_analysis.json')
    assert all(v['optimistic']['ci95'][1]<1 for v in analysis['cost_ceiling'].values())
    status=read(ROOT/'runs'/(a.cost+'_status.json'))
    assert status['exit_code']==0 and 'stopped_reason' not in status
    cpu=subprocess.run([PYTHON,'-m','unittest','test_recovery','-v'],cwd=ROOT,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    assert cpu.returncode==0,cpu.stdout
    usage=budget_usage(time.time());assert sum(usage.values())<=48 and usage['A']<=6 and usage['B']<=4
    result=dict(passed=True,regression_prompts=96,same_prefix_cases=24,gpu_state_cases=36,
        natural_regression_prompts=6,synthetic_eos_cases=3,cost_prompts=16,cost_repeats=3,
        gpu_component_rows=576,cpu_test_output=cpu.stdout,gpu_hours=usage,
        training_executed=False,new_final_holdout_evaluated=False,framework_executed=False,
        classification='Correctness passed in declared regression; cost ceiling stops recovery training. Trained neuron increment remains untested.')
    save(ROOT/'EVIDENCE_CHECK.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='cpu_test_output'},indent=2))


if __name__=='__main__':main()
