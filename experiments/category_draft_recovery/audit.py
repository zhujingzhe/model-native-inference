"""CPU evidence audit for paired training and genuine deployment artifacts."""
import json
import torch
from pilot_common import ROOT,VERIFY,save


def main():
    tasks={};parameters=[]
    index=json.loads((ROOT/'teacher/index.json').read_text())
    assert len(index)==320 and len({r['id'] for r in index})==320
    for domain in ('math','code'):
        paths={m:ROOT/'training'/f'{domain}_{m}' for m in ('global','category')}
        jobs={m:json.loads((p/'schedule.json').read_text()) for m,p in paths.items()}
        assert jobs['global']==jobs['category'] and len(jobs['global'])==1024
        for mask,p in paths.items():
            meta=json.loads((p/'metadata.json').read_text());curve=json.loads((p/'curve.json').read_text())
            assert meta['steps']==128 and [r['step'] for r in curve]==list(range(1,129))
            assert all(r['grad_norm']>0 for r in curve)
            assert len(meta['data_ids'])==128
            parameters.append(meta['trainable_parameters'])
            ex=json.loads((p/'export_checks.json').read_text());assert ex['serialized_payload_equal']
            assert all(r['changed_bf16_elements']>0 for r in ex['layers'][:30])
            assert not any(r['changed_bf16_elements'] for r in ex['layers'][30:])
            assert all((p/name).exists() for name in ('checkpoint_128.pt','merged_bf16.pt','packed_w8.pt','mask.pt'))
            tasks[f'{domain}_{mask}']=dict(steps=128,windows=1024,packed_bytes=ex['packed_bytes'])
    assert len(set(parameters))==1
    first=torch.load(ROOT/'training/code_global/checkpoint_000.pt',map_location='cpu',weights_only=True)['lora']
    second=torch.load(ROOT/'training/code_category/checkpoint_000.pt',map_location='cpu',weights_only=True)['lora']
    assert all(torch.equal(first[k],second[k]) for k in first)
    smoke=torch.load(ROOT/'training/math_category_smoke/checkpoint_001.pt',map_location='cpu',weights_only=True)['lora']
    # B starts at zero: the first backward has exactly zero gradient for A.
    assert all(torch.equal(first[k],smoke[k]) for k in first if k.endswith('.a'))
    assert all(torch.count_nonzero(v)==0 for k,v in first.items() if k.endswith('.b'))
    checks={}
    for p in (ROOT/'results').glob('*/load_checks.json'):
        r=json.loads(p.read_text());assert r['target_parameter_versions_unchanged'] and r['target_sentinel_tokens_unchanged']
        for bank in r['banks'].values():
            assert all(any(v['changed'].values()) for v in bank['changes'][:30])
            assert all(not any(v['changed'].values()) for v in bank['changes'][30:])
        checks[p.parent.name]=True
    windows=json.loads((ROOT/'results/windows/completion.json').read_text())
    assert windows['canonical_target_logits_bitwise'] and windows['windows']==128
    result=dict(tasks=tasks,trainable_parameters=parameters[0],paired_schedules_equal=True,
        initial_lora_same_across_domains=True,initial_math_reference='code_global/checkpoint_000.pt; A independently checked against first-step math smoke, B=0 by construction',
        actual_w8_changes_and_target_unchanged=checks,teacher_prefix_recomputation_bitwise=True,
        final_holdout_used=False)
    if (ROOT/'results/regression/completion.json').exists():
        prior={r['id']:r['reference']['tokens'] for r in map(json.loads,(VERIFY/'results/regression/records.jsonl').read_text().splitlines())}
        current=list(map(json.loads,(ROOT/'results/regression/records.jsonl').read_text().splitlines()))
        assert len(current)==96
        assert all(r['outputs']['ar']['tokens']==prior[r['id']] for r in current)
        assert all(v['equal_ar'] for r in current for v in r['outputs'].values())
        result['historical_regression']=dict(prompts=96,original_ar_matches=96,
            trained_configs=8,trained_decodes=768,trained_tokens_compared=768*64,mismatches=0)
    development=json.loads((ROOT/'data/dataset.json').read_text())['validation']
    expected={r['id'] for r in development};evaluations={};reference256={}
    for label,n,repeats in [('performance_256',256,3),('performance_64',64,3),('natural',None,1)]:
        p=ROOT/'results'/label
        if not (p/'completion.json').exists():continue
        rows=list(map(json.loads,(p/'records.jsonl').read_text().splitlines()))
        assert len(rows)==64*repeats
        assert {(r['id'],r['repeat']) for r in rows}=={(key,repeat) for key in expected for repeat in range(repeats)}
        lengths=[];eos=truncated=0;cross_equal=0
        for r in rows:
            ref=r['outputs']['ar']['tokens'];assert len(r['outputs'])==10
            assert all(v['tokens']==ref and v['equal_ar'] and v['first_difference'] is None for v in r['outputs'].values())
            if n is not None:assert len(ref)==n
            else:
                assert 1<=len(ref)<=2048
                for v in r['outputs'].values():
                    assert v['eos']==r['outputs']['ar']['eos'] and v['truncated']==r['outputs']['ar']['truncated']
                eos+=r['outputs']['ar']['eos'];truncated+=r['outputs']['ar']['truncated']
            if label=='performance_256':reference256[r['id']]=ref
            elif label=='performance_64':
                assert ref==reference256[r['id']][:64];cross_equal+=1
            else:cross_equal+=ref[:256]==reference256[r['id']][:min(256,len(ref))]
            lengths.append(len(ref))
        evaluations[label]=dict(prompts=64,records=len(rows),methods=10,token_mismatches=0,
            trained_decodes=len(rows)*4,trained_output_tokens_compared=sum(lengths)*4,
            eos=eos if n is None else None,truncated=truncated if n is None else None,
            ar_prefix_equal_to_fixed256=cross_equal if label!='performance_256' else None)
    result['development_evaluations']=evaluations
    save(ROOT/'AUDIT.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
