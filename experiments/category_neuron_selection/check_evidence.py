"""Scope-specific completion checks against raw experiment artifacts."""
import json
from collections import Counter, defaultdict
from common import ROOT, CATEGORIES, save


def read(relative):return json.loads((ROOT/relative).read_text())


def main():
    freeze=read('frozen.json');test_status=read('runs/test_status.json')
    assert freeze['frozen_at']<test_status['started']<test_status['ended']
    for name in ('collect_train','screen','validation','math_k','test','quality','collect_validation','quality_code_interface'):
        status=read(f'runs/{name}_status.json')
        assert status['exit_code']==0 and 'interference' not in status,name
    assert read('confirmation_status.json')['exit_code']==0
    assert not any(read('data/overlap_audit.json')['overlaps'].values())
    test=read('data/reserved_test.json')['test'];expected={r['id']:r for r in test}
    assert len(expected)==96 and Counter(r['category'] for r in test)==Counter({c:16 for c in CATEGORIES})
    rows=[json.loads(line) for line in (ROOT/'results/test/records.jsonl').read_text().splitlines()]
    groups=defaultdict(list)
    for row in rows:
        assert row['category']==expected[row['id']]['category'] and row['all_category_masks_resident']
        groups[row['id']].append(row)
        first=set()
        for method,out in row['outputs'].items():
            assert len(out['tokens'])==64 and out['d_tokens']==63
            assert out['decode_ms']>0 and out['prefill_ms']>0
            first.add(out['tokens'][0])
            if 'rounds' in out:
                assert out['accepted']+out['rounds']+out['tail']==63
                assert sum(out['accept_histogram'])==out['rounds']
                assert sum(j*v for j,v in enumerate(out['accept_histogram']))==out['accepted']
        assert len(first)==1,'Every method must use identical full-prefill first token'
    assert set(groups)==set(expected) and len(rows)==288
    for group in groups.values():
        assert sorted(r['repeat'] for r in group)==[0,1,2]
        for method in group[0]['outputs']:
            assert all(r['outputs'][method]['tokens']==group[0]['outputs'][method]['tokens'] for r in group)
    quality=[json.loads(line) for line in (ROOT/'results/quality/records.jsonl').read_text().splitlines()]
    assert len(quality)==96 and {r['id'] for r in quality}==set(expected)
    for row in quality:
        assert set(row['outputs'])=={'ar','fullw8','global','category'}
        for out in row['outputs'].values():
            assert 1<=len(out['tokens'])<=512 and out['d_tokens']==len(out['tokens'])-1
            assert out['eos']!=out['truncated']
            if out['truncated']:assert len(out['tokens'])==512
    diagnostics=read('results/activation_diagnostics.json')
    assert len(diagnostics['records'])==48*3
    assert len(read('activations/train/complete.json')['records'])==96
    assert len(read('activations/validation/complete.json')['records'])==48
    assert read('results/test/resident_library.json')['all_category_masks_resident']
    quality_summary=read('results/quality/quality_summary.json')
    for method in quality_summary['all']:assert quality_summary['all'][method]['n']==96
    assert read('results/quality/manual_math_summary.json')['primary_unchanged']
    supplemental=[json.loads(line) for line in (ROOT/'results/quality_code_interface/records.jsonl').read_text().splitlines()]
    assert len(supplemental)==16 and {r['id'] for r in supplemental}=={r['id'] for r in test if r['category']=='code'}
    for row in supplemental:
        assert set(row['outputs'])=={'ar','fullw8','global','category'}
        for out in row['outputs'].values():
            assert 1<=len(out['tokens'])<=512 and out['d_tokens']==len(out['tokens'])-1
            assert out['eos']!=out['truncated']
            if out['truncated']:assert len(out['tokens'])==512
    assert read('results/quality_code_interface/quality_summary.json')['all']['ar']['n']==16
    result=dict(passed=True,performance_prompts=96,performance_paired_repetitions=288,
        quality_prompts=96,quality_generations=384,supplemental_code_prompts=16,supplemental_code_generations=64,training_activation_prompts=96,
        diagnostic_activation_prompts=48,all_category_masks_resident=True,
        raw_acceptance_and_length_invariants=True,full_prefill_first_token_equal=True,
        deterministic_repeats=True,policy_frozen_before_test=True,gpu_interference_detected=False,
        scope='Qwen3-8B, known six-way English task labels, one GPU C1, fixed64-token performance; separate EOS/512-token direct quality. No classifier, vLLM, throughput, broad model, strict-lossless or 2pp-quality claim.')
    save(ROOT/'EVIDENCE_CHECK.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
