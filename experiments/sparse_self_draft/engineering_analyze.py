"""Version comparison and frozen fresh-test audit; consumes completed artifacts."""
import json
from pathlib import Path

from probe import dump


ROOT=Path(__file__).parent
RESULTS=ROOT/'results'


def read(path):
    return json.loads(path.read_text())


def main():
    versions={}
    final={}
    for model in ('dense','moe'):
        expected=None
        versions[model]={}
        for version,suffix in [('v0','runtime_main'),('v1','engineering_v1'),('v2','engineering_v2')]:
            path=RESULTS/f'{model}_{suffix}'
            assert read(path/'completion.json')['status']=='complete'
            ids=[r['id'] for r in read(path/'dataset.json')['test']]
            if expected is None:
                expected=ids
            assert ids==expected
            versions[model][version]=read(path/'runtime_analysis.json')['overall']
        path=RESULTS/f'{model}_engineering_w8_fresh'
        assert read(path/'completion.json')['status']=='complete'
        meta=read(path/'metadata.json')
        policy=read(path/'frozen_policy.json')
        source=ROOT/policy['source']
        selected=read(source)
        source_meta=read(source.parent/'metadata.json')
        assert not meta['code_dirty']
        assert all(policy[k]==selected[k] for k in ('name','action','k'))
        for field in ('model','backend','rate','rescue','tokens','draft_bits','fused_norms','fast_attention'):
            assert meta[field]==source_meta[field],field
        layers=36 if model=='dense' else 48
        assert meta['quant_layers']==source_meta.get('quant_layers',layers)
        diagnostic=read(path/'runtime_numerics.json')
        for field in ('forced_trace_reproduced','all_committed_prefixes_unchanged','all_cleared_future_logits_exact'):
            assert diagnostic[field],field
        final[model]=dict(analysis=read(path/'runtime_analysis.json'),metadata=meta,
            completion=read(path/'completion.json'),numerical_audit={k:v for k,v in diagnostic.items() if k not in ('tokens','steps')})
    data=read(RESULTS/'engineering_holdout/dataset.json')
    sampling=read(RESULTS/'engineering_holdout/dataset.sampling.json')
    excluded_keys,excluded_text=set(),set()
    for file in sampling['excluded_manifests']:
        for rows in read(Path(file)).values():
            for row in rows:
                excluded_keys.add((row['dataset'],row['source_id']))
                excluded_text.add(' '.join(row['prompt'].split()).casefold())
    seen=set()
    for row in data['test']:
        key=(row['dataset'],row['source_id'])
        assert key not in excluded_keys|seen
        assert ' '.join(row['prompt'].split()).casefold() not in excluded_text
        seen.add(key)
    assert len(seen)==32
    for model in final:
        assert read(RESULTS/f'{model}_engineering_w8_fresh/dataset.json')==data
    summary=dict(versions=versions,fresh=final,audit=dict(fresh_test_prompts=32,
        excluded_manifests=len(sampling['excluded_manifests']),frozen_configuration_preserved=True,
        fresh_source_ids_and_text_disjoint=True,versions_share_regression_prompts=True),
        implementation_speedup={m:versions[m]['v0']['baseline_ms_per_token']/versions[m]['v2']['baseline_ms_per_token'] for m in versions})
    dump(RESULTS/'engineering_summary.json',summary)
    print(json.dumps(dict(implementation_speedup=summary['implementation_speedup'],
        fresh={m:final[m]['analysis']['overall'] for m in final},audit=summary['audit']),indent=2))


if __name__=='__main__':
    main()
