"""Merge complete independent prompt shards, freezing BEFORE test launch."""
import argparse
import json
from pathlib import Path
import time

from probe import RATES, dump, freeze_policies


def read(path):
    return json.loads(path.read_text())


def merge(phase, out, directories):
    metas = [read(p/'metadata.json') for p in directories]
    done = [read(p/'completion.json') for p in directories]
    assert all(d['status']=='complete' for d in done)
    count = metas[0]['shards']
    assert len(metas)==count and {m['shard_index'] for m in metas} == set(range(count))
    assert all(m['phase']==phase and m['model']==metas[0]['model'] and m['shards']==count for m in metas)
    data = read(directories[0]/'dataset.json')
    assert all(read(p/'dataset.json') == data for p in directories)
    skipped = [r for p in directories for r in read(p/'coverage.json')['skipped']]
    skip_keys = {(r['id'],r['anchor']) for r in skipped}
    collected = {}
    for split in (('train','validation') if phase=='trainval' else ('test',)):
        records = [json.loads(line) for p in directories for line in (p/f'{split}.jsonl').read_text().splitlines()]
        keys = {(r['id'],r['anchor'],r['rate']) for r in records}
        assert len(records)==len(keys)
        rates = RATES if phase=='trainval' else [read(out/'frozen_policy.json')['rate']]
        expected = {(r['id'],a,rate) for r in data[split] for a in metas[0]['anchors'] for rate in rates}
        assert keys <= expected
        assert all((i,a) in skip_keys for i,a,rate in expected-keys)
        collected[split] = sorted(records, key=lambda r:(r['id'],r['anchor'],r['rate']))
    if phase=='trainval':
        out.mkdir(parents=True, exist_ok=False)
        dump(out/'dataset.json', data)
        dump(out/'masks.json', read(directories[0]/'masks.json'))
        metadata = dict(metas[0], merged_shards=[str(p) for p in directories])
        metadata.update(phase='all', shard_index=None)
        dump(out/'metadata.json', metadata)
        frozen = freeze_policies(collected['train'], collected['validation'])
        dump(out/'frozen_policy.json', frozen)
        coverage = dict(skipped=skipped, windows={k:len(v) for k,v in collected.items()})
    else:
        assert read(out/'dataset.json') == data
        frozen = read(out/'frozen_policy.json')
        assert all(read(p/'frozen_policy.json')==frozen for p in directories)
        coverage = read(out/'coverage.json')
        coverage['skipped'].extend(skipped)
        coverage['windows']['test'] = len(collected['test'])
        timing = [r for p in directories for r in read(p/'timing.json')]
        assert timing
        dump(out/'timing.json', timing)
    for split, records in collected.items():
        with (out/f'{split}.jsonl').open('x') as stream:
            for r in records:
                stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(out/'coverage.json', coverage)
    dump(out/f'{phase}_workers.json', dict(directories=[str(p) for p in directories], completed=done, metadata=metas))
    if phase=='test':
        first = min(m['started_unix'] for m in read(out/'trainval_workers.json')['metadata'])
        dump(out/'completion.json', dict(status='complete', elapsed_seconds=time.time()-first,
                                        peak_gpu_memory_gb=max(d['peak_gpu_memory_gb'] for d in done),
                                        implementation='independent prompt sharding; no distributed model execution'))
    print(json.dumps(dict(phase=phase, windows={k:len(v) for k,v in collected.items()},
                          frozen_rate=frozen['rate'], regularization=frozen['ridge']['regularization'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('trainval','test'))
    parser.add_argument('out',type=Path)
    parser.add_argument('directories',type=Path,nargs='+')
    args=parser.parse_args()
    merge(args.phase,args.out,args.directories)
