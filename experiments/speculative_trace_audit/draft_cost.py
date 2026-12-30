"""An idealized, serial full-acceptance scenario on the original S09 profile IDs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import sys
import time

from audit import EXP, HERE, INPUTS, read

ROOT = EXP/'sparse_self_draft/results/framework_followup_20260930'


def main():
    ids = [r['id'] for r in read(ROOT/'profile_g6_attention/records.json')]
    assert len(set(ids)) == len(ids) == 8
    paths = {'dflash': ['dflash32'], 'native': ['native32'],
             'w8': ['b1_attention', 'b2_attention', 'b3_attention']}
    means, tokens = {}, {}
    for m, names in paths.items():
        rows = [r for name in names for r in read(ROOT/name/'records.json')]
        groups = {i: [r for r in rows if r['id']==i] for i in ids}
        for rs in groups.values():
            assert len(rs)==3 and all(len(r['tokens'])==64 and r['concurrency']==1 for r in rs)
            assert all(r['tokens']==rs[0]['tokens'] for r in rs)
        tokens[m] = [rs[0]['tokens'] for rs in groups.values()]
        means[m] = {k: mean(median(r[k] for r in rs) for rs in groups.values())
                    for k in ('prefill_ms', 'decode_ms', 'total_ms')}
    prof = read(ROOT/'profile_g6_attention_summary.json')
    assert prof['draft']['count'] == prof['execute_model:verify']['count'] == 57
    draft = prof['draft']['gpu_stream_median_ms']
    verify = prof['execute_model:verify']['gpu_stream_median_ms']
    allowed = means['dflash']['total_ms']/7 - verify
    return dict(ids=ids, means=means, equal_vs_w8={m:sum(x==y for x,y in zip(ts,tokens['w8']))
                                                for m,ts in tokens.items()},
                draft_ms=draft, verify_ms=verify, seven_drafts_ms=7*draft,
                draft_budget_ignoring_all_but_verify_ms=allowed, required_drop_pct=100*(1-allowed/draft))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    dest = parser.parse_args().out
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    start, cpu = time.perf_counter(), time.process_time()
    result = main()
    result['run'] = dict(date='2026-12-29', gpu_hours=0, python=sys.version,
                         inputs_sha256_relative_to_experiments=INPUTS,
                         source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in
                                        (Path(__file__), HERE/'audit.py', HERE/'DRAFT_COST.md')},
                         wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'summary.json').open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
