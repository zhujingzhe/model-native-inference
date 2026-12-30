"""Reprice whole-prompt decisions. Computed prices are diagnostic only."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
import time

from audit import EXP, HERE, INPUTS, C02, read
from followup import C03

C01 = EXP / 'category_neuron_selection/results/test'
MATCH = {'full': ('fullw8_k8','native:fullw8_k8','fullw8_k8'),
         'half': ('category','native:category_k4','category50_k4')}


def load():
    repeats = defaultdict(list)
    for r in read(C01 / 'records.jsonl'):
        repeats[r['id']].append(r['outputs'])
    old = {r['id']: r for r in read(C02/'records.jsonl')}
    new = {r['id']: r for r in read(C03/'records.jsonl')}
    assert len(old) == 96 and set(repeats) == set(old) == set(new)
    controls, aligned, common = {}, {}, []
    issues = []
    for i, rs in repeats.items():
        assert len(rs) == 3
        ref = old[i]['reference']['tokens']
        assert len(ref) == 64 and ref == new[i]['reference']['tokens']
        assert all(r['ar']['tokens'] == ref for r in rs)
        controls[i] = {}
        aligned[i] = {}
        for m, (a,b,c) in MATCH.items():
            x = controls[i][m] = old[i]['outputs'][b]
            y = aligned[i][m] = new[i]['outputs'][c]
            assert y['tokens'] == ref
            for key in ('rounds', 'tail', 'accept_histogram', 'tokens'):
                assert all(r[a][key] == rs[0][a][key] for r in rs)
                if rs[0][a][key] != x[key]:
                    issues.append([i, m, key])
        if all(v['tokens'] == ref for v in controls[i].values()):
            common.append(i)
    assert len(common) == 72
    total = lambda key: sum(median(r[key]['decode_ms'] for r in rs) for rs in repeats.values())
    prices = dict(tail=total('ar')/(63*len(old)))
    for m, (key, _, _) in MATCH.items():
        paths = [rs[0][key] for rs in repeats.values()]
        prices[m] = (total(key) - prices['tail']*sum(x['tail'] for x in paths))/sum(x['rounds'] for x in paths)
    real = read(C03.parent/'real_lt/summary.json')
    diff = {m: real['selective_lt']['q_ms'][q]-real['native']['q_ms'][q] for m,q in [('full','9'),('half','5')]}
    adjusted = {m: t+diff.get(m,0) for m,t in prices.items()}
    return controls, aligned, common, issues, dict(original=prices, adjusted=adjusted)


def compare(keys, controls, aligned, price):
    def estimated(rs, i):
        return {m: price[m]*v['rounds']+price['tail']*v['tail'] for m,v in rs[i].items()}
    changed = []
    a_min = b_min = a_on_b = b_on_a = 0.
    for i in keys:
        a, b = estimated(controls,i), estimated(aligned,i)
        x, y = min(a, key=a.get), min(b, key=b.get)
        a_min += a[x]
        b_min += b[y]
        a_on_b += b[x]
        b_on_a += a[y]
        if x != y:
            changed.append(dict(id=i, native_winner=x, aligned_winner=y, native=a, aligned=b))
    return dict(n=len(keys), changed=len(changed), native_choice_on_aligned_pct=100*(a_on_b/b_min-1),
                aligned_choice_on_native_pct=100*(b_on_a/a_min-1), examples=changed)


def evaluate():
    controls, aligned, common, issues, configs = load()
    results = {}
    for name,p in configs.items():
        for factor in (1., 0.95, 1.05):
            price = dict(p, half=p['half']*factor)
            results[f'{name}_{factor}'] = dict(prices_ms=price, same=compare(common, controls, aligned, price),
                                               all=compare(sorted(controls), controls, aligned, price))
    return dict(C01_vs_C02_mismatch=issues, sensitivity=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    dest = parser.parse_args().out
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    start, cpu = time.perf_counter(), time.process_time()
    result = evaluate()
    meta = dict(date='2026-12-29', gpu_hours=0, python=sys.version, inputs_sha256_relative_to_experiments=INPUTS,
                source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in
                               (Path(__file__), HERE/'audit.py', HERE/'followup.py', HERE/'CHOICE_CHECK.md')},
                wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    dest.mkdir(parents=True,exist_ok=False)
    for name, data in [('run', meta), ('summary', result)]:
        with (dest/(name+'.json')).open('x') as f:
            json.dump(data,f,indent=2)
            f.write('\n')
    print('C01 vs C02 mismatches:',len(result['C01_vs_C02_mismatch']))
    for k,v in result['sensitivity'].items():
        print(k, v['prices_ms'], [{kk:val for kk,val in v[t].items() if kk != 'examples'} for t in ['same','all']])
