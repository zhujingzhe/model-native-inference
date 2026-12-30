"""Score first and second errors along a known trajectory. CPU diagnostic only."""
import argparse
import json
from collections import Counter
import time

from analyze import diagnostics, group, offline, old_prices
from paths import C04, ROOT, RESULTS, selected, read, write, fingerprint
from planning import CORE, FRACTION


def scores(predictions, truth, k):
    assert len(predictions) == 8 and truth
    disagreements = [j for j, (p, t) in enumerate(zip(predictions[:k], truth)) if p != t]
    def commit(j):
        acc = min(k, len(truth)) if j is None else j
        return dict(wrong=j, L=min(len(truth), acc+1), accepted=acc)
    base = commit(disagreements[0] if disagreements else None)
    fixed = commit(disagreements[1] if len(disagreements) >= 2 else None) if disagreements else None
    return base, fixed


def reconstruct(record):
    tokens = record['tokens']
    n = len(tokens)-1
    edges = []
    for i in range(n):
        row = dict(i=i)
        for family, ks in [('full', [8]), ('cat', [4, 8])]:
            d = record[family]
            item = dict(margins=d['margins'][i], raw={}, fixed={})
            for k in ks:
                # Eight predictions, but the target horizon must include a ninth bonus.
                base, fixed = scores(d['predictions'][i], tokens[i+1:i+10], k)
                assert base['L'] == min(k+1, n-i, base['accepted']+1)
                if fixed:
                    assert fixed['L'] == min(k+1, n-i, fixed['accepted']+1)
                item['raw'][str(k)] = base
                if fixed:
                    item['fixed'][str(k)] = fixed
            row[family] = item
        edges.append(row)
    return dict(id=record['id'], category=record['category'], tokens=tokens, edges=edges)


def compare(data, teacher):
    subset = {t['id']: t for t in data}
    saved = {t['id']: t['saved'] for t in teacher}
    by_method = {'fullw8_k8': 'full8', 'trained_category_k4': 'cat4', 'trained_category_k8': 'cat8'}
    profile_counts = {v: Counter() for v in by_method.values()}
    for row in map(json.loads, (C04 / 'results/profile_256/records.jsonl').read_text().splitlines()):
        t = subset[row['id']]
        n = len(t['edges'])
        assert t['tokens'][:256] == row['outputs']['ar']['tokens'][:n+1]
        for method, act in by_method.items():
            i = 0
            for s in row['outputs'][method]['stages']:
                if i >= n:
                    break
                edge = t['edges'][i][act[:-1]]['raw'][act[-1]]
                real = min(s['accepted']+1, n-i)
                counts = profile_counts[act]
                counts['total'] += 1
                counts['same_delivery'] += int(edge['L'] == real)
                counts['same_accepted'] += int(edge['accepted'] == min(s['accepted'], n-i))
                if i <= saved[t['id']]:
                    counts['archived_kv_n'] += 1
                    counts['archived_kv_same'] += int(edge['L'] == real)
                if real < min(n-i, int(act[-1])+1):
                    counts['short_n'] += 1
                    counts['short_same'] += int(edge['L'] == real)
                i += s['accepted']+1
    static = {v: Counter() for v in by_method.values()}
    for row in map(json.loads, (C04 / 'results/natural/records.jsonl').read_text().splitlines()):
        if row['id'] not in subset:
            continue
        t = subset[row['id']]
        for method, act in by_method.items():
            i = num = 0
            while i < len(t['edges']):
                i += t['edges'][i][act[:-1]]['raw'][act[-1]]['L']
                num += 1
            historical = row['outputs'][method]['rounds']
            static[act].update(dict(cpu=num, C04=historical, equal_counts=int(num==historical),
                                    sum_abs_difference=abs(num-historical)))
    return dict(historical_profile=profile_counts, natural_rounds=static)


def main(out, dest):
    start=time.monotonic()
    raw = {r['id']: r for r in read(out / 'windows.json')}
    teacher = read(out / 'teacher.json')
    data = [reconstruct(raw[r['id']]) for r in selected()]
    prices = old_prices()
    compare_to_old = compare(data,teacher)
    print('agreement', compare_to_old)
    primary = offline(data,prices,keep=True)
    write(dest / 'cases.json', primary)
    summary = group(primary)
    print(summary['budgets'][FRACTION])
    result = dict(scope='CPU W8 BF16-dequantized teacher forcing, old prices only', prices_ms=prices,
                  source=out.name, windows_sha256=fingerprint(out/'windows.json'),
                  agreement=compare_to_old, main=summary, diagnostic=diagnostics(primary,data),
                  script_sha256=fingerprint(ROOT/'cpu_analysis.py'), elapsed_s=time.monotonic()-start)
    write(dest / 'analysis.json', result)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--dest')
    args = p.parse_args()
    src = RESULTS / args.run
    dest = RESULTS / args.dest if args.dest else src
    if args.dest:
        dest.mkdir(exist_ok=False)
    main(src, dest)
