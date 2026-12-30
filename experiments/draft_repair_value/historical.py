"""Auxiliary ceiling from incomplete T01 traces, assuming history can be merged.

Exploratory. Fixed profile truncation remains in force. No GPU execution.
"""
from pathlib import Path
import json
import sys
import time

from paths import C04, ROOT, RESULTS, selected, read, write, fingerprint
from analyze import old_prices
from robustness import old_rounds


def solve(graph, prices):
    n = len(graph)
    cost = [0.]*(n+1)
    choices = {}
    for i in range(n-1, -1, -1):
        cost[i], action, end = min((prices[k]+cost[min(i+length,n)], k, min(i+length,n))
                                    for k, length in graph[i].items())
        choices[i] = action, end
    path = []
    i = 0
    while i < n:
        act, end = choices[i]
        path.append([i, act, end])
        i = end
    return dict(ms=cost[0], path=path)


def prior(row, p):
    tok = row['outputs']['ar']['tokens']
    assert len(tok) == 256
    stop = next((i for i, x in enumerate(tok) if x in (151643, 151645)), None)
    n = 255 if stop is None else stop
    known = [dict(ar=1) for _ in range(n)]
    for method, act in [('fullw8_k8','full8'), ('trained_category_k4','cat4'), ('trained_category_k8','cat8')]:
        assert row['outputs'][method]['tokens'] == tok
        i = 0
        for s in row['outputs'][method]['stages']:
            if i >= n:
                break
            step = s['accepted']+1
            assert i+1+int(act[-1]) <= 255
            known[i][act] = step
            i += step
    raw = solve(known, p)
    added = []
    for i, row_at_i in enumerate(known):
        if 'cat8' in row_at_i:
            short = min(5, row_at_i['cat8'])
            if 'cat4' not in row_at_i:
                added.append([i,'cat4',short])
                row_at_i['cat4'] = short
            assert row_at_i['cat4'] == short
        elif row_at_i.get('cat4', 5) < 5 and i+9 <= 255:
            row_at_i['cat8'] = row_at_i['cat4']
            added.append([i, 'cat8', row_at_i['cat4']])
    constrained = solve(known, p)
    # Even remove the historical cap's AR-only tail for an optimistic lower bound.
    ideal = solve([dict(ar=1, full8=9, cat4=5, cat8=9) for _ in range(n)], p)
    assert ideal['ms'] <= constrained['ms']+1e-6 and constrained['ms'] <= raw['ms']+1e-6
    return dict(id=row['id'], category=row['category'], n=n, EOS=(stop is not None),
                raw=raw, augmented=constrained, ideal=ideal, inferred=added)


if __name__ == '__main__':
    start = time.monotonic()
    out = RESULTS / sys.argv[1]
    out.mkdir(exist_ok=False)
    path = C04 / 'results/profile_256/records.jsonl'
    prices = old_prices()
    rows = [prior(json.loads(s), prices) for s in path.read_text().splitlines()]
    ref = read(ROOT.parent / 'speculative_trace_audit/results/run_006/summary.json')['core']['totals_ms']
    result = {}
    for scope, subset in [('all', rows), ('EOS_only', [r for r in rows if r['EOS']])]:
        totals = {k: sum(r[k]['ms'] for r in subset) for k in ['raw', 'augmented', 'ideal']}
        result[scope] = dict(n=len(subset), D=sum(r['n'] for r in subset), totals_ms=totals,
                             inferred=sum(len(r['inferred']) for r in subset),
                             ceiling_if_merge=1-totals['ideal']/totals['augmented'])
    assert abs(result['all']['totals_ms']['raw']-ref['observed']) < 1e-5
    print(json.dumps(result, indent=2))
    write(out / 'historical.json', dict(scope='exploratory, C04 only, conditional on mergeability',
          source=str(path), profile_sha256=fingerprint(path), script_sha256=fingerprint(Path(__file__)),
          timestamp=time.time(), gpu_hours=0, seconds=time.monotonic()-start, price_ms=prices,
          natural_16=old_rounds(selected()), summary=result, profiles=rows))
