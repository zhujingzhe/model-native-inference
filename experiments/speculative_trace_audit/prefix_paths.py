"""Cost envelope on the visited prefix graph, with missing actions kept explicit."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
import time
from audit import C04, HERE, INPUTS, read, cut

FULL = 'fullw8_k8'


def width(method):
    return int(method.rsplit('_k', 1)[1])+1


def price_group(method):
    return FULL if method == FULL else 'narrow'+str(width(method)-1)


def paths(row, allowed, costs, end):
    # end is the number of decode tokens after clipping, with the prefill token excluded.
    edges = [{'ar': 1} for _ in range(255)]
    fixed = {'ar': costs['ar']*end}
    for m in allowed:
        r = row['outputs'][m]
        p = 0
        value = 0.
        for s in r['stages']:
            n = s['accepted']+1
            assert 1 <= n <= width(m) <= 255-p
            edges[p][m] = n
            if p < end:
                value += costs[m]
            p += n
        assert p+r['tail'] == 255 and r['tail'] < width(m)
        fixed[m] = value + max(0, end-p)*costs['ar']
    shared = bad = 0
    for p in range(end):
        for m in allowed:
            if not m.endswith('_k4'):
                continue
            long = m[:-1]+'8'
            if m in edges[p] and long in edges[p]:
                shared += 1
                bad += int(edges[p][m] != min(edges[p][long], 5))
    def solve(relax=False, local=False):
        values = [0.]*(end+1)
        actions = {}
        for p in range(end-1,-1,-1):
            options = []
            for m in ['ar']+allowed:
                if m in edges[p]:
                    lengths = [edges[p][m]]
                elif relax and width(m) <= 255-p:
                    lengths = range(1,width(m)+1)
                else:
                    continue
                for steps in lengths:
                    q = min(end,p+steps)
                    total = costs[m]+values[q]
                    score = costs[m]/(q-p) if local else total
                    options.append((score,m,q,total))
            _, m, q, values[p] = min(options)
            actions[p] = m,q
        p = 0
        walk = []
        while p < end:
            m, q = actions[p]
            walk.append([p,m,q])
            p = q
        return values[0], walk
    observed, route = solve()
    optimistic, _ = solve(relax=True)
    local, _ = solve(local=True)
    assert optimistic <= observed+1e-6 and observed <= min(fixed.values())+1e-6
    assert observed <= local+1e-6
    return dict(id=row['id'], category=row['category'], d_tokens=end,
                paired_anchors=shared, inconsistent=bad, observed_route=route,
                ms=dict(full=fixed[FULL], by_request=min(fixed.values()), observed=observed,
                        local=local, relaxed=optimistic))


def run():
    rows = read(C04.parent/'profile_256/records.jsonl')
    assert len({r['id'] for r in rows}) == len(rows) == 8
    times = defaultdict(list)
    methods = sorted(set(rows[0]['outputs'])-{'ar'})
    ends = {}
    for row in rows:
        ar = row['outputs']['ar']
        assert len(ar['tokens']) == 256
        ends[row['id']] = len(cut(ar['tokens']))-1
        for m in methods:
            r = row['outputs'][m]
            assert r['tokens'] == ar['tokens'] and len(r['stages']) == r['rounds']
            times[price_group(m)].extend(s['round_wall_ms'] for s in r['stages'])
    costs = {m: median(times[price_group(m)]) for m in methods}
    costs['ar'] = sum(r['outputs']['ar']['decode_ms'] for r in rows)/(255*len(rows))
    result = dict(prices_ms=costs)
    for name, allowed in [('core',[FULL,'trained_category_k4','trained_category_k8']),('all',methods)]:
        records = [paths(r, allowed, costs, ends[r['id']]) for r in rows]
        totals = {k:sum(r['ms'][k] for r in records) for k in records[0]['ms']}
        result[name] = dict(totals_ms=totals, paired_anchors=sum(r['paired_anchors'] for r in records),
                            inconsistent=sum(r['inconsistent'] for r in records),
                            reduction_pct={k:100*(1-x/totals['full']) for k,x in totals.items()},
                            records=records)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    dest = parser.parse_args().out
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    start, cpu = time.perf_counter(), time.process_time()
    result = run()
    result['run'] = dict(date='2026-12-29', gpu_hours=0, python=sys.version,
                         inputs_sha256_relative_to_experiments=INPUTS,
                         source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in
                                        (Path(__file__), HERE/'audit.py', HERE/'PREFIX_PATHS.md')},
                         wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'summary.json').open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    for name in ('core','all'):
        print(name,{k:v for k,v in result[name].items() if k!='records'})
