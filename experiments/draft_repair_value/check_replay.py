"""Review reachability and compare modeled with measured D, separating P and P+D."""
import argparse
import json
import statistics

from paths import RESULTS, read, selected, traces, write
from planning import FRACTION


def review(out):
    assert read(out / 'release.json')['no_worker_context'] and read(out / 'complete.json')['count'] == 16
    design = read(out / 'design.json')
    orig = RESULTS / design['source']
    cases = read(orig / 'analysis/cases.json')
    truth = traces(orig, selected())
    nrep = design['repetitions']
    names = design['names']
    same_gpu = read(orig / 'environment.json')['gpu_uuid'] == read(out / 'environment.json')['gpu_uuid']
    measured = {m: [] for m in names}
    for i, c in enumerate(cases):
        row = read(out / f'replay{i:02d}.json')
        assert row['id'] == truth[i]['id'] == c['id'] and len(row['records']) == nrep
        for rep, r in enumerate(row['records']):
            assert r['rep'] == rep and set(r['order']) == set(names) == set(r['outputs'])
            for m in names:
                actual = r['outputs'][m]
                path = c['baseline'] if m == 'baseline' else c['budgets'][FRACTION]['paths'][m]
                assert actual['ends'] == [a[-1] for a in path]
                assert actual['tokens'] == truth[i]['tokens'] and actual['eos']
                measured[m].append(dict(id=row['id'], rep=rep, P=actual['P_ms'], D=actual['D_ms'],
                                        PD=actual['P_ms']+actual['D_ms'], rounds=len(path),
                                        repairs=sum(a[2] for a in path)))
    summary = read(orig / 'analysis/summary.json')['main']['budgets'][FRACTION]
    expected = dict(baseline=summary['no_repair_ms'], **summary['methods_ms'])
    result = {}
    for m in names:
        items = measured[m]
        costs = [{key: sum(row[key] for row in items if row['rep'] == rep)
                  for key in ['P','D','PD','rounds','repairs']} for rep in range(nrep)]
        med = {k: statistics.median(c[k] for c in costs) for k in costs[0]}
        result[m] = dict(per_repeat=costs, median=med, expected_D=expected[m],
                         total_D_relative_error=med['D']/expected[m]-1)
    simple = design['simple']
    improvements = {}
    for method in ('value', 'oracle'):
        diff = [1 - r['D']/s['D'] for r,s in zip(result[method]['per_repeat'], result[simple]['per_repeat'])]
        improvements[method] = dict(vs_simple_by_repeat=diff,
            vs_simple_medians=1-result[method]['median']['D']/result[simple]['median']['D'])
    return dict(same_physical_device=same_gpu, source=orig.name, names=names, simple=simple,
                paths_and_tokens_checked=len(cases)*len(names)*nrep, totals_ms=result, differences=improvements)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    out = RESULTS / p.parse_args().run
    result = review(out)
    write(out / 'analysis.json', result)
    print(json.dumps(result, indent=2))
