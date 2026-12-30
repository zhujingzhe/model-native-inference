"""Paired H1 statistics after a successful run has completed.

Ranks are paired first, five repeats are reduced to a median for each input
draw, and only input draws enter bootstrap resampling. Three draws provide
descriptive pilot intervals, not a population-level significance guarantee.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from analyze_h1 import aggregate
from h1_execution import block_cases


PRESET_TIMELINE_CASE = 'q64_kv_mixed_depth_mixed'
PRIMARY_METRICS = ('wall_ms', 'gpu_elapsed_ms', 'mean_chunk_completion_ms',
                   'max_chunk_completion_ms')
BASELINES = ('maxutil', 'defer2', 'defer4')


def paired_latency_summary(reference, candidate, *, seed=11717, resamples=10000):
    """Ratio of equally weighted mean draw-median latencies; lower is faster."""
    x, y = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or not len(x) or (x <= 0).any() or (y <= 0).any():
        raise ValueError('paired positive one-dimensional latency vectors required')
    indices = np.random.default_rng(seed).integers(0, len(x), size=(resamples, len(x)))
    ratios = x[indices].mean(1)/y[indices].mean(1)
    return dict(n_draws=len(x), baseline_mean_of_draw_medians_ms=float(x.mean()),
                candidate_mean_of_draw_medians_ms=float(y.mean()),
                speedup=float(x.mean()/y.mean()),
                speedup_ci95_descriptive=[float(v) for v in np.quantile(ratios, [.025, .975])],
                per_draw_speedups=(x/y).tolist(), all_draws_faster=bool((x > y).all()),
                draws_faster=int((x > y).sum()),
                candidate_latency_reduction_percent=float((1-y.mean()/x.mean())*100))


def signature(record):
    return [(tuple(d['ready']), tuple(d['selected'])) for d in record['result']['decisions']]


def compare_trajectories(records):
    """Check actual changes caused by positive defer caps, including order."""
    lookup = {(r['case']['name'], r['draw'], r['method'], r['execution'], r['repeat']): r
              for r in records}
    cells = {}
    for row in records:
        if row['method'] not in ('defer2', 'defer4'):
            continue
        key = (row['case']['name'], row['draw'], row['execution'], row['method'])
        cells.setdefault(key, []).append(row)
    result = []
    for (case, draw, mode, cap_method), rows in sorted(cells.items()):
        cap = int(cap_method[-1])
        changes = []
        for row in sorted(rows, key=lambda r: r['repeat']):
            reference = lookup[(case, draw, 'maxutil', mode, row['repeat'])]
            a, b = signature(reference), signature(row)
            first = None
            for step in range(max(len(a), len(b))):
                left, right = a[step] if step < len(a) else None, b[step] if step < len(b) else None
                if left != right:
                    first = dict(step=step, maxutil=left, capped=right)
                    break
            cap_ready_rounds = [d['step'] for d in row['result']['decisions']
                                if any(s['defer_age'] == cap for s in d['descriptors'])]
            changes.append(dict(repeat=row['repeat'], changed=a != b,
                                first_different_step=first, cap_ready_rounds=cap_ready_rounds,
                                maxutil_steps=len(a), capped_steps=len(b)))
        result.append(dict(case=case, draw=draw, execution=mode, method=cap_method,
                           n_repeats=len(rows), repeats_changed=sum(c['changed'] for c in changes),
                           first_repeat=changes[0],
                           capped_trajectory_deterministic=all(signature(r) == signature(rows[0]) for r in rows)))
    return result


def preset_timeline(ranks):
    selected = [{r['method']: r for r in rows
                 if r['case']['name'] == PRESET_TIMELINE_CASE and r['draw'] == 0
                 and r['repeat'] == 0 and r['execution'] == mode}
                for mode in ('online', 'replay') for rows in ranks]
    result = dict(case=PRESET_TIMELINE_CASE, draw=0, repeat=0, available=False, modes={})
    for offset, mode in enumerate(('online', 'replay')):
        left, right = selected[2*offset:2*offset+2]
        if not left:
            continue
        result['available'] = True
        methods = {}
        for method, row in left.items():
            peer = right[method]
            completion = {cid: max(row['result']['chunk_completion_ms'][cid],
                                   peer['result']['chunk_completion_ms'][cid])
                          for cid in row['result']['chunk_completion_ms']}
            methods[method] = dict(chunk_completion_max_over_ranks_ms=completion,
                                   decisions=row['result']['decisions'],
                                   timeline_rank0=row['result']['timeline'],
                                   timeline_rank1=peer['result']['timeline'],
                                   wall_ms=max(row['result']['wall_ms'], peer['result']['wall_ms']),
                                   decision_cpu_ms=max(row['result']['decision_cpu_ms'], peer['result']['decision_cpu_ms']),
                                   routing_wait_cpu_ms=max(row['result']['routing_count_wait_and_readback_cpu_ms'],
                                                          peer['result']['routing_count_wait_and_readback_cpu_ms']))
        result['modes'][mode] = methods
    return result


def analyze(run: Path, *, resamples=10000):
    completion = json.loads((run/'completion.json').read_text())
    if completion.get('completed') is not True:
        raise ValueError('refusing to analyze an unfinished or failed H1 run')
    design = json.loads((run/'design.json').read_text())
    ranks = [json.loads((run/f'rank_{i}.json').read_text()) for i in (0, 1)]
    for rank, rows in enumerate(ranks):
        keys = [(r['case']['name'], r['draw'], r['method'], r['execution'], r['repeat']) for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate trial rows')
        if any(r['rank'] != rank for r in rows):
            raise ValueError('rank metadata mismatch')
        for row in rows:
            expected = sum(row['case']['depths'])
            if row['result']['attention_calls'] != expected or row['result']['ffn_calls'] != expected:
                raise ValueError('fixed work invariant failed')
            if not row['route_equal'] or not row['correctness']['all_close']:
                raise ValueError('route or output invariant failed; no performance conclusion permitted')
    expected_cases = {c['name'] for c in block_cases(design['query_lengths'], design['num_layers'])
                      if not design['case_filter'] or design['case_filter'] in c['name']}
    if {r['case']['name'] for r in ranks[0]} != expected_cases:
        raise ValueError('entire frozen cases are missing or unexpected')
    expected_trials = len(expected_cases)*design['draws']*design['repeats']*len(design['methods'])*len(design['execution'])
    if any(len(r) != expected_trials for r in ranks):
        raise ValueError('record count does not match the completed frozen matrix')
    aggregated = aggregate(run)
    cells = aggregated['cells']
    for cell in cells:
        if cell['n'] != design['repeats']:
            raise ValueError('missing repeats in a draw/method cell')
    lookup = {(r['case'], r['draw'], r['method'], r['execution']): r for r in cells}
    comparisons, absolute = [], []
    draws = list(range(design['draws']))
    for case in sorted(expected_cases):
        for mode in design['execution']:
            for method in design['methods']:
                values = [lookup[(case, d, method, mode)] for d in draws]
                names = set.intersection(*(set(r['metrics']) for r in values))
                metric_values = {m: [v['metrics'][m] for v in values] for m in sorted(names)}
                absolute.append(dict(case=case, execution=mode, method=method,
                                     metrics={m: dict(mean_of_draw_medians=statistics.mean(v),
                                                      per_draw_medians=v) for m, v in metric_values.items()},
                                     n_draws=len(draws), repeats_per_draw=design['repeats'],
                                     all_exact=all(v['exact'] for v in values)))
            if 'progress' not in design['methods']:
                continue
            for baseline in BASELINES:
                if baseline not in design['methods']:
                    continue
                comparisons.append(dict(case=case, execution=mode, candidate='progress', baseline=baseline,
                    metrics={metric: paired_latency_summary(
                        [lookup[(case, d, baseline, mode)]['metrics'][metric] for d in draws],
                        [lookup[(case, d, 'progress', mode)]['metrics'][metric] for d in draws],
                        resamples=resamples) for metric in PRIMARY_METRICS}))
    trajectory = compare_trajectories(ranks[0])
    method_stability = []
    for case in sorted(expected_cases):
        for draw in draws:
            for method in design['methods']:
                rows = [r for r in ranks[0] if r['case']['name'] == case and r['draw'] == draw
                        and r['method'] == method]
                method_stability.append(dict(case=case, draw=draw, method=method,
                    same_trajectory_across_modes_repeats=all(signature(r) == signature(rows[0]) for r in rows)))
    return dict(run=str(run), completed=True, frozen_design=design,
                statistical_unit='input draw; first median over repeated measurements; rank pairing by maximum',
                comparison='baseline mean of draw-median latencies / progress mean of draw-median latencies',
                interval_note='10,000 paired bootstrap resamples over draws; n=3 is descriptive pilot evidence only',
                bootstrap_resamples=resamples, bootstrap_seed=11717,
                paired_trials=aggregated['paired_trials'], rank_records=aggregated['rank_records'],
                all_correct=aggregated['all_correct'], all_exact=aggregated['all_exact'],
                absolute_metrics=absolute, progress_comparisons=comparisons,
                positive_defer_trajectories=trajectory, schedule_stability=method_stability,
                preset_timeline=preset_timeline(ranks),
                online_replay_note='Replay omits online routing-count readback/selection using a legally captured schedule; not deployment speedup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f'refusing to overwrite {args.out}')
    result = analyze(args.run)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print('paired trials:', result['paired_trials'], 'all exact:', result['all_exact'])
    for row in result['progress_comparisons']:
        metric = row['metrics']['mean_chunk_completion_ms']
        wall = row['metrics']['wall_ms']
        print(row['case'], row['execution'], row['baseline'],
              'mean completion speedup', round(metric['speedup'], 4),
              'draws', [round(x, 4) for x in metric['per_draw_speedups']],
              'CI', [round(x, 4) for x in metric['speedup_ci95_descriptive']],
              'wall speedup', round(wall['speedup'], 4))


if __name__ == '__main__':
    main()
