"""Aggregate paired EP rank observations, then repetitions, then input draws."""
import argparse
import json
from pathlib import Path
import statistics


def aggregate(run):
    ranks = [json.loads((run / f'rank_{r}.json').read_text()) for r in (0, 1)]
    paired = {}
    for rows in ranks:
        for row in rows:
            key = (row['case']['name'], row['draw'], row['method'],
                   row['execution'], row['repeat'])
            paired.setdefault(key, []).append(row)
    samples = []
    for key, rows in paired.items():
        if len(rows) != 2 or {r['rank'] for r in rows} != {0, 1}:
            raise ValueError(f'Missing or duplicate EP rank: {key}')
        a, b = [row['result'] for row in rows]
        completion = {cid: max(a['chunk_completion_ms'][cid], b['chunk_completion_ms'][cid])
                      for cid in a['chunk_completion_ms']}
        metrics = dict(wall_ms=max(a['wall_ms'], b['wall_ms']),
                       gpu_elapsed_ms=max(a['gpu_elapsed_ms'], b['gpu_elapsed_ms']),
                       mean_chunk_completion_ms=statistics.mean(completion.values()),
                       max_chunk_completion_ms=max(completion.values()),
                       decision_cpu_ms=max(a['decision_cpu_ms'], b['decision_cpu_ms']),
                       routing_wait_cpu_ms=max(a['routing_count_wait_and_readback_cpu_ms'],
                                               b['routing_count_wait_and_readback_cpu_ms']),
                       steps=len(a['decisions']),
                       max_defer_age=max(x['defer_age_on_selection'] for x in a['timeline']))
        # Token-count utilization is a metadata proxy, not measured GPU utilization.
        loads = []
        for decision in a['decisions']:
            selected = [d for d in a['timeline'] if d['selected_step'] == decision['step']]
            values = [sum(d['counts'][r] for d in selected) for r in (0, 1)]
            loads.append((sum(values), max(values)))
        if loads:
            metrics['token_util_proxy'] = sum(x[0] for x in loads) / (2 * sum(x[1] for x in loads))
        timeline = [x for x in a['timeline'] if 'dispatch_to_ffn_ms' in x]
        if timeline:
            peer = {(x['chunk'], x['layer']): x for x in b['timeline']}
            waits = [max(x['dispatch_to_ffn_ms'], peer[x['chunk'], x['layer']]['dispatch_to_ffn_ms'])
                     for x in timeline]
            metrics['mean_ready_wait_ms'] = statistics.mean(waits)
            metrics['max_ready_wait_ms'] = max(waits)
        samples.append(dict(case=key[0], draw=key[1], method=key[2], execution=key[3],
                            repeat=key[4], chunk_completion_ms=completion, metrics=metrics,
                            correct=all(r['correctness']['all_close'] and r['route_equal'] for r in rows),
                            exact=all(r['correctness']['all_exact'] for r in rows)))
    cells = {}
    for row in samples:
        cells.setdefault((row['case'], row['draw'], row['method'], row['execution']), []).append(row)
    medians = []
    for key, values in cells.items():
        common = set.intersection(*(set(r['metrics']) for r in values))
        medians.append(dict(case=key[0], draw=key[1], method=key[2], execution=key[3], n=len(values),
                            metrics={m: statistics.median(r['metrics'][m] for r in values) for m in common},
                            timeline_diagnostics={m: dict(
                                n=sum(m in r['metrics'] for r in values),
                                median=statistics.median(r['metrics'][m] for r in values if m in r['metrics']))
                                for m in ('mean_ready_wait_ms', 'max_ready_wait_ms')
                                if any(m in r['metrics'] for r in values)},
                            chunk_completion_ms={cid: statistics.median(r['chunk_completion_ms'][cid]
                                for r in values) for cid in values[0]['chunk_completion_ms']},
                            correct=all(r['correct'] for r in values), exact=all(r['exact'] for r in values)))
    lookup = {(r['case'], r['draw'], r['method'], r['execution']): r for r in medians}
    for row in medians:
        row['speedups'] = {}
        for baseline in ('maxutil', 'defer2', 'defer4'):
            ref = lookup.get((row['case'], row['draw'], baseline, row['execution']))
            if ref:
                row['speedups'][baseline] = {metric: ref['metrics'][metric] / row['metrics'][metric]
                    for metric in ('wall_ms', 'gpu_elapsed_ms', 'mean_chunk_completion_ms',
                                   'max_chunk_completion_ms')}
    return dict(run=str(run), rank_records=[len(r) for r in ranks], paired_trials=len(samples),
                all_correct=all(r['correct'] for r in samples), all_exact=all(r['exact'] for r in samples),
                cells=medians)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    result = aggregate(args.run)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print('paired trials:', result['paired_trials'], 'correct:', result['all_correct'],
          'exact:', result['all_exact'])
    for row in result['cells']:
        print(row['case'], row['draw'], row['method'], row['execution'],
              'wall=', round(row['metrics']['wall_ms'], 3),
              'mean_complete=', round(row['metrics']['mean_chunk_completion_ms'], 3),
              'steps=', row['metrics']['steps'], 'age=', row['metrics']['max_defer_age'])


if __name__ == '__main__':
    main()
