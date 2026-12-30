"""Describe paired fixed-route microbenchmarks, without E2E or novelty claims."""
import argparse
import json
from pathlib import Path
import statistics


def aggregate(directory):
    ranks = [json.loads((directory / f'rank_{rank}.json').read_text()) for rank in range(2)]
    assert len(ranks[0]) == len(ranks[1]) == 40, 'Incomplete run; do not analyze partial coverage as full.'
    groups = [{(r['case'], r['method']): r for r in rows} for rows in ranks]
    med = statistics.median
    cells = []
    for key in sorted(groups[0]):
        pair = [g[key] for g in groups]
        assert all(r['routing_ids'] == pair[0]['routing_ids'] for r in pair)
        item = dict(case=key[0], method=key[1], family=pair[0]['family'],
                    batch_per_rank=pair[0]['batch_per_rank'],
                    source_rows=pair[0]['source_rows'], rank_metrics=pair[0]['rank_metrics'],
                    numerical_max_abs_error=max(r['numerical_max_abs_error'] for r in pair))
        for field in ('wall_ms', 'dispatch_ms', 'expert_ms', 'combine_ms', 'layer_ms'):
            if pair[0]['repetitions'][0][field] is None:
                item['max_rank_' + field] = None
                continue
            item['max_rank_' + field] = med(max(pair[rank]['repetitions'][repeat][field]
                                               for rank in range(2)) for repeat in range(3))
        loads = [r['assignments'] for r in item['rank_metrics']]
        item['assignment_max_to_mean'] = max(loads) / statistics.mean(loads)
        critical = max(range(2), key=lambda rank: med(r['layer_ms'] for r in pair[rank]['repetitions']))
        item['critical_rank'] = critical
        item['dispatch_combine_event_fraction'] = med(
            (r['dispatch_ms'] + r['combine_ms']) / r['layer_ms'] for r in pair[critical]['repetitions']) if pair[critical]['repetitions'][0]['dispatch_ms'] is not None else None
        cells.append(item)
    lookup = {(r['case'], r['method']): r for r in cells}
    comparisons = []
    for case in sorted({r['case'] for r in cells}):
        base, candidate = lookup[case, 'static'], lookup[case, 'count_packed']
        comparisons.append(dict(case=case, family=base['family'], batch_per_rank=base['batch_per_rank'],
            offline_layer_speedup=base['max_rank_layer_ms'] / candidate['max_rank_layer_ms'],
            offline_wall_speedup=base['max_rank_wall_ms'] / candidate['max_rank_wall_ms'],
            static_assignment_imbalance=base['assignment_max_to_mean'],
            packed_assignment_imbalance=candidate['assignment_max_to_mean'],
            static_layer_ms=base['max_rank_layer_ms'], packed_layer_ms=candidate['max_rank_layer_ms'],
            static_expert_ms=base['max_rank_expert_ms'], packed_expert_ms=candidate['max_rank_expert_ms'],
            static_dispatch_combine_event_fraction=base['dispatch_combine_event_fraction']))
    real = []
    for batch in (1, 8, 32, 128):
        rows = [r for r in comparisons if r['family'] == 'real' and r['batch_per_rank'] == batch]
        real.append(dict(batch_per_rank=batch, fixed_batches=len(rows),
            layer_speedup_median=med(r['offline_layer_speedup'] for r in rows),
            layer_speedup_range=[min(r['offline_layer_speedup'] for r in rows), max(r['offline_layer_speedup'] for r in rows)],
            wall_speedup_median=med(r['offline_wall_speedup'] for r in rows),
            static_layer_ms_median=med(r['static_layer_ms'] for r in rows),
            packed_layer_ms_median=med(r['packed_layer_ms'] for r in rows),
            static_imbalance_median=med(r['static_assignment_imbalance'] for r in rows),
            packed_imbalance_median=med(r['packed_assignment_imbalance'] for r in rows),
            dispatch_combine_event_fraction_median=med(r['static_dispatch_combine_event_fraction'] for r in rows) if rows[0]['static_dispatch_combine_event_fraction'] is not None else None))
    return dict(real_summary=real, comparisons=comparisons, cells=cells,
                caveat='Offline per-batch oracle repacking excludes planning and migration; timings are single-layer only. Event communication stages include waits.',
                statistical_unit='fixed historical-route batch; repeats not independent samples')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    assert json.loads((args.directory / 'completion.json').read_text())['completed']
    result = aggregate(args.directory)
    path = args.directory / 'analysis.json'
    if path.exists():
        raise SystemExit('Analysis exists; preserve it and choose a new output for reanalysis.')
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result['real_summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
