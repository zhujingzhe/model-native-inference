"""Summarize observed H2 records; no outcome-based case selection."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(run):
    rows = json.loads((run / 'records.json').read_text())
    groups = {}
    for row in rows:
        groups.setdefault((row['shape_name'], row['method']), []).append(row)
    metrics = ('wall_ms', 'window_gpu0_join_ms', 'segment_gpu0_join_ms',
               'migration_exposed_window_ms')
    output = []
    for (shape, method), values in groups.items():
        medians = {key: statistics.median(x[key] for x in values) for key in metrics
                   if all(key in x for x in values)}
        output.append(dict(shape=shape, method=method, n=len(values),
                           swaps=sorted(set(x['swaps'] for x in values)),
                           medians=medians,
                           attention_median_by_rank=([statistics.median(
                               x['attention_ms_by_rank'][r] for x in values) for r in (0, 1)]
                               if 'attention_ms_by_rank' in values[0] else None),
                           copy_median_by_rank=([statistics.median(
                               x['copy_ms_by_rank'][r] for x in values) for r in (0, 1)]
                               if 'copy_ms_by_rank' in values[0] else None),
                           allclose=all(x['output_check']['allclose_rtol_0.04_atol_0.01']
                                        for x in values),
                           bitwise=all(x['output_check']['bitwise_equal'] for x in values),
                           transfer_exact=all(x['transfer_bytes_equal'] for x in values),
                           max_abs=max(x['output_check']['max_abs'] for x in values)))
    lookup = {(x['shape'], x['method']): x for x in output}
    for row in output:
        baseline = lookup[row['shape'], 'no_migration']
        row['ratios_vs_no_migration'] = {key: row['medians'][key] / baseline['medians'][key]
                                         for key in row['medians'] if baseline['medians'][key]}
        paper = lookup[row['shape'], 'paper_same_shape_guard']
        row['segment_speedup_vs_paper'] = (paper['medians']['segment_gpu0_join_ms'] /
                                            row['medians']['segment_gpu0_join_ms'])
    return dict(run=str(run), records=len(rows), cells=output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists(), 'Refusing to replace prior analysis'
    result = [summarize(run) for run in args.runs]
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    for run in result:
        print(run['run'], 'records=', run['records'])
        for row in run['cells']:
            print(row['shape'], row['method'], row['swaps'],
                  'segment_ms=', round(row['medians']['segment_gpu0_join_ms'], 4),
                  'exposed_ms=', (round(row['medians']['migration_exposed_window_ms'], 4)
                                 if 'migration_exposed_window_ms' in row['medians'] else 'not instrumented'),
                  'copy_exact=', row['transfer_exact'], 'allclose=', row['allclose'])


if __name__ == '__main__':
    main()
