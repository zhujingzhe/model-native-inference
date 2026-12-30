"""Summarize completed pilots without choosing or changing any policies."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from pilot import dump, stats


def analyze(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    rows = json.loads((directory / "test.json").read_text())
    dataset = json.loads((directory / "dataset.json").read_text())
    prompts = {r['id']: r for r in dataset['test']}
    policy = json.loads((directory / "frozen_policy.json").read_text())
    names = list(summary['metrics'])
    summary['per_difficulty'] = {
        str(steps): {name: stats([r for r in rows if r['steps'] == steps], name) for name in names}
        for steps in sorted({r['steps'] for r in rows})}
    summary['answer_vs_format'] = {}
    for name in names:
        summary['answer_vs_format'][name] = dict(
            digit_compliance=sum(r[name]['valid_digit'] for r in rows) / len(rows),
            digit_restricted_accuracy=sum(r[name]['digit_only_correct'] for r in rows) / len(rows),
            digit_to_correct_repairs=sum(not r['baseline']['correct'] and r['baseline']['valid_digit']
                                         and r[name]['correct'] for r in rows),
            format_to_correct_repairs=sum(not r['baseline']['valid_digit'] and r[name]['correct'] for r in rows))
    summary['validation_selection'] = {}
    val = json.loads((directory / "validation_all.json").read_text())
    mapping = {'uniform': policy['selected']['name']}
    mapping.update({family: p['name'] for family, p in policy['controls'].items()})
    for name, key in {'baseline': 'baseline', **mapping}.items():
        summary['validation_selection'][name] = stats(val, key)
    cases = {}
    for name in ['uniform', 'module_gate', 'magnitude', 'representation_steer']:
        cases[name] = {}
        for category in ['repair', 'regression']:
            selected = [r for r in rows if r['baseline']['correct'] != r[name]['correct']
                        and r[name]['correct'] == (category == 'repair')]
            cases[name][category] = [dict(prompt=prompts[r['id']]['prompt'],
                                          id=r['id'], answer=r['answer'], baseline=r['baseline'],
                                          intervention=r[name], trajectory=r['trajectory'],
                                          layer_token_ids=r['layer_token_ids']) for r in selected[:5]]
    dump(directory / 'case_studies.json', cases)
    config = json.loads((Path(summary['metadata']['model']) / 'config.json').read_text())
    width = config['moe_intermediate_size'] if summary['metadata']['num_experts'] else config['intermediate_size']
    with (directory / 'selected_neurons.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['layer_one_based', 'expert_zero_based', 'channel_zero_based', 'flat_index'])
        for index in sorted(policy['selected']['indices']):
            writer.writerow([policy['selected']['layer']+1,
                             index//width if summary['metadata']['num_experts'] else '', index % width, index])
    if summary['metadata']['num_experts']:
        summary['selected_neuron_expert_counts'] = dict(Counter(i//width for i in policy['selected']['indices']))
    dump(directory / 'analysis.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directories', nargs='+')
    args = p.parse_args()
    for directory in args.directories:
        result = analyze(directory)
        print(directory)
        print('selected:', result['selected'])
        for name, s in result['metrics'].items():
            print(f"{name:24s} {s['correct']:3d}/{s['n']}  delta={s['delta_pp']:+.3f}pp  "
                  f"repairs={s['repaired']} regressions={s['broken']} CI={s['paired_bootstrap_95ci_pp']}")
        print('format:', result['baseline_digit_compliance'])
        print('trajectories:', result['test_trajectory_counts'])
        print('actual targeted neurons:', result['mean_targeted_active_neurons'])


if __name__ == '__main__':
    main()
