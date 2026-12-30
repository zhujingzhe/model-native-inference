"""Read-only statistics of frozen-policy held-out counterfactual windows."""
import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from probe import choose_action, dump

NAMES = ('base', 'uniform', 'random', 'static', 'magnitude', 'learned', 'oracle')


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def set_cycle_indices(rows, data, anchors):
    # Shard ordinals encode rate/anchor and can have even parity. Use the
    # outcome-independent prompt/window index for true six-way round robin.
    index = {r['id']:i for records in data.values() for i,r in enumerate(records)}
    for r in rows:
        r['cycle_index'] = index[r['id']]*len(anchors)+anchors.index(r['anchor'])


def picked(row, name, frozen):
    return row['base'] if name == 'base' else row['rescues'][choose_action(row, name, frozen)]


def metrics(rows, name, frozen, k):
    selected = [picked(r, name, frozen) for r in rows]
    n = len(rows)
    total_ms = sum(r['total_ms'] for r in selected)
    commits = sum(r['committed'] for r in selected)
    native_ms = sum(r['full']['draft_ms'] for r in rows)/(n*k)
    return dict(windows=n, accepted_per_window=float(np.mean([r['accepted'] for r in selected])),
                committed_per_window=commits/n, first_step_overlap=float(np.mean([r['overlap'] for r in selected])),
                full_accept_rate=float(np.mean([r['accepted']==k for r in selected])),
                draft_ms=float(np.mean([r['draft_ms'] for r in selected])),
                verify_ms=float(np.mean([r['verify_ms'] for r in selected])),
                iteration_ms_per_committed=total_ms/commits, native_ms_per_token=native_ms,
                optimistic_window_speed_ratio=native_ms/(total_ms/commits),
                action_counts=dict(Counter(str(r['action']) for r in selected)))


def measured_cost_oracle(rows):
    """Finite-action aggregate ratio optimum, conditional on noisy measured costs.

    Minimize sum(time)/sum(commits), not mean per-window ratios. Binary search
    the zero of sum_i min_a(time_ia - ratio*commits_ia). This oracle sees TEST
    labels AND timings and is explicitly not deployable or a universal bound.
    """
    times = np.array([[v['total_ms'] for v in r['rescues']] for r in rows])
    counts = np.array([[v['committed'] for v in r['rescues']] for r in rows])
    lo, hi = 0., float(np.max(times/counts))
    for _ in range(60):
        mid = (lo+hi)/2
        if np.min(times-mid*counts, axis=1).sum() > 0:
            lo = mid
        else:
            hi = mid
    actions = np.argmin(times-hi*counts, axis=1)
    index = np.arange(len(rows))
    return dict(iteration_ms_per_committed=float(times[index,actions].sum()/counts[index,actions].sum()),
                committed_per_window=float(counts[index,actions].mean()),
                action_counts=dict(Counter(str(a) for a in actions)))


def paired_ci(rows, first, second, frozen, bootstrap=3000):
    by_prompt = defaultdict(list)
    for r in rows:
        by_prompt[r['id']].append(picked(r, first, frozen)['committed']-picked(r, second, frozen)['committed'])
    values = np.array([np.mean(v) for v in by_prompt.values()])
    rng = np.random.default_rng(9029)
    boot = np.mean(rng.choice(values, size=(bootstrap, len(values)), replace=True), axis=1)
    return dict(prompt_mean_commit_difference=float(values.mean()),
                ci95=np.quantile(boot, [.025, .975]).tolist(), prompts=len(values))


def analyze(root):
    frozen = json.loads((root/'frozen_policy.json').read_text())
    meta = json.loads((root/'metadata.json').read_text())
    coverage = json.loads((root/'coverage.json').read_text())
    completion = json.loads((root/'completion.json').read_text())
    rows = load_rows(root/'test.jsonl')
    data = json.loads((root/'dataset.json').read_text())
    set_cycle_indices(rows,data,meta['anchors'])
    k = meta['draft_tokens']
    # Verify output scope before computing any headline statistic.
    assert completion['status']=='complete' and not meta['smoke']
    assert rows and all(r['rate']==frozen['rate'] and r['split']=='test' for r in rows)
    expected_ids = {r['id'] for r in data['test']}
    assert {r['id'] for r in rows} <= expected_ids
    assert len({(r['id'], r['anchor'], r['rate']) for r in rows}) == len(rows)
    skipped = {(r['id'], r['anchor']) for r in coverage['skipped']}
    present = {(r['id'], r['anchor']) for r in rows}
    assert all((i,a) in present or (i,a) in skipped for i in expected_ids for a in meta['anchors'])
    assert all(r['full']['native_accepted']==k for r in rows)
    mismatch = sum(v['accepted']!=v['native_accepted'] for r in rows for v in [r['base']]+r['rescues'])
    summary = dict(model=meta['model'], frozen_rate=frozen['rate'],
                   retained_ffn_fraction_after_rescue=frozen['rate']+(1-frozen['rate'])/6,
                   prompts=len(expected_ids), measured_prompts=len({r['id'] for r in rows}), windows=len(rows),
                   native_vs_batched_prefix_disagreements=mismatch,
                   full_model_batch_prefix_disagreements=sum(r['full']['accepted']!=k for r in rows),
                   policies={name:metrics(rows,name,frozen,k) for name in NAMES},
                   by_dataset={}, paired={}, validation_budget_screen={}, coverage=coverage,
                   caveat='Independent eager-HF iteration estimate; no end-to-end/vLLM speedup. Policy/feature overhead excluded.')
    for dataset in sorted({r['dataset'] for r in rows}):
        subset = [r for r in rows if r['dataset']==dataset]
        summary['by_dataset'][dataset] = {name:metrics(subset,name,frozen,k) for name in NAMES}
    validation = load_rows(root/'validation.jsonl')
    set_cycle_indices(validation,data,meta['anchors'])
    for rate in (.5,.75):
        policy = min((c for c in frozen['candidates'] if c['rate']==rate),key=lambda c:c['validation_ms_per_committed'])
        subset = [r for r in validation if r['rate']==rate]
        summary['validation_budget_screen'][str(rate)] = {name:metrics(subset,name,policy,k) for name in NAMES}
    for first, second in (('oracle','static'), ('oracle','magnitude'), ('learned','random'),
                          ('learned','static'), ('learned','magnitude'), ('static','base')):
        summary['paired'][f'{first}_minus_{second}'] = paired_ci(rows,first,second,frozen)
    timing = json.loads((root/'timing.json').read_text())
    grouped = defaultdict(list)
    for r in timing:
        grouped[str(r['action'])].append(r)
    summary['timing_repeats'] = {a:dict(samples=len(rs), draft_ms=float(np.median([r['draft_ms'] for r in rs])),
                                            verify_ms=float(np.median([r['verify_ms'] for r in rs])))
                               for a,rs in grouped.items()}
    # A deliberately favorable cost-only ceiling: every window accepts K tokens,
    # and each gets its cheapest rescue's draft AND cheapest verification time.
    # No claim this oracle can be implemented; >1 is necessary, not sufficient.
    native = sum(r['full']['draft_ms'] for r in rows)
    ideal_cost = sum(min(v['draft_ms'] for v in r['rescues']) + min(v['verify_ms'] for v in r['rescues']) for r in rows)
    summary['perfect_acceptance_cost_only_ratio'] = native/ideal_cost
    summary['cost_only_ratio_caveat'] = 'What-if holding observed costs fixed; a changed draft can change MoE expert union and verification cost.'
    summary['measured_cost_oracle'] = measured_cost_oracle(rows)
    summary['measured_cost_oracle']['optimistic_window_speed_ratio'] = (native/(len(rows)*k) /
                               summary['measured_cost_oracle']['iteration_ms_per_committed'])
    summary['native_acceptance_sensitivity'] = {
        name:dict(accepted_per_window=float(np.mean([picked(r,name,frozen)['native_accepted'] for r in rows])),
                  committed_per_window=float(np.mean([min(k,picked(r,name,frozen)['native_accepted']+1) for r in rows])))
        for name in NAMES}
    n_layers = json.loads((Path(meta['model'])/'config.json').read_text())['num_hidden_layers']
    summary['rescue_groups'] = [dict(action=a, layers_one_based=[a*(n_layers//6)+1,(a+1)*(n_layers//6)],
                                   accepted_per_window=float(np.mean([r['rescues'][a]['accepted'] for r in rows])),
                                   committed_per_window=float(np.mean([r['rescues'][a]['committed'] for r in rows])))
                                for a in range(6)]
    dump(root/'analysis.json', summary)
    with (root/'policies_by_dataset.csv').open('w') as stream:
        fields = ['dataset','policy','windows','accepted_per_window','committed_per_window',
                  'first_step_overlap','draft_ms','verify_ms','iteration_ms_per_committed',
                  'native_ms_per_token','optimistic_window_speed_ratio']
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for dataset, policies in [('all',summary['policies'])]+list(summary['by_dataset'].items()):
            for name, m in policies.items():
                writer.writerow(dict(dataset=dataset,policy=name,**m))
    print(json.dumps({key:summary[key] for key in ['model','frozen_rate','prompts','measured_prompts','windows',
                     'native_vs_batched_prefix_disagreements','policies','paired','timing_repeats',
                     'perfect_acceptance_cost_only_ratio','measured_cost_oracle']},ensure_ascii=False,indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directories', nargs='+', type=Path)
    args = parser.parse_args()
    for directory in args.directories:
        analyze(directory)
