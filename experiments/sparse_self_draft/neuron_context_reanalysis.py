"""CPU-only exploratory reanalysis of historical six-group rescue data.

No models, GPU kernels, new timing, or newly held-out claims. Fixed/deployment
policies are trained only on the existing train split or reused frozen; oracle
and ceiling diagnostics intentionally inspect test labels and are not policies.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def best_fixed(rows):
    """Train-only objective matches the original fixed-group comparator."""
    return max(range(6), key=lambda a: sum(r['rescues'][a]['committed'] for r in rows))


def fit_fixed_policies(train):
    assert train and all(r['split'] == 'train' for r in train)
    return dict(global_action=best_fixed(train),
                domain_actions={d: best_fixed([r for r in train if r['dataset'] == d])
                                for d in sorted({r['dataset'] for r in train})})


def ridge_action(row, frozen):
    model = frozen['ridge']
    z = np.r_[1., (np.asarray(row['features']) - model['mean']) / model['scale']]
    return int(np.argmax(z @ np.asarray(model['weights'])))


def choose(row, name, fitted, frozen):
    # Deployment choices deliberately do not access labels in row['rescues'].
    if name == 'fixed':
        return fitted['global_action']
    if name == 'domain_fixed':
        return fitted['domain_actions'].get(row['dataset'], fitted['global_action'])
    if name == 'lagged_magnitude':
        return int(np.argmax(row['magnitude']))
    if name == 'frozen_ridge':
        return ridge_action(row, frozen)
    if name == 'test_oracle':
        return max(range(6), key=lambda a: (row['rescues'][a]['committed'],
                                           row['rescues'][a]['overlap'], -a))
    raise ValueError(name)


def selected(rows, name, fitted, frozen):
    return [r['base'] if name == 'base' else r['rescues'][choose(r, name, fitted, frozen)]
            for r in rows]


def metrics(rows, name, fitted, frozen, k):
    values = selected(rows, name, fitted, frozen)
    return dict(windows=len(rows), prompts=len({r['id'] for r in rows}),
                mean_accepted=float(np.mean([v['accepted'] for v in values])),
                mean_committed=float(np.mean([v['committed'] for v in values])),
                accepted_total=sum(v['accepted'] for v in values),
                committed_total=sum(v['committed'] for v in values),
                full_accept_windows=sum(v['accepted'] == k for v in values),
                capped_commit_windows=sum(v['committed'] == k for v in values),
                native_mean_accepted=float(np.mean([v['native_accepted'] for v in values])),
                native_mean_committed=float(np.mean([min(v['native_accepted'] + 1, k) for v in values])),
                action_counts=dict(Counter(str(v['action']) for v in values)))


def delta_against_fixed(rows, name, fitted, frozen):
    chosen = selected(rows, name, fitted, frozen)
    reference = selected(rows, 'fixed', fitted, frozen)
    differences = np.asarray([a['committed'] - b['committed'] for a, b in zip(chosen, reference)])
    # Stratified prompt-cluster bootstrap: all windows of a prompt stay together.
    grouped = defaultdict(lambda: defaultdict(list))
    for r, d in zip(rows, differences):
        grouped[r['dataset']][r['id']].append(float(d))
    means = {domain: np.asarray([np.mean(v) for v in prompts.values()])
             for domain, prompts in grouped.items()}
    rng = np.random.default_rng(2026092951)
    boot = sum(rng.choice(v, size=(5000, len(v)), replace=True).sum(axis=1) for v in means.values())
    prompt_count = sum(len(v) for v in means.values())
    boot /= prompt_count
    return dict(window_mean_committed_difference=float(differences.mean()),
                prompt_mean_committed_difference=float(sum(v.sum() for v in means.values()) / prompt_count),
                prompt_cluster_ci95=np.quantile(boot, [.025, .975]).tolist(),
                gain_windows=int((differences > 0).sum()), harm_windows=int((differences < 0).sum()),
                equal_windows=int((differences == 0).sum()),
                net_committed_tokens=int(differences.sum()))


def opportunities(rows, fixed):
    commits = np.asarray([[v['committed'] for v in r['rescues']] for r in rows])
    best = commits.max(axis=1)
    base = commits[:, fixed]
    regret = best - base
    # Count all ties, not just argmax's arbitrary selected group.
    best_mask = commits == best[:, None]
    return dict(fixed_is_tied_best_windows=int((regret == 0).sum()),
                strict_improvement_possible_windows=int((regret > 0).sum()),
                all_six_groups_equal_windows=int((commits.min(axis=1) == best).sum()),
                unique_best_group_windows=int((best_mask.sum(axis=1) == 1).sum()),
                oracle_extra_committed_total=int(regret.sum()),
                oracle_extra_committed_mean=float(regret.mean()),
                best_membership_counts={str(a): int(best_mask[:, a].sum()) for a in range(6)},
                opportunity_histogram=dict(Counter(str(int(x)) for x in regret)))


NAMES = ('base', 'fixed', 'domain_fixed', 'lagged_magnitude', 'frozen_ridge', 'test_oracle')


def analyze(root):
    root = Path(root)
    frozen = json.loads((root / 'frozen_policy.json').read_text())
    meta = json.loads((root / 'metadata.json').read_text())
    train = [r for r in read_jsonl(root / 'train.jsonl') if r['rate'] == frozen['rate']]
    test = read_jsonl(root / 'test.jsonl')
    assert test and all(r['split'] == 'test' and r['rate'] == frozen['rate'] for r in test)
    assert {r['id'] for r in train}.isdisjoint({r['id'] for r in test})
    assert len({(r['id'], r['anchor']) for r in test}) == len(test)
    fitted = fit_fixed_policies(train)
    assert fitted['global_action'] == frozen['static_action']
    k = meta['draft_tokens']
    result = dict(model=meta['model'], source=str(root), draft_tokens=k, retention=frozen['rate'],
                  train_windows=len(train), train_prompts=len({r['id'] for r in train}),
                  choices=fitted, existing_ridge_regularization=frozen['ridge']['regularization'],
                  policies={n: metrics(test, n, fitted, frozen, k) for n in NAMES},
                  deltas_vs_fixed={n: delta_against_fixed(test, n, fitted, frozen) for n in NAMES if n != 'fixed'},
                  opportunities=opportunities(test, fitted['global_action']), by_dataset={},
                  caveats=[
                      'Historical test set reused for exploratory diagnosis, not a new independent evaluation.',
                      'Fixed and domain policies selected using only original train labels; existing ridge already frozen on validation.',
                      'Per-dataset policy assumes domain identity is provided; not an inferred online domain router.',
                      'Test oracle sees outcome labels and is not deployable; ties counted explicitly.',
                      'Four-token independent eager windows with capped correction, no fifth bonus token.',
                      'No timing, quality, lossless, or current-runtime speedup conclusion from this reanalysis.',
                      'Six contiguous layer-group restores do not localize individual causal neurons.',
                      'Bootstrap intervals are exploratory, stratified by domain and clustered by prompt; no multiplicity correction.',
                  ])
    for domain in sorted({r['dataset'] for r in test}):
        tr = [r for r in train if r['dataset'] == domain]
        ts = [r for r in test if r['dataset'] == domain]
        result['by_dataset'][domain] = dict(
            train_windows=len(tr), train_fixed_means=[float(np.mean([r['rescues'][a]['committed'] for r in tr])) for a in range(6)],
            test_fixed_means=[float(np.mean([r['rescues'][a]['committed'] for r in ts])) for a in range(6)],
            policies={n: metrics(ts, n, fitted, frozen, k) for n in NAMES},
            opportunities=opportunities(ts, fitted['global_action']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', nargs='+', type=Path, default=[Path('results/dense_main'), Path('results/moe_main')])
    parser.add_argument('--out', type=Path, default=Path('results/neuron_context_reanalysis'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {p.name: analyze(p) for p in args.sources}
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({n: {k: v[k] for k in ('choices', 'policies', 'deltas_vs_fixed', 'opportunities')}
                      for n, v in summary.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
