"""Compute matched rankings, oracle bounds and uncertainty from frozen raw runs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import numpy as np

from audit import audit
from paths import ROOT, RESULTS, SEED, read, selected, traces, write, fingerprint
from planning import case, BUDGETS, CORE, FRACTION, SIMPLE


def cutoff(values):
    return float(1-values['value']/min(values[m] for m in SIMPLE))


def summarize(cases, label):
    key = str(label)
    methods = cases[0]['budgets'][key]['cost_ns'].keys()
    totals = {m: sum(x['budgets'][key]['cost_ns'][m] for x in cases)/1e6 for m in methods}
    simple = min(SIMPLE, key=totals.get)
    zero, all_error, perfect = [sum(x[s] for x in cases)/1e6 for s in
                                ['baseline_ns', 'unrestricted_ns', 'perfect_ns']]
    assert perfect <= all_error <= totals['oracle'] <= min(totals.values()) <= zero
    uses = {m: sum(c['budgets'][key]['used'][m] for c in cases) for m in methods if m != 'random'}
    budget = None if label == 'all' else sum(c['budgets'][key]['B'] for c in cases)
    return dict(prompts=len(cases), D=sum(c['n'] for c in cases), B=budget, used=uses,
                no_repair_ms=zero, any_first_ms=all_error, perfect_ms=perfect,
                methods_ms=totals, best_simple=simple,
                value_vs_simple=cutoff(totals), oracle_vs_simple=1-totals['oracle']/totals[simple],
                value_vs_zero=1-totals['value']/zero, oracle_vs_zero=1-totals['oracle']/zero,
                bound_any_first_vs_zero=1-all_error/zero, bound_perfect_vs_zero=1-perfect/zero,
                bound_perfect_vs_simple=1-perfect/totals[simple])


def boot(cases, reps=5000):
    methods = (*SIMPLE, 'value', 'oracle')
    mat = np.array([[c['budgets'][FRACTION]['cost_ns'][m] for m in methods] for c in cases])
    rng = np.random.default_rng(SEED)
    indexes = []
    for category in ['math', 'code']:
        group = [i for i, c in enumerate(cases) if c['category'] == category]
        if group:
            indexes.append(rng.choice(group, size=(reps, len(group)), replace=True))
    ids = np.concatenate(indexes, axis=1)
    totals = mat[ids].sum(axis=1)
    simple = totals[:, :len(SIMPLE)].min(axis=1)
    details = {}
    for name in ['value', 'oracle']:
        scores = 1-totals[:, methods.index(name)]/simple
        details[name] = dict(percentile_95=np.quantile(scores, [.025, .975]).tolist(),
                             share_ge_2pct=float(np.mean(scores >= .02)))
    return dict(n=reps, seed=SEED, paired_within_domain=True, best_simple_reselected=True, **details)


def group(cases, labels=BUDGETS):
    stats = {str(b): summarize(cases, b) for b in labels}
    return dict(budgets=stats, bootstrap=boot(cases))


def diagnostics(cases, data):
    profiles = {}
    for domain in ['all', 'math', 'code']:
        rows = [x for c in cases if domain == 'all' or c['category'] == domain for x in c['scores']]
        for family in ['all', 'full', 'cat']:
            events = [x for x in rows if family == 'all' or x['family'] == family]
            positive = [x for x in events if x['delivery'] > 0]
            profiles[f'{domain}/{family}'] = dict(
                events=len(events), delivery_gain=len(positive), accepted_but_no_delivery=len(events)-len(positive),
                positive_value=sum(x['value'] > 0 for x in positive),
                zero_value=sum(x['value'] == 0 for x in positive),
                negative_value=sum(x['value'] < 0 for x in positive),
                strictly_beats_best_from_here=sum(x['advantage'] > 0 for x in events))
    examples = []
    for c, t in zip(cases, data):
        for ev in c['scores']:
            if ev['delivery'] == 0 or ev['family'] != 'full':
                continue
            i = ev['i']
            row = t['edges'][i]['full']
            examples.append(dict(id=t['id'], i=i, D=c['n'], j=row['raw']['8']['wrong'],
                                 L=row['raw']['8']['L'], Lprime=row['fixed']['8']['L'],
                                 value_ms=ev['value']/1e6, advantage_ms=ev['advantage']/1e6))
    grouped = {}
    for e in examples:
        k = e['Lprime']-e['L']
        grouped.setdefault(k, []).append(e)
    pairs = []
    for k, vals in sorted(grouped.items()):
        pairs.append(dict(delta_L=k, smallest=min(vals, key=lambda r: r['value_ms']),
                          largest=max(vals, key=lambda r: r['value_ms'])))
    return dict(events=profiles, examples_same_delta=pairs)


def offline(data, prices, actions=CORE, labels=BUDGETS, keep=False):
    return [case(t, prices, i, actions=actions, budgets=labels, keep_paths=keep)
            for i, t in enumerate(data)]


def old_prices():
    old = read(ROOT.parent / 'speculative_trace_audit/results/run_006/summary.json')['prices_ms']
    return dict(ar=old['ar'], full8=old['fullw8_k8'], cat4=old['trained_category_k4'],
                cat8=old['trained_category_k8'])


def analyze(src, dst):
    start = time.monotonic()
    rows = selected()
    data = traces(src, rows)
    checks = audit(src, data)
    write(dst / 'audit.json', checks)
    prices = checks['prices_ms']
    print('checks', dict(checks['counts']), prices, flush=True)
    cases = offline(data, prices, keep=True)
    write(dst / 'cases.json', cases)
    main = group(cases)
    print(json.dumps(main['budgets'][FRACTION], indent=2), flush=True)
    primary = main['budgets'][FRACTION]
    by_domain = {d: group([x for x in cases if x['category'] == d]) for d in ['math', 'code']}
    sensitivity = {}
    for idx, price in enumerate([*checks['repeats_ms'], old_prices()]):
        alt = offline(data, price, labels=(FRACTION,))
        key = f'repetition_{idx+1}' if idx < 3 else 'T01_A800_cap1024'
        sensitivity[key] = dict(prices_ms=price, **summarize(alt, FRACTION))
    fixed = {a: group(offline(data, prices, actions=(a,))) for a in ['full8', 'cat8']}
    leave_one = [dict(removed=c['id'], **summarize(cases[:i] + cases[i+1:], FRACTION))
                 for i, c in enumerate(cases)]
    details = diagnostics(cases, data)
    write(dst / 'diagnostics.json', details)
    result = dict(source=src.name, prices_ms=prices, main=main, by_domain=by_domain, fixed=fixed,
                  sensitivity=sensitivity, leave_one_out=leave_one,
                  nominal_gate=primary['value_vs_simple'] >= .02, oracle_gate=primary['oracle_vs_simple'] >= .02)
    write(dst / 'summary.json', result)
    print('SUMMARY', json.dumps(dict(gate=result['nominal_gate'], oracle_gate=result['oracle_gate'],
                                      bootstrap=main['bootstrap'])))
    write(dst / 'metadata.json', dict(seconds=time.monotonic()-start, timestamp=time.time(),
          inputs={f.name: fingerprint(f) for f in sorted(src.glob('*.json')) if f.name.startswith(('q', 'timing', 'complete'))},
          scripts={f.name: fingerprint(f) for f in sorted(ROOT.glob('*.py'))}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--dest', default='analysis')
    args = p.parse_args()
    src = RESULTS / args.run
    dest = src / args.dest
    dest.mkdir(exist_ok=False)
    analyze(src, dest)
