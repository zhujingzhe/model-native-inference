"""Post-hoc verification replay and empty split counts, without model execution."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import sys
import time

from audit import HERE, EXP, INPUTS, read, C02, C04

C03 = EXP / 'verifier_optimization/results/regression'


def commit(proposed, verified):
    # proposed[0] is the already committed anchor.
    assert len(proposed) == len(verified) == 9
    accepted = next((i for i, (p, t) in enumerate(zip(proposed[1:], verified)) if p != t), 8)
    return proposed[1:accepted+1] + [verified[accepted]]


def fixed_candidates(old):
    cases = read(C02.parent / 'a_state/first_divergence.json')
    assert len(cases) == 6
    replay = []
    changed = Counter()
    for case in cases:
        ident = case['id']
        ref = old[ident]['reference']['tokens']
        p = case['proposed']
        start = case['first_bad_round_output_index']
        assert p[0] == ref[start-1] and ref[:start] == case['committed_prefix_tokens']
        outputs = {}
        for name, history in [('actual', 'actual_block_history'), ('clean', 'canonical_q1_history')]:
            rec = case['comparisons'][history]
            for style, field in [('block', 'block_tokens'), ('q1', 'sequential_tokens')]:
                outputs[name+'_'+style] = commit(p, rec[field])
        assert outputs['actual_block'] == case['new'] and len(case['new']) == case['accepted']+1
        assert outputs['clean_q1'] == ref[start:start+len(outputs['clean_q1'])]
        assert outputs['clean_q1'] == commit(p, ref[start:start+9])
        lengths = {name: len(toks) for name, toks in outputs.items()}
        for a, b in combinations(lengths, 2):
            changed[a+' vs '+b] += int(lengths[a] != lengths[b])
        replay.append(dict(id=ident, start=start, first_wrong=case['first_wrong_position'],
                           delivered=lengths, history_kv_diff=any(
                               not (layer['key']['exact'] and layer['value']['exact'])
                               for layer in case['prefix_layers'])))
    return dict(per_case=replay, changes=changed)


def regression(old):
    new = {r['id']: r for r in read(C03/'records.jsonl')}
    assert len(new) == len(old) == 96 and set(new) == set(old)
    stats = {}
    for m, alias in [('fullw8_k8', 'fullw8_k8'), ('category_k4', 'category50_k4')]:
        counts = Counter()
        for i, r in old.items():
            assert r['reference']['tokens'] == new[i]['reference']['tokens']
            candidates = {style: r['outputs'][style+':'+m] for style in ('native', 'row_linears')}
            candidates['selective_lt'] = new[i]['outputs'][alias]
            for v in candidates.values():
                assert sum(v['accept_histogram']) == v['rounds']
                assert v['accepted']+v['rounds']+v['tail'] == 63
            for a, b in combinations(candidates, 2):
                x, y = candidates[a], candidates[b]
                for scope in ['all'] + (['equal'] if x['tokens'] == y['tokens'] else []):
                    k = f'{a} vs {b}, {scope}'
                    counts[k+', n'] += 1
                    for f in ('accept_histogram', 'rounds', 'tail'):
                        counts[k+', changed '+f] += int(x[f] != y[f])
        stats[m] = counts
    return stats


def live_bounds(prefix, d, rounds, k):
    # Before step i: i increments in [1, k+1], rounds-i increments left to reach d.
    width = k+1
    assert rounds <= d <= width*rounds
    low = high = 0
    for i in range(rounds):
        lower = max(i, d-(rounds-i)*width)
        upper = min(i*width, d-(rounds-i))
        assert 0 <= lower <= upper and prefix+upper+k < 4096
        # k draft queries followed by k+1 verifier queries from the same start.
        for j in (*range(k), *range(width)):
            low += 1+(prefix+lower+j)//128
            high += 1+(prefix+upper+j)//128
    return low, high


def check_bounds():
    count = 0
    for prefix, k, rounds in product([122, 127, 128, 251], [0, 1, 4, 8], range(1, 5)):
        possible = {}
        for steps in product(range(1, k+2), repeat=rounds):
            pos, active = prefix, 0
            for delta in steps:
                for q in list(range(pos, pos+k)) + list(range(pos, pos+k+1)):
                    active += math.ceil((q+1)/128)
                pos += delta
            possible.setdefault(sum(steps), []).append(active)
        for d, values in possible.items():
            assert live_bounds(prefix, d, rounds, k) == (min(values), max(values))
            count += 1
    return count


def split_stats():
    assert read(C04/'load_checks.json')['cache_capacity'] == 4096
    rows = read(C04/'records.jsonl')
    data = read(C04.parents[1]/'data/dataset.json')
    lengths = {r['id']: len(r['input_ids']) for r in data['validation']}
    assert len(lengths) == len(rows) == 64 and set(lengths) == {r['id'] for r in rows}
    out = {}
    for m, k in [('ar', 0), ('fullw8_k8', 8), ('trained_category_k4', 4), ('trained_category_k8', 8)]:
        launched = low = high = 0
        for row in rows:
            r = row['outputs'][m]
            n = r['d_tokens'] if not k else r['rounds']
            assert r['eos'] and r['d_tokens']+k+1 < 2048
            lo, hi = live_bounds(lengths[row['id']], r['d_tokens'], n, k)
            low += lo
            high += hi
            launched += 32*n*(2*k+1)
        out[m] = dict(parts_per_head_layer=launched, live_min=low, live_max=high,
                      empty_pct_min=100*(1-high/launched), empty_pct_max=100*(1-low/launched))
    return out


def budget():
    methods = read(HERE/'results/run_001/summary.json')['natural']['all']['methods']
    target = 0.95*methods['fullw8_k8']['decode_ms']
    out = dict(target_mean_ms=target)
    for m in ['trained_category_k4', 'trained_category_k8']:
        v = methods[m]
        maximum = math.floor(64*target/v['mean_round_ms'])
        out[m] = dict(max_rounds=maximum, need_to_remove=v['rounds']-maximum,
                      min_rounds=v['min_rounds'], can_remove=v['extra_rounds'],
                      ms_per_round_at_current_acceptance=target*64/v['rounds'])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    dest = parser.parse_args().out
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    start, cpu = time.perf_counter(), time.process_time()
    old = {r['id']: r for r in read(C02/'records.jsonl')}
    summary = dict(fixed=fixed_candidates(old), regression=regression(old),
                   check_cases=check_bounds(), splits=split_stats(), budget=budget())
    sources = [Path(__file__), HERE/'audit.py', HERE/'FOLLOWUP.md',
               EXP/'sparse_self_draft/decode_attention.py',
               EXP/'speculative_correctness/recovery_runtime.py']
    meta = dict(date='2026-12-29', python=sys.version, gpu_hours=0, inputs_sha256_relative_to_experiments=INPUTS,
                source_sha256={str(p.relative_to(EXP)): sha256(p.read_bytes()).hexdigest() for p in sources},
                wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    dest.mkdir(parents=True, exist_ok=False)
    for name, values in [('summary', summary), ('run', meta)]:
        with (dest / (name+'.json')).open('x') as f:
            json.dump(values, f, indent=2, ensure_ascii=False)
            f.write('\n')
    print('Wrote', dest)
