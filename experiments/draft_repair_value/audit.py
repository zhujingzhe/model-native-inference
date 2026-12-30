"""Reconstruct all commitments independently from stored proposals and target tokens."""
from collections import Counter
from math import isfinite
import statistics

from paths import C04, read
from planning import CORE

EOS = {151643, 151645}


def commit(draft, verified):
    assert len(draft)+1 == len(verified)
    for j, t in enumerate(verified):
        if j == len(draft):
            return verified[:j+1], j, None
        if draft[j] != t:
            return verified[:j+1], j, j
        if t in EOS:
            return verified[:j+1], j+1, None
    raise AssertionError('unreachable')


def check_edge(edge, remaining, counts):
    for family in ['full', 'cat']:
        x = edge[family]
        assert len(x['draft']) == len(x['margins']) == 8
        assert all(0 <= v and isfinite(v) for v in x['margins'])
        assert set(x['raw']) == ({'8'} if family == 'full' else {'4', '8'})
        j = x['raw']['8']['wrong']
        if j is None:
            assert 'fixed' not in x and 'repair' not in x
        else:
            counts[family + '_events'] += 1
            assert x['repair'][:j] == x['draft'][:j]
            assert x['repair'][j] == remaining[j] != x['draft'][j]
            assert set(x['fixed']) == {k for k in x['raw'] if int(k) > j}
        for stage, key in [('raw', 'draft'), ('fixed', 'repair')]:
            if stage not in x:
                continue
            for k, v in x[stage].items():
                t, acc, wrong = commit(x[key][:int(k)], v['verified'])
                assert t == remaining[:len(t)]
                assert (v['L'], v['accepted'], v['wrong']) == (len(t), acc, wrong)
                if stage == 'fixed':
                    assert acc > j and len(t) >= x['raw'][k]['L']
                counts['verified_' + stage] += 1
                counts['committed_positions_checked'] += len(t)
            if '4' in x[stage]:
                four, eight = x[stage]['4'], x[stage]['8']
                assert four['L'] == min(5, eight['L'])
                assert four['verified'] == eight['verified'][:5]
                counts['same_prefix_' + stage] += 1


def audit(out, traces):
    assert len(traces) == read(out / 'complete.json')['count'] == 16
    assert read(out / 'release.json')['no_worker_context']
    counts = Counter()
    statics = []
    old = {x['id']: x['outputs']['ar']['tokens'] for x in
           map(__import__('json').loads, (C04 / 'results/natural/records.jsonl').read_text().splitlines())}
    for num, t in enumerate(traces):
        timing = read(out / f'timing{num:02d}.json')
        assert timing['id'] == t['id'] and len(timing['repeats']) == 3
        tokens = t['tokens']
        assert tokens[-1] in EOS and not EOS.intersection(tokens[:-1])
        assert len(tokens)-1 == len(t['edges'])
        assert t['same_c04'] == (tokens == old[t['id']])
        counts['same_as_old_C04'] += int(t['same_c04'])
        counts[t['category']+'_D'] += len(tokens)-1
        counts['anchors'] += len(tokens)-1
        assert [x['history_q'] for x in t['history']] == [1, 5, 9]
        for history in t['history']:
            assert history['equal_prefix_kv'] and history['equal_fixed_logits_kv'] and history['equal_fresh']
            for key in ['fresh', 'fixed', 'verified', 'prefix_D']:
                assert history[key] == t['history'][0][key]
            counts['history_checks'] += 1
        for i, edge in enumerate(t['edges']):
            assert i == edge['i']
            check_edge(edge, tokens[i+1:], counts)
        for action in CORE:
            i, rounds = 0, 0
            while i < len(tokens)-1:
                i += 1 if action == 'ar' else t['edges'][i][action[:-1]]['raw'][action[-1]]['L']
                rounds += 1
            assert i == len(tokens)-1
            for rep, row in enumerate(timing['repeats']):
                assert rep == row['rep'] and set(row['outputs']) == set(row['order']) == set(CORE)
                data = row['outputs'][action]
                assert data['tokens'] == tokens and data['eos'] and not data['truncated']
                assert data['d_tokens'] == len(tokens)-1
                assert (data['d_tokens'] if action == 'ar' else data['rounds']) == rounds
                assert data['decode_ms'] > 0 and data['prefill_ms'] > 0
                counts['equal_closed_loop'] += 1
                statics.append(dict(id=t['id'], category=t['category'], rep=rep, method=action,
                                    D=i, rounds=rounds, P_ms=data['prefill_ms'], D_ms=data['decode_ms']))
    assert counts['equal_closed_loop'] == 16*3*4
    by_rep = []
    for rep in range(3):
        summary = {}
        for method in CORE:
            rows = [x for x in statics if x['method'] == method and x['rep'] == rep]
            assert len(rows) == 16
            total = {k: sum(t[k] for t in rows) for k in ['P_ms', 'D_ms', 'D', 'rounds']}
            summary[method] = dict(total, PD_ms=total['P_ms']+total['D_ms'],
                                   price_ms=total['D_ms']/total['rounds'])
        by_rep.append(summary)
    prices = [{k: r[k]['price_ms'] for k in CORE} for r in by_rep]
    main = {k: statistics.median(t[k] for t in prices) for k in CORE}
    return dict(counts=counts, measured=by_rep, prices_ms=main, repeats_ms=prices, detail=statics)
