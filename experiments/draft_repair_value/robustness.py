"""Secondary CPU checks using the same transitions and prices. See ROBUSTNESS.md."""
import argparse
import json
import math
from random import Random

from paths import C04, RESULTS, SEED, read, selected, traces, write
from planning import (CORE, FRACTION, SIMPLE, build_graph, budget_of, optimum, ranking,
                      scores, shortest)


def groups_of(tr, g, V, path):
    groups = {}
    vals = scores(tr, g, V, path)
    for (i, family), item in vals.items():
        j = tr['edges'][i][family]['raw']['8']['wrong']
        target = i+1+j
        group = groups.setdefault(target, dict(events=[], scores=item.copy()))
        group['events'].append((i, family))
        for key, v in item.items():
            group['scores'][key] = max(group['scores'][key], v)
    return groups


def dedup(tr, g, number, B):
    v, path = shortest(g)
    groups = groups_of(tr, g, v, path)
    order = ranking({j: x['scores'] for j, x in groups.items()}, number)

    def cost(picks):
        offered = {ev for j in picks for ev in groups[j]['events']}
        return shortest(g, offered)[0][0]

    values = {method: cost(seq[:B]) for method, seq in order.items()}
    rng = Random(SEED+100000+number)
    keys = sorted(groups)
    values['random'] = sum(cost(rng.sample(keys, min(B, len(keys)))) for _ in range(128))/128
    values['oracle'], best = optimum(g, B)
    slots = []
    for a in best:
        if a.repair:
            original = tr['edges'][a.src][a.event[1]]['raw'][a.action[-1]]
            slots.append(a.src+1+original['wrong'])
    assert len(slots) == len(set(slots)) <= B
    assert cost(slots) == values['oracle'] == min(values.values())
    return dict(targets=len(keys), events=sum(len(r['events']) for r in groups.values()), cost_ns=values)


def frontier(g, limit):
    # The optimal costs for 0,...,limit units. Stop only if the full-repair bound is reached.
    n = len(g)
    free = shortest(g, None)[0][0]
    row = shortest(g)[0]
    vals = [row[0]]
    while len(vals) <= limit and vals[-1] > free:
        prev, row = row, [0]*(n+1)
        for i in range(n-1, -1, -1):
            row[i] = min(a.cost + (prev if a.repair else row)[a.end] for a in g[i])
        assert free <= row[0] <= prev[0]
        vals.append(row[0])
    return vals


def pool(frontiers, B):
    # Budgets mean 'at most'. Return both the value curve and the allocation at B.
    table = [0]*(B+1)
    choices = []
    for costs in frontiers:
        old, table = table, []
        assigned = []
        for b in range(B+1):
            best, amount = min((c+old[b-j], j) for j, c in enumerate(costs[:b+1]))
            table.append(best)
            assigned.append(amount)
        choices.append(assigned)
    left = B
    units = []
    for row in reversed(choices):
        units.append(row[left])
        left -= units[-1]
    units.reverse()
    assert sum(costs[b] for costs, b in zip(frontiers, units)) == table[B]
    return table, units


def static(g):
    costs = {}
    for action in CORE:
        i = 0
        cost = 0
        while i < len(g):
            arc, = [a for a in g[i] if a.action == action and not a.repair]
            i = arc.end
            cost += arc.cost
        costs[action] = cost
    return costs


def old_rounds(rows):
    d = {r['id']: r['outputs'] for r in map(json.loads,
         (C04 / 'results/natural/records.jsonl').read_text().splitlines())}
    out = {}
    for domain in ['all', 'math', 'code']:
        subset = [d[t['id']] for t in rows if domain == 'all' or t['category'] == domain]
        methods = {}
        for m in ['fullw8_k8', 'trained_category_k8', 'trained_category_k4']:
            rounds = sum(t[m]['rounds'] for t in subset)
            perfect = sum(math.ceil(t[m]['d_tokens']/(1+int(m[-1]))) for t in subset)
            methods[m] = dict(rounds=rounds, perfect=perfect, fraction=1-perfect/rounds)
        out[domain] = dict(D=sum(t['ar']['d_tokens'] for t in subset), methods=methods)
    return out


def checks(src):
    rows = selected()
    data = traces(src, rows)
    base = read(src / 'analysis/summary.json')
    prices = base['prices_ms']
    summary = base['main']['budgets'][FRACTION]
    simple = summary['methods_ms'][summary['best_simple']]
    total = summary['B']
    graphs = [build_graph(t, prices) for t in data]
    ps = [dedup(t, g, i, budget_of(FRACTION, len(g))) for i, (t,g) in enumerate(zip(data,graphs))]
    totals = {key: sum(z['cost_ns'][key] for z in ps)/1e6 for key in ps[0]['cost_ns']}
    assert totals['oracle'] == summary['methods_ms']['oracle']
    best = min(SIMPLE, key=totals.get)
    pooled, allocations = pool([frontier(g, total) for g in graphs], total)
    assert pooled[-1]/1e6 <= totals['oracle'] and pooled[0]/1e6 == summary['no_repair_ms']
    statics = [static(g) for g in graphs]
    fixed = {m: sum(t[m] for t in statics)/1e6 for m in CORE}
    fixed['best_per_request'] = sum(min(t.values()) for t in statics)/1e6
    cat = base['fixed']['cat8']['budgets'][FRACTION]
    assert cat['no_repair_ms'] == fixed['cat8']
    assert base['fixed']['full8']['budgets'][FRACTION]['no_repair_ms'] == fixed['full8']
    return dict(deduplicate=dict(targets=sum(p['targets'] for p in ps), events=sum(p['events'] for p in ps),
                                 per_prompt=ps, methods_ms=totals, best_simple=best,
                                 value_vs_simple=1-totals['value']/totals[best],
                                 oracle_vs_simple=1-totals['oracle']/totals[best]),
                pooled=dict(B=total, used=sum(allocations), allocation=allocations, costs_ms=[x/1e6 for x in pooled],
                            oracle_vs_original_simple=1-pooled[-1]/1e6/simple),
                static_ms=fixed, cat8_vs_full8={k: 1-v/fixed['full8'] for k, v in cat['methods_ms'].items()},
                cat8_free_vs_full8=1-cat['any_first_ms']/fixed['full8'], C04=old_rounds(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    src = RESULTS / p.parse_args().run
    result = checks(src)
    write(src / 'analysis/robustness.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'deduplicate'}, indent=2))
