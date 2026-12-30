"""Offline shortest paths on a DAG of committed D prefixes. All costs in integer ns."""
from dataclasses import dataclass
from random import Random

from paths import SEED

CORE = ('ar', 'full8', 'cat4', 'cat8')
SIMPLE = ('delivery', 'accept', 'small_margin', 'early', 'on_path', 'random')
RANKED = ('value', 'advantage', *SIMPLE[:-1])
FRACTION = 'primary'
BUDGETS = (FRACTION, 1, 2, 4, 8, 'all')


@dataclass(frozen=True)
class Arc:
    src: int
    end: int
    cost: int
    action: str
    repair: bool
    event: tuple | None
    accepted: int


def budget_of(label, n):
    if label == FRACTION:
        return (n + 89) // 90
    if label == 'all':
        return n
    if not isinstance(label, int) or label < 0:
        raise ValueError(label)
    return min(n, label)


def build_graph(trace, prices, actions=CORE):
    costs = {a: round(prices[a]*1e6) for a in actions}
    assert all(v > 0 for v in costs.values())
    n = len(trace['edges'])
    rows = []
    for i, row in enumerate(trace['edges']):
        assert i == row['i']
        arcs = []
        for action in actions:
            if action == 'ar':
                arcs.append(Arc(i, i+1, costs[action], action, False, None, 0))
                continue
            family, k = action[:-1], action[-1]
            d = row[family]
            raw = d['raw'][k]
            event = (i, family) if raw['wrong'] is not None else None
            arcs.append(Arc(i, i+raw['L'], costs[action], action, False, event, raw['accepted']))
            if event is not None:
                fixed = d['fixed'][k]
                arcs.append(Arc(i, i+fixed['L'], costs[action], action, True, event, fixed['accepted']))
        assert all(i < a.end <= n for a in arcs)
        rows.append(arcs)
    return rows


def trace_path(choices):
    path = []
    i = 0
    while i < len(choices):
        arc = choices[i]
        assert i == arc.src and arc.end > i
        path.append(arc)
        i = arc.end
    return path


def shortest(graph, allowed=frozenset()):
    """Allow any subset of a *preselected* set of repairs, or all when allowed=None."""
    n = len(graph)
    costs = [0]*(n+1)
    choices = [None]*n
    for i in range(n-1, -1, -1):
        best = None
        for a in graph[i]:
            if a.repair and allowed is not None and a.event not in allowed:
                continue
            v = a.cost + costs[a.end]
            if best is None or v < best or (v == best and choices[i].repair and not a.repair):
                best, choices[i] = v, a
        costs[i] = best
    return costs, trace_path(choices)


def optimum(graph, budget):
    """Joint action/repair oracle. A path leaves each start at most once."""
    n = len(graph)
    if budget >= n:
        values, actions = shortest(graph, None)
        return values[0], actions
    assert budget >= 0
    table = [[0]*(n+1) for _ in range(budget+1)]
    choices = [[None]*n for _ in range(budget+1)]
    for b in range(budget+1):
        for i in range(n-1, -1, -1):
            best = None
            for a in graph[i]:
                if b < int(a.repair):
                    continue
                v = a.cost + table[b-int(a.repair)][a.end]
                if best is None or v < best or (v == best and choices[b][i].repair and not a.repair):
                    best, choices[b][i] = v, a
            table[b][i] = best
    path, b, i = [], budget, 0
    while i < n:
        a = choices[b][i]
        path.append(a)
        b -= int(a.repair)
        i = a.end
    assert b >= 0 and sum(a.cost for a in path) == table[budget][0]
    return table[budget][0], path


def perfect(graph):
    """Constant action costs and maximal jumps. Lower bound with no draft errors."""
    n = len(graph)
    cost = [0]*(n+1)
    for i in range(n-1, -1, -1):
        cost[i] = min(a.cost + cost[min(n, i + (1 if a.action == 'ar' else int(a.action[-1])+1))]
                      for a in graph[i] if not a.repair)
    return cost[0]


def scores(trace, graph, V, path):
    baseline = {a.src: a.action for a in path}
    events = {}
    for i, arcs in enumerate(graph):
        normal = {a.action: a for a in arcs if not a.repair}
        for fixed in arcs:
            if not fixed.repair:
                continue
            orig = normal[fixed.action]
            ev = orig.event
            raw = trace['edges'][i][ev[1]]
            wrong = raw['raw'][orig.action[-1]]['wrong']
            # value: marginal from the specified original action. advantage:
            # additionally account for taking this action instead of the best one at i.
            delta = fixed.end-orig.end
            entry = dict(value=V[orig.end]-V[fixed.end],
                         advantage=V[i]-orig.cost-V[fixed.end], delivery=delta,
                         accept=fixed.accepted-orig.accepted, small_margin=-raw['margins'][wrong],
                         early=-wrong, on_path=delta if baseline.get(i) == orig.action else -1)
            if ev not in events:
                events[ev] = entry
            else:
                events[ev] = {key: max(events[ev][key], v) for key, v in entry.items()}
    return events


def ranking(items, number):
    keys = sorted(items)
    rng = Random(SEED+number)
    rng.shuffle(keys)
    result = {}
    for name in RANKED:
        sequence = sorted(keys, key=lambda ev: items[ev][name], reverse=True)
        if name == 'on_path':
            sequence = [ev for ev in sequence if items[ev][name] >= 0]
        result[name] = sequence
    return result


def serialise(path):
    return [[a.src, a.action, int(a.repair), a.end] for a in path]


def case(trace, prices, number, actions=CORE, budgets=BUDGETS, random_reps=128, keep_paths=True):
    g = build_graph(trace, prices, actions)
    n = len(g)
    V, original = shortest(g)
    all_cost, all_path = shortest(g, None)
    best_possible = perfect(g)
    assert best_possible <= all_cost[0] <= V[0]
    vals = scores(trace, g, V, original)
    order = ranking(vals, number)
    individual = dict(id=trace['id'], category=trace['category'], n=n, baseline_ns=V[0],
                      unrestricted_ns=all_cost[0], perfect_ns=best_possible, events=len(vals),
                      baseline_rounds=len(original), budgets={})
    if keep_paths:
        individual.update(baseline=serialise(original), unrestricted=serialise(all_path),
                          scores=[dict(i=i, family=f, **v) for (i, f), v in vals.items()])
    cached = {}
    for label in budgets:
        B = budget_of(label, n)
        cache_key = B, label == 'all'
        if cache_key in cached:
            individual['budgets'][str(label)] = cached[cache_key]
            continue
        ceiling, path = optimum(g, B)
        assert all_cost[0] <= ceiling <= V[0]
        totals = dict(oracle=ceiling)
        routes = {'oracle': serialise(path)}
        selected = {}
        used = {'oracle': sum(a.repair for a in path)}
        # All rankings receive identical after-the-fact action selection.
        for name, items in order.items():
            pick = items if label == 'all' else items[:B]
            c, path = shortest(g, set(pick))
            assert ceiling <= c[0] <= V[0]
            totals[name] = c[0]
            used[name] = sum(a.repair for a in path)
            if keep_paths:
                routes[name] = serialise(path)
                selected[name] = pick
        if B >= len(vals) or label == 'all':
            totals['random'] = all_cost[0]
        else:
            rng = Random(SEED + 100000 + number)
            keys = sorted(vals)
            draws = []
            for _ in range(random_reps):
                pick = rng.sample(keys, B)
                draws.append(shortest(g, set(pick))[0][0])
            assert min(draws) >= ceiling
            totals['random'] = sum(draws)/len(draws)
        item = dict(B=None if label == 'all' else B, cost_ns=totals, used=used)
        if keep_paths:
            item.update(paths=routes, selected=selected)
        individual['budgets'][str(label)] = cached[cache_key] = item
    return individual
