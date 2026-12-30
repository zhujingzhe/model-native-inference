"""Post-hoc sensitivity for the fixed K8 category draft. No extra model calls.

After each repair enumerate the new path and offer the next repair there.
The tie break is earliest visited start. No adjustment to the primary gate.
"""
from collections import Counter, defaultdict
import argparse

from paths import RESULTS, read, selected, traces, write
from planning import build_graph, shortest, optimum, budget_of, FRACTION
from explain import gain


def selected_path(g, enabled):
    """Run with all previously selected fixes actually supplied when reached."""
    i, route = 0, []
    while i < len(g):
        assert len(g[i]) in [1, 2] and not g[i][0].repair
        a = g[i][-1] if g[i][0].event in enabled else g[i][0]
        route.append(a)
        i = a.end
    return route


def adaptive(t, g, B, rule, merge):
    group = defaultdict(set)
    for i, arcs in enumerate(g):
        if len(arcs) == 2:
            j = t['edges'][i]['cat']['raw']['8']['wrong']
            assert arcs[0].end == i+1+j == i+1+arcs[0].accepted
            group[i+1+j].add(arcs[0].event)
    chosen = set()
    for _ in range(B):
        route = selected_path(g,chosen)
        candidates = [a for a in route if a.event is not None and not a.repair]
        if not candidates:
            break
        if rule == 'future':
            v = shortest(g,chosen)[0]
            def key(a):
                return v[a.end]-v[g[a.src][1].end]
        elif rule == 'delivery':
            def key(a):
                return g[a.src][1].end-a.end
        elif rule == 'early':
            def key(a):
                return -a.accepted
        elif rule == 'first':
            def key(a):
                return -a.src
        else:
            raise ValueError(rule)
        pick = max(candidates,key=key)
        assert pick.event not in chosen
        chosen.update(group[pick.end] if merge else {pick.event})
    forced = selected_path(g,chosen)
    cost, route = shortest(g,chosen)
    assert cost[0] <= sum(a.cost for a in forced)
    assert sum(a.repair for a in route) <= B
    return len(route), len(forced)


def compare(src):
    folder = src / 'analysis'
    base = read(folder/'summary.json')
    prices = base['prices_ms']
    data = traces(src, selected())
    graphs = [build_graph(t,prices,('cat8',)) for t in data]
    summary = {}
    for budget in [FRACTION,1,2,4,8]:
        k = str(budget)
        raw = base['fixed']['cat8']['budgets'][k]
        methods = {m:round(v/prices['cat8']) for m,v in raw['methods_ms'].items() if m != 'random'}
        oracle = sum(len(optimum(g,budget_of(budget,len(g)))[1]) for g in graphs)
        assert methods['oracle'] == oracle
        details = {}
        for merge in [False,True]:
            totals = Counter()
            mandatory = Counter()
            for t,g in zip(data,graphs):
                for name in ['first','early','delivery','future']:
                    optional,force = adaptive(t,g,budget_of(budget,len(g)),name,merge)
                    totals[name] += optional
                    mandatory[name] += force
            assert min(totals.values()) >= oracle
            best_simple = min(methods['on_path'],totals['first'],totals['early'],totals['delivery'])
            details['absolute_position' if merge else 'event'] = dict(
                optional_rounds=totals, mandatory_rounds=mandatory,
                best_simple_rounds=best_simple, future_vs_simple=1-totals['future']/best_simple,
                oracle_vs_simple=1-oracle/best_simple)
        summary[k] = dict(standard_rounds=methods, **details)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    src=RESULTS/p.parse_args().run
    result=compare(src)
    write(src / 'analysis/fixed_path.json',result)
    for k,x in result.items():
        print(k,x['standard_rounds']['on_path'],x['standard_rounds']['oracle'])
        for name in ['event','absolute_position']:
            print(name,x[name])
