"""Post-hoc decomposition. Keep these explanations separate from the T02 gate."""
import argparse
import math
from collections import Counter

import numpy as np

from analyze import old_prices, offline, summarize
from cpu_analysis import reconstruct
from paths import RESULTS, read, selected, traces, write
from planning import (CORE, FRACTION, SIMPLE, build_graph, budget_of, ranking, scores,
                      shortest, optimum)
from robustness import dedup, frontier, pool, static


def reach(graph, allowed=frozenset()):
    # Cheapest prefix to each start through already available actions.
    d = [math.inf]*(len(graph)+1)
    d[0] = 0
    for i, arcs in enumerate(graph):
        for a in arcs:
            if not a.repair or a.event in allowed:
                d[a.end] = min(d[a.end], d[i]+a.cost)
    return d


def gain(graph, V, chosen=frozenset()):
    d = reach(graph, chosen)
    assert d[-1] == V[0]
    entries = {}
    for i, arcs in enumerate(graph):
        for a in arcs:
            if a.repair and a.event not in chosen:
                x = V[0] - (d[i] + a.cost + V[a.end])
                entries[a.event] = max(0, entries.get(a.event,0), x)
    return entries


def explain_one(t, g, number, B):
    V, path = shortest(g)
    events = scores(t, g, V, path)
    whole = gain(g,V)
    assert set(events) == set(whole)
    counts = Counter()
    evidence = []
    baseline = {a.src: a for a in path}
    feasible = {a.event for a in path if a.event is not None}
    for ev, item in events.items():
        i, family = ev
        from_start = whole[ev]
        # Cross-check the forward/backward formula by solving each one-edge graph.
        assert from_start == V[0]-shortest(g,{ev})[0][0]
        assert from_start <= max(0,item['advantage'])
        counts.update(dict(candidates=1, local_positive=int(item['value']>0),
                           reachable_positive=int(from_start>0),
                           visited_error=int(ev in feasible),
                           reach_without_raw_visit=int(from_start>0 and ev not in feasible),
                           value_but_no_global=int(item['value']>0 and from_start==0)))
        evidence.append(dict(id=t['id'], i=i, D=len(g), family=family,
                             error_step=t['edges'][i][family]['raw']['8']['wrong']+1,
                             delta=item['delivery'], V_gain_ms=item['value']/1e6,
                             whole_ms=from_start/1e6,
                             uncorrected_action=baseline[i].action if i in baseline else None))
    # Rerank only among rejections encountered on the original cheapest path.
    restricted = {}
    for ev in feasible:
        i,_ = ev
        a = baseline[i]
        fixed, = [e for e in g[i] if e.action == a.action and e.repair]
        restricted[ev] = dict(events[ev], value=V[a.end]-V[fixed.end], delivery=fixed.end-a.end)
    restricted_orders = ranking(restricted,number)
    alternatives = {f'path_{name}':set(restricted_orders[name][:B]) for name in
                    ('delivery','accept','early','small_margin','value')}
    forwards = {ev:dict(events[ev], value=x) for ev,x in whole.items()}
    alternatives['global_once'] = set(ranking(forwards,number)['value'][:B])
    chosen = set()
    for _ in range(B):
        v,_ = shortest(g,chosen)
        options = gain(g,v,chosen)
        if not options or max(options.values()) <= 0:
            break
        choice = ranking({ev:dict(events[ev], value=x) for ev,x in options.items()},number)['value'][0]
        chosen.add(choice)
    alternatives['global_greedy'] = chosen
    actions = {name: shortest(g,evs)[0][0] for name,evs in alternatives.items()}
    actions['oracle'] = optimum(g,B)[0]
    assert min(actions.values()) == actions['oracle']
    return counts, actions, evidence


def explain(data, prices, actions):
    graphs = [build_graph(t,prices,actions) for t in data]
    summary = summarize(offline(data,prices,actions,labels=(FRACTION,)),FRACTION)
    all_counts, costs, evidence = Counter(),Counter(),[]
    for i,(t,g) in enumerate(zip(data,graphs)):
        counts,candidates,examples = explain_one(t,g,i,budget_of(FRACTION,len(g)))
        all_counts.update(counts)
        costs.update(candidates)
        evidence.extend(examples)
    totals = {a:v/1e6 for a,v in costs.items()}
    assert totals['oracle'] == summary['methods_ms']['oracle']
    best = min(summary['methods_ms'][s] for s in SIMPLE)
    numeric = np.array([[r['delta'],r['V_gain_ms'],r['whole_ms']] for r in evidence])
    associations = {}
    if len(numeric) > 1:
        for j, key in ((1,'delta_vs_V'), (2,'delta_vs_whole')):
            if np.std(numeric[:,0]) > 0 and np.std(numeric[:,j]) > 0:
                associations[key] = float(np.corrcoef(numeric[:,0],numeric[:,j])[0,1])
    ranked = sorted(evidence,key=lambda e:e['V_gain_ms'],reverse=True)
    return dict(primary=summary, counts=all_counts, correlation=associations,
                posthoc_ms=totals, global_greedy_vs_original_best=1-totals['global_greedy']/best,
                original_path_value_vs_delivery=1-totals['path_value']/totals['path_delivery'],
                missed=[e for e in ranked if e['whole_ms']==0][:3],
                useful=sorted(evidence,key=lambda e:e['whole_ms'],reverse=True)[:3])


def main(src, cpu):
    rows = selected()
    if cpu:
        link = read(src/'analysis.json')['source']
        windows = {r['id']: r for r in read(RESULTS / link / 'windows.json')}
        data = [reconstruct(windows[r['id']]) for r in rows]
        prices = old_prices()
        folder = src
    else:
        folder = src/'analysis'
        data = traces(src,rows)
        prices = read(folder / 'summary.json')['prices_ms']
    stats = {key:explain(data,prices,acts) for key,acts in
             [('mixed',CORE),('cat8',('cat8',)),('full8',('full8',))]}
    main_stat = stats['mixed']['primary']
    source = read(src / 'analysis.json') if cpu else read(folder / 'summary.json')
    assert main_stat == source['main']['budgets']['primary']
    graphs = [build_graph(t,prices,CORE) for t in data]
    caps = [budget_of(FRACTION,len(g)) for g in graphs]
    budget = sum(caps)
    curve,assigned = pool([frontier(g,budget) for g in graphs],budget)
    grouped = [dedup(t,g,i,b) for i,(t,g,b) in enumerate(zip(data,graphs,caps))]
    grouped_totals = {k:sum(t['cost_ns'][k] for t in grouped)/1e6 for k in grouped[0]['cost_ns']}
    best = min(grouped_totals[k] for k in SIMPLE)
    best_orig = min(main_stat['methods_ms'][k] for k in SIMPLE)
    fixed = [static(g) for g in graphs]
    totals = {a:sum(c[a] for c in fixed)/1e6 for a in CORE}
    totals['best_per_prompt'] = sum(min(d.values()) for d in fixed)/1e6
    result = dict(posthoc=True, cpu_approximation=cpu, results=stats, static_ms=totals,
                  pooled_oracle_vs_orig=1-curve[-1]/1e6/best_orig, assigned=assigned,
                  distinct_positions=sum(t['targets'] for t in grouped),
                  unique_oracle_vs_simple=1-grouped_totals['oracle']/best)
    write(folder / 'explain.json',result)
    print('static',totals)
    for name,val in stats.items():
        print(name, val['counts'],val['correlation'],val['posthoc_ms'])
    print('pool',result['pooled_oracle_vs_orig'],'dedup',result['unique_oracle_vs_simple'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--cpu',action='store_true')
    args=p.parse_args()
    main(RESULTS / args.run,args.cpu)
