"""Real GPU reachability check, using future-dependent action plans and injected tokens."""
import random
import time

import torch
from paths import RESULTS, SEED, read, traces, write
from planning import FRACTION, SIMPLE, build_graph
from recovery_runtime import commit_until_eos
from transitions import methods


def compile_path(path, trace, prices):
    """Resolve the path and the teacher token outside the timed region."""
    options = methods(trace['category'])
    graph = build_graph(trace, prices)
    steps, price_ns = [], 0
    expected = 0
    for i, action, repaired, end in path:
        assert i == expected
        arc, = [a for a in graph[i] if a.action == action and a.repair == bool(repaired)]
        assert end == arc.end
        price_ns += arc.cost
        force_j, teacher = -1, -1
        if repaired:
            j = trace['edges'][i][action[:-1]]['raw'][action[-1]]['wrong']
            force_j, teacher = j, trace['tokens'][i+1+j]
        bank, k = options[action]
        steps.append((bank, k, force_j, teacher))
        expected = end
    assert expected == len(trace['tokens'])-1
    return steps, price_ns


def execute(r, ids, eos, steps):
    """Natural commits are recomputed from target logits. Positions never come from labels."""
    torch.cuda.synchronize()
    before = time.perf_counter()
    r.prefill(ids)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    tokens = [int(r.token.item())]
    delivered = []
    for bank, k, force_j, teacher in steps:
        prefix = ids.shape[1]+len(tokens)-1
        if not k:
            r.replay('full', 1)
            tokens.append(int(r.token.item()))
        else:
            r.inputs[k+1][:, :1].copy_(r.token)
            r.start.fill_(prefix)
            for j in range(k):
                r.replay(bank, 1)
                if j == force_j:
                    r.token.fill_(teacher)
                r.drafts[:, j:j+1].copy_(r.token)
            r.inputs[k+1][:, 1:].copy_(r.drafts[:, :k])
            r.start.fill_(prefix)
            verified = r.replay('full', k+1)
            proposed, target = torch.stack([r.inputs[k+1][0], verified[0]]).tolist()
            new, _, _ = commit_until_eos(proposed[1:], target, eos, 2048-len(tokens))
            tokens.extend(new)
            r.token.fill_(new[-1])
            r.start.fill_(ids.shape[1]+len(tokens)-1)
        delivered.append(len(tokens)-1)
        if tokens[-1] in eos:
            break
    torch.cuda.synchronize()
    return dict(P_ms=(tick-before)*1000, D_ms=(time.perf_counter()-tick)*1000,
                tokens=tokens, ends=delivered, eos=tokens[-1] in eos)


def replay(a, r, rows, eos, start, compatible):
    src, = [RESULTS / s for s in a.resume]
    compatible(a.out, src)
    traces_in = traces(src, rows)
    analysis = src / 'analysis'
    cases = read(analysis / 'cases.json')
    result = read(analysis / 'summary.json')
    totals = result['main']['budgets'][FRACTION]
    simple = min([m for m in SIMPLE if m != 'random'], key=totals['methods_ms'].get)
    names = ['baseline', simple, 'value', 'oracle']
    write(a.out / 'design.json', dict(source=src.name, names=names, simple=simple,
          repetitions=3, seed=SEED, best_simple_including_random=totals['best_simple'],
          note='Offline action paths and forced replacements use future labels. No online policy.'))
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    for num in order:
        ids = torch.tensor([rows[num]['input_ids']], device='cuda')
        c, trace = cases[num], traces_in[num]
        assert c['id'] == trace['id'] == rows[num]['id']
        stats = c['budgets'][FRACTION]
        routes = dict(baseline=c['baseline'], **{m: stats['paths'][m] for m in names[1:]})
        prices = dict(baseline=c['baseline_ns'], **stats['cost_ns'])
        plans = {}
        for name, path in routes.items():
            steps, total = compile_path(path, trace, result['prices_ms'])
            assert total == prices[name]
            plans[name] = steps
        records = []
        for rep in range(3):
            sequence = list(names)
            random.Random(SEED+77+rep*1000+num).shuffle(sequence)
            outputs = {}
            for name in sequence:
                v = execute(r, ids, eos, plans[name])
                outputs[name] = v
                if (v['tokens'] != trace['tokens'] or not v['eos'] or
                    v['ends'] != [item[-1] for item in routes[name]]):
                    write(a.out / 'failure.json', dict(id=c['id'], rep=rep, strategy=name, actual=v,
                                                       expected_path=routes[name]))
                    raise RuntimeError('Offline path not reachable under actual autoregressive rollouts')
            records.append(dict(rep=rep, order=sequence, outputs=outputs))
        write(a.out / f'replay{num:02d}.json', dict(id=c['id'], category=c['category'], records=records))
        print('REPLAY', num, c['id'], round(time.monotonic()-start, 1))
    write(a.out / 'complete.json', dict(count=len(rows), seconds=time.monotonic()-start,
                                       peak_bytes=torch.cuda.max_memory_allocated()))
