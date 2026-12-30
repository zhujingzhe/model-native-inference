"""Recompute descriptive diagnostics from saved Qwen3-8B outputs. Standard library only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, zip_longest
import json
from pathlib import Path
from statistics import median
import sys
import time

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
S08 = EXP / 'sparse_self_draft/results/longrun_20260930'
C02 = EXP / 'speculative_correctness/results/a_regression_resume2'
C04 = EXP / 'category_draft_recovery/results/natural'
EOS = {151645, 151643}
INPUTS = {}


def read(path):
    raw = path.read_bytes()
    INPUTS[str(path.relative_to(EXP))] = sha256(raw).hexdigest()
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in raw.splitlines()]
    return json.loads(raw)


def cut(tokens):
    for j, tok in enumerate(tokens):
        if tok in EOS:
            return tokens[:j+1]
    return tokens


def first(ref, cand):
    for j, (x, y) in enumerate(zip_longest(ref, cand)):
        if x != y:
            return [j, x, y]
    return None


def divergence(data, ref, truncated=False):
    methods = [m for m in data if m != ref]
    ids = sorted(data[ref])
    assert all(sorted(rs) == ids for rs in data.values())
    tokens = {m: {i: cut(row['tokens']) if truncated else row['tokens']
                  for i, row in rs.items()} for m, rs in data.items()}
    changes = {i: {m: first(tokens[ref][i], tokens[m][i]) for m in methods} for i in ids}
    diffs = {m: {i for i in ids if changes[i][m] is not None} for m in methods}
    pairs = {}
    for a, b in combinations(methods, 2):
        overlap = diffs[a] & diffs[b]
        pairs[f'{a}+{b}'] = dict(
            both_differ=len(overlap), either_differs=len(diffs[a] | diffs[b]),
            same_first=sum(changes[i][a] == changes[i][b] for i in overlap),
            same_output=sum(tokens[a][i] == tokens[b][i] for i in ids))
    common = set.intersection(*diffs.values())
    return dict(n=len(ids), reference=ref, mismatches={m: len(d) for m, d in diffs.items()},
                pairs=pairs, all_differ=len(common),
                same_first_all=sum(all(changes[i][m] == changes[i][methods[0]]
                                       for m in methods) for i in common)), changes


def framework(folder, n, quality=False):
    base = S08 / ('framework_' + folder)
    config = read(base / 'design.json')
    records = read(base / ('records.jsonl' if quality else 'records.json'))
    grouped = defaultdict(list)
    for row in records:
        if row.get('concurrency', 1) == 1:
            grouped[row['id']].append(row)
    assert len(grouped) == n
    out = {}
    for ident, rs in grouped.items():
        rs.sort(key=lambda r: r.get('repeat', 0))
        assert [r.get('repeat', 0) for r in rs] == ([0] if quality else [0, 1, 2])
        assert all(r['tokens'] == rs[0]['tokens'] for r in rs)
        assert all(0 < len(r['tokens']) <= config['tokens'] for r in rs)
        if not quality:
            assert all(len(r['tokens']) == config['tokens'] == 64 for r in rs)
        out[ident] = dict(tokens=rs[0]['tokens'], dataset=rs[0]['dataset'],
                          truncated=rs[0].get('truncated'),
                          **{k: median(r[k] for r in rs) for k in
                             ('prefill_ms', 'decode_ms', 'total_ms')})
    return out


def oracle(costs, baseline, choices):
    winners = {i: min(choices, key=row.get) for i, row in costs.items()}
    base = sum(row[baseline] for row in costs.values())
    opt = sum(row[winners[i]] for i, row in costs.items())
    n = len(costs)
    return dict(n=n, baseline=baseline, candidates=choices, baseline_mean_ms=base/n,
                oracle_mean_ms=opt/n, reduction_pct=100*(base-opt)/base,
                winners=dict(Counter(winners.values())))


def framework_choices(data):
    a, b = data['dflash'], data['full8']
    ids = sorted(a)
    same = [i for i in ids if a[i]['tokens'] == b[i]['tokens']]
    ref = [i for i in ids if a[i]['tokens'] == data['native_v2'][i]['tokens']]
    both = sorted(set(same) & set(ref))
    selections = dict(all=ids, equal_outputs=same, dflash_equals_native=ref, both_equal_native=both)
    out = {}
    for name, selected in selections.items():
        if not selected:
            out[name] = dict(n=0)
            continue
        costs = {i: {m: data[m][i]['total_ms'] for m in ('dflash', 'full8')} for i in selected}
        means = {m: {k: sum(rs[i][k] for i in selected)/len(selected)
                     for k in ('prefill_ms', 'decode_ms', 'total_ms')} for m, rs in data.items()}
        out[name] = dict(method_means=means, choice=oracle(costs, 'dflash', ['dflash', 'full8']))
    return out


def natural(rows):
    base = 'fullw8_k8'
    ids = [r['id'] for r in rows]
    outputs = {r['id']: r['outputs'] for r in rows}
    methods = sorted(outputs[ids[0]])
    drafts = [base] + [m for m in methods if m not in ('ar', base)]
    assert len(outputs) == len(ids) and len(drafts) == 9
    methods = drafts + ['ar']
    for rs in outputs.values():
        assert set(rs) == set(methods)
        for v in rs.values():
            assert v['eos'] and not v['truncated'] and v['tokens'] == rs['ar']['tokens']
            assert v['tokens'][-1] in EOS and cut(v['tokens']) == v['tokens']
            assert v['d_tokens'] == len(v['tokens']) - 1 and len(v['tokens']) + 9 < 2048
    d = {i: {m: r[m]['decode_ms'] for m in methods} for i, r in outputs.items()}
    total = {i: {m: d[i][m] + r[m]['prefill_ms'] for m in methods} for i, r in outputs.items()}
    tokens = {i: r['ar']['d_tokens'] for i, r in outputs.items()}
    counts = {i: {m: r[m]['rounds'] for m in drafts} for i, r in outputs.items()}
    # Single pooled price per method even for the separate math and code summaries.
    prices = {m: sum(d[i][m] for i in ids)/sum(counts[i][m] for i in ids) for m in drafts}
    priced = {i: {m: prices[m]*counts[i][m] for m in drafts} for i in ids}
    groups = {g: [r['id'] for r in rows if r['category'] == g] for g in ('math', 'code')}
    assert len(groups['math']) == len(groups['code']) == 32
    sets = dict(category=[base, 'trained_category_k4', 'trained_category_k8'],
                drafts=drafts, all=methods)
    out = {}
    for g, keys in dict(all=ids, **groups).items():
        stats = {}
        n = len(keys)
        for m in methods:
            dec = sum(d[i][m] for i in keys)
            end = sum(total[i][m] for i in keys)
            s = stats[m] = dict(prefill_ms=(end-dec)/n, decode_ms=dec/n, total_ms=end/n)
            if m == 'ar':
                continue
            width = int(m.rsplit('_k', 1)[1])+1
            floors = {i: (tokens[i]+width-1)//width for i in keys}
            assert all(counts[i][m] >= floors[i] > 0 for i in keys)
            actual = sum(counts[i][m] for i in keys)
            ideal = sum(floors.values())
            perfect = sum(d[i][m]*floors[i]/counts[i][m] for i in keys)
            s.update(rounds=actual, min_rounds=ideal, extra_rounds=actual-ideal,
                     exact_min_prompts=sum(counts[i][m] == floors[i] for i in keys),
                     length_slack=width*ideal-sum(tokens[i] for i in keys),
                     extra_slots=width*(actual-ideal), mean_round_ms=dec/actual,
                     perfect_ms=perfect/n, perfect_reduction_pct=100*(dec-perfect)/dec)
        selections = {}
        for name, costs in [('decode', d), ('total', total), ('round_price', priced)]:
            sub = {i: costs[i] for i in keys}
            selections[name] = {k: oracle(sub, base, ms) for k, ms in sets.items()
                                if name != 'round_price' or k != 'all'}
        out[g] = dict(n=n, d_tokens=sum(tokens[i] for i in keys),
                      beyond_128=sum(max(0, tokens[i]-128) for i in keys),
                      methods=stats, oracles=selections)
    for metric in ('decode_ms', 'total_ms'):
        out['all']['best_per_domain_'+metric] = {
            g: min(methods, key=lambda m: out[g]['methods'][m][metric]) for g in groups}
    return out


def run():
    main = {m: framework('test_'+m, 128) for m in
            ('native_v2', 'full8', 'dflash', 'draft', 'sparse75')}
    legacy = framework('test_native_legacy', 128)
    assert set(legacy) == set(main['native_v2'])
    native_diff = sum(r['tokens'] != main['native_v2'][i]['tokens'] for i, r in legacy.items())
    qa = {m: framework('quality_'+m, 112, True) for m in ('native', 'full8', 'dflash')}
    dev = {m: framework(m, 32) for m in ('native_legacy', 'custom_off', 'custom_full8_post', 'dflash')}
    rows = read(C02 / 'records.jsonl')
    assert len({r['id'] for r in rows}) == len(rows) == 96
    groups = dict(test=(main, 'native_v2'), quality=(qa, 'native'), dev=(dev, 'native_legacy'))
    for style in ('native', 'row_head', 'row_linears'):
        proto = {'ar': {r['id']: r['reference'] for r in rows}}
        for m in ('fullw8_k8', 'category_k4'):
            proto[m] = {r['id']: r['outputs'][style+':'+m] for r in rows}
        groups['C02_'+style] = proto, 'ar'
    stats, examples = {}, {}
    for name, (data, ref) in groups.items():
        stats[name], examples[name] = divergence(data, ref)
        stats[name+'_through_eos'], _ = divergence(data, ref, truncated=True)
    stats['native_legacy_vs_v2_differences'] = native_diff
    stats['quality_truncated'] = {m: sum(r['truncated'] for r in rs.values()) for m, rs in qa.items()}
    nat = natural(read(C04 / 'records.jsonl'))
    return dict(divergence=stats, framework=framework_choices(main), natural=nat), examples


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    dest = parser.parse_args().out
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    start, cpu = time.perf_counter(), time.process_time()
    results, examples = run()
    dest.mkdir(exist_ok=False, parents=True)
    for name, data in [('summary', results), ('first_differences', examples),
                       ('run', dict(date='2026-12-29', gpu_hours=0, python=sys.version,
                                    inputs_sha256_relative_to_experiments=INPUTS,
                                    code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                                    protocol_sha256=sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),
                                    wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu))]:
        with (dest / (name+'.json')).open('x') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write('\n')
    print('Wrote', dest)
