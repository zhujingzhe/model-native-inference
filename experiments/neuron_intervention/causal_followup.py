"""V3: gradient-nominated neurons, finite interventions, matched active budgets.

No checkpoint training, no online labels or gradients, no inference speed claim.
Training and sharded held-out evaluation are separate CLI stages.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from pilot import Harness, dump, ridge_fit, choose_gate, gate_active, rank_outputs, stats


def make_chain_data(counts, seed=731901, excluded=()):
    """All tracking operations feed the final target; arithmetic never erases it.

    Depth is syntactic dependency depth, not a lower bound on mental computation.
    Excluded signatures from previous experiments are never reused.
    """
    seen, data = set(excluded), {}
    for si, (split, n) in enumerate(counts.items()):
        rng, rows = random.Random(seed + si*100003), []
        for i in range(n):
            task, lang = (i//2) % 2, 'zh' if i % 2 else 'en'
            steps = (1, 2, 4, 8)[(i//4) % 4]
            for attempt in range(10000):
                if task == 0:
                    initial = [rng.randrange(10) for _ in range(3)]
                    state = dict(zip('abc', initial))
                    src = rng.choice(list('abc'))
                    ops = []
                    for _ in range(steps):
                        dst = rng.choice([v for v in 'abc' if v != src])
                        mul, bias = rng.choice([1, 3, 7, 9]), rng.randrange(1, 10)
                        ops.append(['chain', dst, src, mul, bias])
                        state[dst] = (mul*state[src] + bias) % 10
                        src = dst
                    signature = json.dumps([task, initial, ops, src])
                    answer = state[src]
                    program = '; '.join(f'{k}={v}' for k, v in zip('abc', initial)) + '\n'
                    program += '\n'.join(f'{dst} = ({mul}*{source} + {bias}) % 10'
                                          for _, dst, source, mul, bias in ops)
                    question = f'最后的 {src} 是多少？' if lang == 'zh' else f'Final {src}?'
                else:
                    initial = rng.randrange(10)
                    answer, expression, ops = initial, str(initial), []
                    for _ in range(steps):
                        op = rng.choice(['+', '-', '*'])
                        v = rng.choice([3, 7, 9]) if op == '*' else rng.randrange(1, 10)
                        ops.append([op, v])
                        answer = (answer+v if op == '+' else answer-v if op == '-' else answer*v) % 10
                        expression = f'({expression} {op} {v})'
                    signature = json.dumps([task, initial, ops])
                    program, question = expression + ' % 10', '结果是多少？' if lang == 'zh' else 'Value?'
                if signature not in seen:
                    seen.add(signature)
                    break
            else:
                raise RuntimeError('Unique problem space exhausted')
            zh = ['请准确计算，只输出一个数字（0到9），不要解释。',
                  '请在心中计算，回答只能包含一位十进制数字。',
                  '仅给出最终的一位数字，不要推理过程或其他文字。',
                  '完成下面的题目，只用一个数字作答。',
                  '请给出结果，只回答一个0到9的数字。']
            en = ['Solve exactly. Return just one digit (0-9), without explanation.',
                  'Work out the answer internally; output a single decimal digit only.',
                  'Give only the final digit, with no reasoning or other text.',
                  'Answer this exercise using exactly one digit and nothing else.',
                  'Provide the result as a single digit from 0 to 9.']
            rules = ('按顺序执行赋值。% 10 表示取0到9之间的非负余数。' if lang == 'zh' else
                     'Execute assignments in order. % 10 means the nonnegative remainder.')
            prompt = (zh if lang == 'zh' else en)[si] + '\n' + rules + '\n' + program + '\n' + question
            rows.append(dict(id=f'{split}-{i:04d}', split=split, task='tracking' if task==0 else 'arithmetic',
                             language=lang, steps=steps, answer=answer, prompt=prompt, program_signature=signature))
        data[split] = rows
    return data


def prior_signatures():
    excluded = set()
    for name in ('dense', 'dense_v2', 'dense_v3_smoke'):
        path = Path(__file__).parent / 'results' / name / 'dataset.json'
        if path.exists():
            for rows in json.loads(path.read_text()).values():
                excluded.update(r['program_signature'] for r in rows)
    return excluded


def attribution(h, li):
    """Derivative of offline true-answer log p w.r.t. neuron multiplicative gain.

    Only the current last-position residual is differentiated. Prefix KV remains
    constant. This is a local proxy; actual finite interventions are evaluated later.
    """
    saved = [(layer.keys, layer.values) for layer in h.cache.layers]
    try:
        with torch.inference_mode(False), torch.enable_grad():
            x = h.hidden[li].detach().clone().requires_grad_(True)
            positions = h.position_ids.clone()
            embeddings = tuple(v.clone() for v in h.position_embeddings)
            z = x
            for layer in h.body.layers[li+1:]:
                z = layer(z, position_ids=positions, attention_mask=None, past_key_values=h.cache,
                          use_cache=True, position_embeddings=embeddings)
            logits = h.model.lm_head(h.body.norm(z)).float().reshape(-1)
            logp = logits[h.digit_ids[h.answer]] - logits.logsumexp(0)
            grad, = torch.autograd.grad(logp, x)
            forward_diff = float((logits.detach()-h.logits.float().reshape(-1)).abs().max())
            grad = grad.detach().float().reshape(-1)
        with torch.no_grad():
            acts, m = h.activations(li), h.body.layers[li].mlp
            if not h.moe:
                scores = acts['flat'].float() * (m.down_proj.weight.float().T @ grad)
                exposure = np.ones(1, dtype=np.int32)
            else:
                expert = m.experts
                scores = torch.zeros(expert.num_experts*expert.intermediate_dim, device=h.device)
                exposure = np.zeros(expert.num_experts, dtype=np.int32)
                for e, (a, weight) in acts['per_expert'].items():
                    values = a.float().reshape(-1) * weight.float() * (expert.down_proj[e].float().T @ grad)
                    scores[e*expert.intermediate_dim:(e+1)*expert.intermediate_dim] = values
                    exposure[e] = 1
            assert torch.isfinite(scores).all(), 'non-finite attribution'
            return scores.cpu().numpy(), exposure, forward_diff
    finally:
        for layer, (keys, values) in zip(h.cache.layers, saved):
            layer.keys, layer.values = keys, values


def top_per_expert(values, k, offset=0):
    return [np.argsort(row, kind='stable')[-offset-k:len(row)-offset if offset else None].astype(int).tolist()
            for row in np.asarray(values)]


def candidates_from_discovery(scores, exposures, magnitudes, experts, width):
    """Eight finite-intervention candidates per family; test never participates."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1, experts, width)
    ex = np.asarray(exposures)
    n = ex.sum(0).clip(1)
    mean = s.sum(0) / n[:, None]
    variance = np.maximum(0, (s*s).sum(0)/n[:, None] - mean*mean)
    se = np.sqrt(variance / np.maximum(n[:, None]-1, 1))
    mag = np.asarray(magnitudes).mean(0).reshape(experts, width)
    k = 16 if experts > 1 else 128
    # Unseen experts have no causal estimate; document a deterministic magnitude fallback.
    def causal_rank(direction, conservative):
        rank = direction*mean - (se if conservative else 0)
        rank[n < 4] = mag[n < 4]
        return top_per_expert(rank, k)
    definitions = {
        'causal': [('negative_mean', causal_rank(-1, False)), ('negative_stable', causal_rank(-1, True)),
                   ('positive_mean', causal_rank(1, False)), ('positive_stable', causal_rank(1, True))],
        'random': [(f'seed{i}', [np.random.default_rng(2300+17*i+e).choice(width, k, replace=False).tolist()
                                for e in range(experts)]) for i in range(4)],
        'magnitude': [('static_top', top_per_expert(mag, k)), ('static_next', top_per_expert(mag, k, k)),
                      ('dynamic_top', None), ('dynamic_next', None)]}
    result = []
    for family, groups in definitions.items():
        for group, channels in groups:
            for gain in (.75, 1.25):
                result.append(dict(name=f'{family}_{group}_g{gain}', family=family, group=group,
                                   channels=channels, gain=gain, per_expert_count=k))
    return result, dict(expert_discovery_exposure=n.tolist(), causal_fallback_experts=np.where(ex.sum(0)<4)[0].tolist())


def resolve(h, li, policy):
    """Same 128 currently routed coordinates for every selection method."""
    acts = h.activations(li)
    width = h.config.moe_intermediate_size if h.moe else h.config.intermediate_size
    routed = list(acts['per_expert']) if h.moe else [0]
    k, indices = policy['per_expert_count'], []
    for e in routed:
        if policy['channels'] is None:
            a = acts['flat'][e*width:(e+1)*width].abs()
            offset = k if policy['group'].endswith('next') else 0
            ch = a.argsort(stable=True, descending=True)[offset:offset+k].tolist()
        else:
            ch = policy['channels'][e]
        indices.extend(e*width+c for c in ch)
    assert len(indices) == len(set(indices)) == 128, (len(indices), len(set(indices)))
    return dict(kind='neurons', layer=li, indices=indices, gain=policy['gain'])


def evaluate(h, li, policy):
    resolved = resolve(h, li, policy)
    return h.replay(resolved), h.features(li, resolved['indices']), resolved['indices']


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'frozen_policy.json').exists():
        raise RuntimeError('A frozen run already exists; use a new output directory')
    counts = dict(discovery=96, calibration=64, validation=96, test_a=256, test_b=256)
    if args.smoke:
        counts = dict.fromkeys(counts, 4)
    excluded = prior_signatures()
    data = make_chain_data(counts, args.seed, excluded)
    dump(out/'dataset.json', data)
    started = time.monotonic()
    def log(msg):
        print(f'[{time.monotonic()-started:.1f}s] {msg}', flush=True)
    h = Harness(args.model)
    li = h.layers[1]  # Fixed 2/3 depth, not last round's winning layer.
    experts = h.config.num_experts if h.moe else 1
    width = h.config.moe_intermediate_size if h.moe else h.config.intermediate_size
    meta = dict(model=args.model, seed=args.seed, counts=counts, layer_one_based=li+1,
                experts=experts, width=width, active_neuron_budget=128,
                excluded_prior_signatures=len(excluded), torch=torch.__version__,
                protocol='causal_nomination_matched_active_budget_v3', gpu=torch.cuda.get_device_name())
    dump(out/'metadata.json', meta)
    disc, scores, exposures, magnitudes, diffs = [], [], [], [], []
    for i, row in enumerate(data['discovery']):
        r = h.begin(row)
        if i == 0:
            meta['noop_logit_diffs'] = h.check_noop()
        s, ex, diff = attribution(h, li)
        assert np.abs(s).max() > 0, 'zero gradient attribution'
        scores.append(s); exposures.append(ex); diffs.append(diff)
        magnitudes.append(h.activations(li)['flat'].abs().float().cpu().numpy())
        disc.append(r)
        if (i+1)%8 == 0 or i+1 == len(data['discovery']):
            log(f'discovery {i+1}/{len(data["discovery"])}, grad forward diff={diff:.4g}')
    assert all(p.grad is None and not p.requires_grad for p in h.model.parameters())
    meta['gradient_forward_max_logit_diff'] = max(diffs)
    dump(out/'metadata.json', meta)
    dump(out/'discovery.json', disc)
    np.savez_compressed(out/'attribution.npz', scores=np.asarray(scores, dtype=np.float32),
                        exposures=np.asarray(exposures), magnitudes=np.asarray(magnitudes, dtype=np.float16))
    candidates, audit = candidates_from_discovery(scores, exposures, magnitudes, experts, width)
    dump(out/'candidates.json', candidates)
    dump(out/'nomination_audit.json', audit)
    del scores, exposures, magnitudes

    # Actual finite interventions, not gradients, choose one policy per family.
    calibration, feature_rows = [], []
    for i, row in enumerate(data['calibration']):
        r = h.begin(row)
        fs = {}
        for p in candidates:
            r[p['name']], fs[p['name']], _ = evaluate(h, li, p)
        calibration.append(r); feature_rows.append(fs)
        if (i+1)%8 == 0 or i+1 == len(data['calibration']):
            log(f'finite intervention calibration {i+1}/{len(data["calibration"])}')
    dump(out/'calibration.json', calibration)
    selected, fits = {}, {}
    for family in ('causal', 'random', 'magnitude'):
        p = max([p for p in candidates if p['family']==family],
                key=lambda p: rank_outputs([r[p['name']] for r in calibration]))
        selected[family] = p
        x = np.asarray([f[p['name']] for f in feature_rows])
        y = [np.clip(r[p['name']]['logp']-r['baseline']['logp'], -2, 2) for r in calibration]
        fits[family] = {str(dim): ridge_fit(x[:, :dim], y) for dim in (14, 19)}
        log(f'selected {family}: {p["name"]}')
    dump(out/'selected_after_calibration.json', selected)

    validation, val_features = [], []
    for i, row in enumerate(data['validation']):
        r = h.begin(row)
        fs = {}
        for family, p in selected.items():
            r[family], fs[family], _ = evaluate(h, li, p)
        validation.append(r); val_features.append(fs)
        if (i+1)%8 == 0 or i+1 == len(data['validation']):
            log(f'gate validation {i+1}/{len(data["validation"])}')
    thresholds = {}
    for family in selected:
        x = np.asarray([f[family] for f in val_features])
        thresholds[family] = {str(dim): choose_gate(fits[family][str(dim)], x[:, :dim],
            [r['baseline'] for r in validation], [r[family] for r in validation]) for dim in (14, 19)}
    dump(out/'validation.json', validation)
    dump(out/'frozen_policy.json', dict(layer=li, selected=selected, fits=fits, thresholds=thresholds,
                                      nomination_audit=audit,
                                      active_budget=128, test_policy_changes_forbidden=True))
    log(f'frozen policy, thresholds={thresholds}')


def test(args):
    out = Path(args.out)
    target = out/f'test_shard_{args.shard}.json'
    if target.exists():
        raise RuntimeError('Test shard exists; refusing to overwrite')
    bundle = json.loads((out/'frozen_policy.json').read_text())
    data = json.loads((out/'dataset.json').read_text())
    all_rows = data['test_a']+data['test_b']
    assert 0 <= args.shard < args.shards
    rows = all_rows[len(all_rows)*args.shard//args.shards:len(all_rows)*(args.shard+1)//args.shards]
    h, result = Harness(args.model), []
    started = time.monotonic()
    li = bundle['layer']
    for i, row in enumerate(rows):
        r = h.begin(row)
        r['split'] = row['split']
        for family, p in bundle['selected'].items():
            r[family+'_uniform'], x, indices = evaluate(h, li, p)
            r[family+'_active_count'] = int((h.activations(li)['flat'][indices] != 0).sum())
            r[family+'_indices'] = indices
            if family == 'causal':
                width = h.config.moe_intermediate_size if h.moe else h.config.intermediate_size
                fallback = set(bundle.get('nomination_audit', {}).get('causal_fallback_experts', []))
                r['causal_fallback_coordinates'] = sum(j//width in fallback for j in indices)
            for dim, kind in ((14, 'confidence'), (19, 'module')):
                active = gate_active(bundle['fits'][family][str(dim)], x[:dim],
                                     bundle['thresholds'][family][str(dim)])
                name = family+'_'+kind
                r[name] = r[family+'_uniform'] if active else r['baseline']
                r[name+'_active'] = active
        result.append(r)
        if (i+1)%16 == 0 or i+1 == len(rows):
            dump(out/f'test_shard_{args.shard}_progress.json', result)
            print(f'[{time.monotonic()-started:.1f}s] shard {args.shard}: {i+1}/{len(rows)}', flush=True)
    dump(target, result)


def summarize(args):
    out = Path(args.out)
    data = json.loads((out/'dataset.json').read_text())
    ordered = data['test_a']+data['test_b']
    by_id = {}
    for shard in range(args.shards):
        for row in json.loads((out/f'test_shard_{shard}.json').read_text()):
            assert row['id'] not in by_id, row['id']
            by_id[row['id']] = row
    assert set(by_id) == {r['id'] for r in ordered}
    rows = [by_id[r['id']] for r in ordered]
    names = ['baseline'] + [f'{f}_{p}' for f in ('causal','random','magnitude') for p in ('uniform','confidence','module')]
    summary = dict(metadata=json.loads((out/'metadata.json').read_text()),
                   metrics={n:stats(rows,n) for n in names},
                   per_split={s:{n:stats([r for r in rows if r['split']==s],n) for n in names}
                              for s in ('test_a','test_b')},
                   per_task={s:{n:stats([r for r in rows if r['task']==s],n) for n in names}
                             for s in ('tracking','arithmetic')},
                   format_compliance={n:sum(r[n]['valid_digit'] for r in rows)/len(rows) for n in names},
                   active_budget_ranges={f:[min(r[f+'_active_count'] for r in rows),max(r[f+'_active_count'] for r in rows)]
                                         for f in ('causal','random','magnitude')},
                   causal_fallback_coordinate_fraction=sum(r['causal_fallback_coordinates'] for r in rows)/(len(rows)*128))
    # Direct method comparisons, not merely each method vs the native model.
    comparisons = {}
    for other in ('random','magnitude'):
        for kind in ('uniform','module'):
            renamed = [dict(baseline=r[other+'_'+kind], treatment=r['causal_'+kind]) for r in rows]
            comparisons['causal_vs_'+other+'_'+kind] = stats(renamed,'treatment')
    summary['direct_comparisons'] = comparisons
    dump(out/'test.json', rows)
    dump(out/'summary.json', summary)
    for n, m in summary['metrics'].items():
        print(n, m['correct'], '/', m['n'], 'repair/break',m['repaired'],m['broken'],flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['train','test','summarize'], required=True)
    p.add_argument('--model')
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=731901)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1701)
    np.random.seed(1701)
    {'train':train,'test':test,'summarize':summarize}[args.stage](args)


if __name__ == '__main__':
    main()
