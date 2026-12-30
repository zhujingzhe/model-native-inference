"""Small EOS-stopped companion evaluation for the fixed-length runtime benchmark.

This deliberately does not replace GraphRunner.generate: checking EOS on the host
requires a synchronization per ordinary token / speculative verification burst.
That cost is timed for both methods. Report this streaming policy separately from
the existing fixed-length benchmark, whose baseline has no per-token host check.
"""
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re
import time

import numpy as np
import torch


def _synchronize(runner):
    # CPU support is solely for deterministic fake-runner unit tests.
    if runner.token.device.type == 'cuda':
        torch.cuda.synchronize(runner.token.device)


def _eos_ids(runner):
    eos = runner.h.model.generation_config.eos_token_id
    if eos is None:
        return set()
    return set(eos) if isinstance(eos, (tuple, list, set)) else {int(eos)}


def _through_eos(tokens, eos_ids):
    for i, token in enumerate(tokens):
        if token in eos_ids:
            return tokens[:i + 1]
    return tokens


@torch.inference_mode()
def generate_eos(runner, ids, n=256, action='full', k=0):
    """Generate at most ``n`` tokens, including the first token and any EOS.

    P ends when the first token is GPU-ready. D includes its host inspection,
    subsequent EOS checks, acceptance, logical KV rewind, and final sync. The EOS
    token counts as emitted. ``accepted``/``bonus`` describe the verified burst;
    ``accepted_emitted``/``bonus_emitted`` exclude anything discarded after EOS.
    As in GraphRunner, unused speculative KV can remain physically allocated but
    is excluded by the logical prefix and overwritten before reuse.
    """
    assert ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 0
    assert 1 <= n <= min(256, runner.history.shape[1])
    # Last emitted token need not itself enter KV; near the limit use serial tail.
    assert ids.shape[1] + n - 1 <= runner.max_cache, 'requested generation exceeds static KV capacity'
    if action != 'full':
        assert k > 0 and k in runner.ks
        assert (action, 1) in runner.graphs and ('full', k + 1) in runner.graphs
    eos_ids = _eos_ids(runner)
    _synchronize(runner)
    before = time.perf_counter()
    runner.prefill(ids)
    _synchronize(runner)
    prefill_ms = (time.perf_counter() - before) * 1000
    started = time.perf_counter()
    generated = [int(runner.token.item())]
    rounds = accepted_total = accepted_emitted = rejected = bonus = bonus_emitted = tail = 0
    discarded_after_eos = 0
    while len(generated) < n and generated[-1] not in eos_ids:
        prefix = ids.shape[1] + len(generated) - 1
        if action == 'full' or n - len(generated) < k + 1:
            runner.start.fill_(prefix)
            runner.replay('full', 1)
            generated.append(int(runner.token.item()))
            tail += int(action != 'full')
            continue
        runner.start.fill_(prefix)
        runner.inputs[k + 1][:, :1].copy_(runner.token)
        for j in range(k):
            runner.replay(action, 1)
            runner.drafts[:, j:j + 1].copy_(runner.token)
        runner.inputs[k + 1][:, 1:].copy_(runner.drafts[:, :k])
        runner.start.fill_(prefix)
        verified = runner.replay('full', k + 1)
        # A single host synchronization exposes both proposals and verification.
        proposals, target = torch.stack([runner.inputs[k + 1][0], verified[0]]).tolist()
        proposals = proposals[1:]
        accepted = 0
        while accepted < k and proposals[accepted] == target[accepted]:
            accepted += 1
        raw_new = proposals[:accepted] + [target[accepted]]
        new = _through_eos(raw_new, eos_ids)
        generated.extend(new)
        accepted_total += accepted
        accepted_emitted += min(accepted, len(new))
        rejected += int(accepted < k)
        bonus += int(accepted == k)
        bonus_emitted += int(accepted == k and len(new) == k + 1)
        discarded_after_eos += len(raw_new) - len(new)
        rounds += 1
        runner.token.fill_(new[-1])
        runner.start.fill_(ids.shape[1] + len(generated) - 1)
    # Expose a consistent logical cursor even when EOS truncates a verified burst.
    runner.start.fill_(ids.shape[1] + len(generated) - 1)
    _synchronize(runner)
    decode_ms = (time.perf_counter() - started) * 1000
    stopped = generated[-1] in eos_ids
    return dict(tokens=generated, actual_tokens=len(generated), d_tokens=len(generated) - 1,
                eos_present=stopped, eos_token_ids=sorted(eos_ids),
                stop_reason='eos' if stopped else 'max_tokens', max_new_tokens=n,
                prefill_ms=prefill_ms, decode_ms=decode_ms,
                rounds=rounds, accepted=accepted_total, accepted_emitted=accepted_emitted,
                rejected=rejected, bonus=bonus, bonus_emitted=bonus_emitted, tail=tail,
                discarded_after_eos=discarded_after_eos,
                timing_policy='host_eos_check_per_full_token_or_verified_burst')


def compare_eos_outputs(baseline, result, eos_token_ids=None):
    """Compare token IDs through the first EOS, not text prefixes or equal length."""
    eos = set(eos_token_ids if eos_token_ids is not None else
              baseline.get('eos_token_ids', []) + result.get('eos_token_ids', []))
    left = _through_eos(baseline['tokens'], eos)
    right = _through_eos(result['tokens'], eos)
    common = 0
    for a, b in zip(left, right):
        if a != b:
            break
        common += 1
    return dict(equal=left == right, common_prefix_tokens=common,
                baseline_tokens=len(left), spec_tokens=len(right),
                baseline_stop_reason=baseline.get('stop_reason'),
                spec_stop_reason=result.get('stop_reason'))


def paired_eos_summary(rows):
    """Aggregate paired records with separate actual token denominators.

    Rows are ``{'baseline': generate_eos(...), 'result': generate_eos(...)}``.
    For repeated trials, pass the desired trial or per-prompt medians explicitly;
    this helper does not silently treat trial repeats as independent prompts.
    Per-token ratios with different trajectories are descriptive, not proof of
    equal-quality speedup; raw D and request latency ratios are also reported.
    """
    rows = list(rows)
    if not rows:
        return dict(pairs=0)
    out = dict(pairs=len(rows))
    for label, key in [('baseline', 'baseline'), ('spec', 'result')]:
        results = [row[key] for row in rows]
        d_ms = sum(r['decode_ms'] for r in results)
        d_tokens = sum(r['d_tokens'] for r in results)
        out.update({f'{label}_decode_ms': d_ms, f'{label}_d_tokens': d_tokens,
                    f'{label}_ms_per_token': d_ms / d_tokens if d_tokens else None,
                    f'{label}_request_ms': sum(r['prefill_ms'] + r['decode_ms'] for r in results),
                    f'{label}_actual_tokens': sum(r['actual_tokens'] for r in results),
                    f'{label}_eos_completed': sum(r['stop_reason'] == 'eos' for r in results),
                    f'{label}_length_capped': sum(r['stop_reason'] == 'max_tokens' for r in results)})
    base, spec = out['baseline_ms_per_token'], out['spec_ms_per_token']
    out['speedup'] = base / spec if base is not None and spec else None
    out['total_decode_time_ratio'] = out['baseline_decode_ms'] / out['spec_decode_ms'] if out['spec_decode_ms'] else None
    out['request_latency_ratio'] = out['baseline_request_ms'] / out['spec_request_ms'] if out['spec_request_ms'] else None
    out['equal'] = sum(compare_eos_outputs(r['baseline'], r['result'])['equal'] for r in rows)
    out['equal_lengths'] = sum(r['baseline']['actual_tokens'] == r['result']['actual_tokens'] for r in rows)
    return out


def eos_prompt_summary(records):
    """Median paired repeats, then bootstrap prompts within each dataset.

    Refuse to combine different repeated outputs into a single token denominator.
    The interval resamples paired prompts, preserving domain composition, and
    separately recomputes each method's total time / total actual D tokens.
    """
    records = list(records)
    grouped = defaultdict(list)
    for record in records:
        grouped[record['id']].append(record)
    collapsed = []
    for prompt_id, repeats in grouped.items():
        assert len({r['repeat'] for r in repeats}) == len(repeats), f'duplicate repeat: {prompt_id}'
        assert len({r['dataset'] for r in repeats}) == 1, f'inconsistent dataset: {prompt_id}'
        row = dict(id=prompt_id, dataset=repeats[0]['dataset'], repeats=len(repeats))
        for label in ('baseline', 'result'):
            first = repeats[0][label]
            stable = all(r[label]['tokens'] == first['tokens'] and
                         r[label]['stop_reason'] == first['stop_reason'] for r in repeats)
            assert stable, f'non-deterministic {label} output for {prompt_id}; cannot use one token denominator'
            for record in repeats:
                result = record[label]
                assert result['actual_tokens'] == len(result['tokens'])
                assert result['d_tokens'] == result['actual_tokens'] - 1
            row[label] = dict(first, **{key: float(np.median([r[label][key] for r in repeats]))
                                      for key in ('prefill_ms', 'decode_ms')})
        collapsed.append(row)

    def summarize(rows):
        out = paired_eos_summary(rows)
        out.update(prompts=len(rows), raw_pairs=sum(r['repeats'] for r in rows),
                   baseline_repeat_stable=len(rows), spec_repeat_stable=len(rows),
                   speedup_ci95=None, bootstrap_replicates=10000, bootstrap_valid_replicates=0)
        if not rows:
            return out
        strata = defaultdict(list)
        for i, row in enumerate(rows):
            strata[row['dataset']].append(i)
        rng = np.random.default_rng(765431)
        indices = np.concatenate([rng.choice(strata[d], size=(10000, len(strata[d])), replace=True)
                                  for d in sorted(strata)], axis=1)
        base_ms, spec_ms, base_tokens, spec_tokens = [
            np.asarray([r[label][key] for r in rows], dtype=float)[indices].sum(axis=1)
            for label, key in [('baseline', 'decode_ms'), ('result', 'decode_ms'),
                               ('baseline', 'd_tokens'), ('result', 'd_tokens')]]
        valid = (base_tokens > 0) & (spec_tokens > 0) & (spec_ms > 0)
        ratios = (base_ms[valid] / base_tokens[valid]) / (spec_ms[valid] / spec_tokens[valid])
        ratios = ratios[np.isfinite(ratios)]
        out['bootstrap_valid_replicates'] = len(ratios)
        if len(ratios):
            out['speedup_ci95'] = np.percentile(ratios, [2.5, 97.5]).tolist()
        return out

    return dict(raw_pairs=len(records), prompts=len(collapsed), overall=summarize(collapsed),
                by_dataset={d: summarize([r for r in collapsed if r['dataset'] == d])
                            for d in sorted({r['dataset'] for r in collapsed})},
                per_prompt=collapsed,
                aggregation='per-prompt timing medians; 10000 paired prompt bootstrap replicates stratified by dataset; separate actual D-token denominators')


_NUMBER = r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'


def _final_number(text):
    """Conservative explicit-final-answer extraction, never arbitrary last math."""
    candidates = re.findall(r'####\s*(' + _NUMBER + r')', text)
    if not candidates:
        candidates = re.findall(r'\\boxed\{\s*(' + _NUMBER + r')\s*\}', text)
    if not candidates:
        candidates = re.findall(r'(?:final\s+answer|(?:the\s+)?answer\s+is)\s*[:=]?\s*\$?(' + _NUMBER + r')', text, re.I)
    if not candidates:
        last_line = text.strip().splitlines()[-1] if text.strip() else ''
        match = re.fullmatch(r'\s*\$?(' + _NUMBER + r')[.!]?\s*', last_line)
        candidates = [match.group(1)] if match else []
    if not candidates:
        return None
    try:
        return Decimal(candidates[-1].replace(',', ''))
    except InvalidOperation:
        return None


def score_gsm8k(row, decoded_output, eos_completed):
    """Optional narrow metric; no answer in existing manifests means no score.

    Decode the entire EOS-stopped output before calling. A length-capped response
    is recorded but not counted as a completed-answer accuracy observation.
    Generated code is never executed.
    """
    if row.get('dataset') != 'gsm8k':
        return dict(evaluable=False, reason='not_gsm8k')
    reference = row.get('answer', row.get('reference_answer'))
    if reference is None:
        return dict(evaluable=False, reason='missing_reference_answer')
    truth = _final_number(str(reference))
    if truth is None:
        return dict(evaluable=False, reason='unparsed_reference_answer')
    predicted = _final_number(decoded_output)
    return dict(evaluable=bool(eos_completed), reason='completed' if eos_completed else 'length_capped',
                reference=str(truth), predicted=str(predicted) if predicted is not None else None,
                extracted=predicted is not None,
                correct=predicted == truth if eos_completed else None)
