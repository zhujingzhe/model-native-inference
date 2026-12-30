"""Untimed, identical-prefix numerical/state audit for the roadmap R00 gate."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch

from decode_attention import install_attention
from draft_head_probe import install_draft_head
from exploration_eval import generate_eos
from neuron_mask_explore import install_channels, rank_channels
from probe import Probe, dump, prefix_agreement
from runtime_diagnose import TracedRunner
from runtime_followup import accept_with_bonus
from runtime_kernels import install_norms


class AuditRunner(TracedRunner):
    def forward(self, action, q):
        # The base/rescue graphs deliberately use uncompressed BF16 drafting.
        return super().forward('full' if action in ('base', 5) else action, q)

    def capture(self, action, q):
        layers = []
        handles = [layer.register_forward_hook(
            lambda m, a, y: layers.append((y[0] if isinstance(y, tuple) else y).clone()))
            for layer in self.h.body.layers]
        try:
            super().capture(action, q)
        finally:
            for handle in handles:
                handle.remove()
        if not hasattr(self, 'hidden'):
            self.hidden = {}
        self.hidden[action, q] = layers[-self.h.n:]


def snapshot(runner, length):
    return [(l.keys[:, :, :length].clone(), l.values[:, :, :length].clone())
            for l in runner.cache.layers]


def restore(runner, kv, length):
    for layer, (keys, values) in zip(runner.cache.layers, kv):
        layer.keys[:, :, :length].copy_(keys[:, :, :length])
        layer.values[:, :, :length].copy_(values[:, :, :length])


def clear_future(runner, length):
    for layer in runner.cache.layers:
        layer.keys[:, :, length:].zero_()
        layer.values[:, :, length:].zero_()


def same_prefix(runner, kv, length):
    return all(torch.equal(l.keys[:, :, :length], k) and
               torch.equal(l.values[:, :, :length], v)
               for l, (k, v) in zip(runner.cache.layers, kv))


def errors(left, right):
    a, b = left.float(), right.float()
    return dict(max_abs=float((a-b).abs().max()), mean_abs=float((a-b).abs().mean()),
                relative_l2=float((a-b).norm()/a.norm().clamp_min(1e-12)))


@torch.inference_mode()
def trajectory(runner, ids, n=64, action='base'):
    runner.prefill(ids)
    generated = runner.token[0].tolist()
    rows, first = [], None
    while len(generated) < n:
        prefix = ids.shape[1] + len(generated)-1
        runner.start.fill_(prefix)
        if n-len(generated) < 3:
            runner.replay('full', 1)
            generated.append(int(runner.token.item()))
            continue
        original = snapshot(runner, prefix)
        inp = runner.token.clone()
        proposals = []
        for _ in range(2):
            proposals.append(runner.replay(action, 1).clone())
        block = torch.cat([inp, *proposals], 1)
        runner.inputs[3].copy_(block)
        runner.start.fill_(prefix)
        verified = runner.replay('full', 3).clone()
        batch_logits = runner.graph_logits['full', 3].clone()
        batch_hidden = [x.clone() for x in runner.hidden['full', 3]]
        batch_kv = snapshot(runner, prefix+3)
        immutable = same_prefix(runner, original, prefix)
        clear_future(runner, prefix)
        runner.start.fill_(prefix)
        runner.replay('full', 3)
        clean_equal = torch.equal(batch_logits, runner.graph_logits['full', 3])
        restore(runner, original, prefix)
        clear_future(runner, prefix)
        serial_logits, serial_hidden = [], [[] for _ in runner.h.body.layers]
        for j in range(3):
            runner.start.fill_(prefix+j)
            runner.token.copy_(block[:, j:j+1])
            runner.replay('full', 1)
            serial_logits.append(runner.graph_logits['full', 1].clone())
            for li, value in enumerate(runner.hidden['full', 1]):
                serial_hidden[li].append(value.clone())
        serial_logits = torch.cat(serial_logits, 1)
        disagree = (serial_logits.argmax(-1) != batch_logits.argmax(-1))[0].tolist()
        new, accepted = accept_with_bonus(block[0, 1:].tolist(), verified[0].tolist())
        row = dict(output_position=len(generated), accepted=accepted,
                   prefix_unchanged=immutable, cleared_future_logits_exact=clean_equal,
                   same_input_argmax_differences=disagree,
                   logits=errors(serial_logits, batch_logits))
        if first is None and any(disagree):
            j = disagree.index(True)
            a, b = serial_logits[0, j].float(), batch_logits[0, j].float()
            top_a, top_b = a.topk(2), b.topk(2)
            first = dict(output_position=len(generated)+j, block_offset=j,
                         committed_prefix=prefix, input_tokens=block[0].tolist(),
                         serial_top2=top_a.indices.tolist(), serial_values=top_a.values.tolist(),
                         batch_top2=top_b.indices.tolist(), batch_values=top_b.values.tolist(),
                         serial_margin=float(top_a.values[0]-top_a.values[1]),
                         batch_margin=float(top_b.values[0]-top_b.values[1]),
                         logits=errors(a, b), layers=[])
            for li, (s, bh, layer, (bk, bv)) in enumerate(zip(
                    serial_hidden, batch_hidden, runner.cache.layers, batch_kv)):
                first['layers'].append(dict(layer=li,
                    hidden=errors(torch.cat(s, 1)[:, j], bh[:, j]),
                    key=errors(layer.keys[:, :, prefix:prefix+3], bk[:, :, prefix:prefix+3]),
                    value=errors(layer.values[:, :, prefix:prefix+3], bv[:, :, prefix:prefix+3])))
        assert immutable and clean_equal, row
        rows.append(row)
        restore(runner, batch_kv, prefix+3)
        generated.extend(new)
        runner.token.fill_(new[-1])
    return dict(tokens=generated, rounds=rows, first_same_input_argmax_difference=first)


@torch.inference_mode()
def branches(runner, ids):
    runner.prefill(ids)
    prefix, current = ids.shape[1], runner.token.clone()
    results = []
    for wanted in [0, 2, 1, 2, 0, 1]:
        old = snapshot(runner, prefix)
        block = torch.cat([current, current, current], 1)
        # Solve the causal three-position target chain in the q3 math path.
        for _ in range(3):
            runner.inputs[3].copy_(block); runner.start.fill_(prefix)
            target = runner.replay('full', 3).clone()
            block[:, 1:].copy_(target[:, :2])
        if wanted < 2:
            block[:, wanted+1].add_(1).remainder_(runner.h.config.vocab_size)
        runner.inputs[3].copy_(block); runner.start.fill_(prefix)
        target = runner.replay('full', 3).clone()
        new, accepted = accept_with_bonus(block[0, 1:].tolist(), target[0].tolist())
        assert accepted == wanted and same_prefix(runner, old, prefix)
        prefix += len(new); current.fill_(new[-1])
        committed = snapshot(runner, prefix)
        runner.start.fill_(prefix); runner.token.copy_(current)
        runner.replay('full', 1)
        dirty = runner.graph_logits['full', 1].clone()
        restore(runner, committed, prefix); clear_future(runner, prefix)
        runner.start.fill_(prefix); runner.token.copy_(current)
        runner.replay('full', 1)
        equal = torch.equal(dirty, runner.graph_logits['full', 1])
        assert equal
        restore(runner, committed, prefix)
        results.append(dict(wanted=wanted, accepted=accepted, next_q1_clean_exact=equal))
    # Last legal q3 write, positions 509, 510, 511; constructed repeated-token input.
    long_ids = ids.repeat(1, (509+ids.shape[1]-1)//ids.shape[1])[:, :509]
    runner.prefill(long_ids)
    boundary = trajectory(runner, long_ids, n=4)
    saved = runner.h.model.generation_config.eos_token_id
    runner.prefill(ids)
    runner.h.model.generation_config.eos_token_id = int(runner.token.item())
    try:
        eos = [generate_eos(runner, ids, 8, **kw) for kw in ({}, dict(action='base', k=2))]
        assert all(x['actual_tokens']==1 and x['stop_reason']=='eos' for x in eos)
    finally:
        runner.h.model.generation_config.eos_token_id = saved
    return dict(alternating=results, boundary=boundary, first_token_eos=eos)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out/'roadmap_r00.py')
    shutil.copy2('ROADMAP_EXPERIMENT_PROTOCOL.md', args.out/'PROTOCOL.md')
    torch.set_num_threads(4); torch.manual_seed(930)
    started = time.monotonic()
    old_root = Path('results/neuron_mask_fresh')
    raw = [json.loads(s) for s in (old_root/'test.jsonl').read_text().splitlines()]
    old = {r['id']:r for r in raw if r['repeat']==0 and r['baseline']['tokens']!=r['result']['tokens']}
    data = json.loads((old_root/'dataset.json').read_text())
    rows = [r for r in data['test'] if r['id'] in old]
    dump(args.out/'dataset.json', dict(diagnostic=rows))
    dump(args.out/'metadata.json', dict(code_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        torch=torch.__version__, gpu=subprocess.check_output(['nvidia-smi'],text=True),
        model='/data1/hf_models/Qwen3-8B', timing='untimed diagnostic, graph hooks add overhead',
        source='old observed tests; not a new holdout'))
    h = Probe('/data1/hf_models/Qwen3-8B')
    result = []
    for backend in ('native', 'optimized'):
        if backend == 'optimized':
            install_norms(h); install_attention(h)
        runner = AuditRunner(h, .75, 5, [2])
        subset = rows if backend=='optimized' else [next(r for r in rows if r['dataset']==d)
                                                    for d in ('gsm8k','mbpp','dolly','alpaca_zh')]
        for row in subset:
            ids = h.ids(row['prompt'])
            ar = runner.generate(ids, 64)
            full_spec = runner.generate(ids, 64, action='base', k=2)
            traced = trajectory(runner, ids)
            assert traced['tokens'] == full_spec['tokens']
            record = dict(id=row['id'], dataset=row['dataset'], backend=backend,
                ar_tokens=ar['tokens'], full_spec_tokens=full_spec['tokens'],
                common_prefix=prefix_agreement(ar['tokens'], full_spec['tokens']), trace=traced,
                old_ar_reproduced=ar['tokens']==old[row['id']]['baseline']['tokens'])
            result.append(record)
            dump(args.out/'diagnostics.json', result)
            print('AUDIT', backend, row['id'], 'common_prefix', record['common_prefix'],
                  'same_input_flip', traced['first_same_input_argmax_difference'] is not None, flush=True)
        dump(args.out/f'{backend}_branches.json', branches(runner, h.ids(subset[0]['prompt'])))
        if backend == 'optimized':
            install_draft_head(h)
            scores = torch.load('results/neuron_calibration/scores.pt',map_location='cpu',weights_only=True)['global_scores']['activation']
            counts = [9216]*30+[12288]*6
            install_channels(h, dict(name='activation75', counts=counts, channels=rank_channels(scores, counts)))
            runner.capture('activation75', 1)
            sparse = []
            for row in rows:
                actual = runner.generate(h.ids(row['prompt']), 64, action='activation75', k=2)
                sparse.append(dict(id=row['id'], tokens=actual['tokens'],
                    reproduced=actual['tokens']==old[row['id']]['control_activation']['tokens']))
            dump(args.out/'sparse_reproduction.json', sparse)
        del runner
        gc.collect(); torch.cuda.empty_cache()
    dump(args.out/'completion.json', dict(status='complete', seconds=time.monotonic()-started,
        state_checks_passed=True, strict_greedy_equivalence=False,
        finite_scope='native four / optimized thirteen previously divergent prompts'))


if __name__ == '__main__':
    main()
