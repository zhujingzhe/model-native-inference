"""Training-only per-channel importance calibration on the native Dense target.

All model parameters are frozen. The decision score is a local Taylor proxy,
not a claim that deleting many channels has an additive causal effect.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from dense_width_explore import fresh_selection_data
from probe import DATASETS, Probe, branch_cache, dump


METRICS = ('activation', 'weighted', 'rms_contribution', 'decision_gradient')


def channel_observations(activation, gradient, column_norms):
    """Return additive sufficient statistics; RMS is finalized after averaging."""
    a, g, n = activation.float(), gradient.float(), column_norms.float()
    return torch.stack((a.abs(), a.abs()*n, (a*n).square(), (a*g).abs()))


def finalize_scores(sums, count):
    assert count > 0 and sums.shape[0] == len(METRICS)
    means = sums / count
    means[2] = means[2].sqrt()
    return {name: means[i] for i, name in enumerate(METRICS)}


def choose_channels(scores, counts):
    """Hardware-aligned packed widths, independent of original channel layout."""
    assert scores.ndim == 2 and len(counts) == scores.shape[0]
    assert all(0 < n <= scores.shape[1] and n % 128 == 0 for n in counts)
    return [row.argsort(stable=True)[-n:].sort().values.tolist()
            for row, n in zip(scores, counts)]


def detach_cache(cache):
    for layer in cache.layers:
        if layer.keys is not None:
            layer.keys = layer.keys.detach()
            layer.values = layer.values.detach()
    return cache


def objective(logits, top_ids=None):
    last = logits[0, -1].float()
    if top_ids is None:
        top_ids = last.topk(2).indices.detach()
    return last[top_ids[0]] - last[top_ids[1]], top_ids


def directional_check(h, prefix, input_ids, top_ids, layer_index, a, g):
    """Finite-difference local intervention along a Taylor-predicted direction."""
    selected = (a.float()*g.float()).abs().topk(32).indices
    direction = torch.zeros_like(a)
    direction[selected] = (a[selected].float()*g[selected].float()).sign().to(a.dtype)
    predicted = float((a.float()*g.float()*direction.float()).sum())
    prefix_length = prefix.get_seq_length()
    values = {}
    for epsilon in (-.5, -.25, 0., .25, .5):
        def intervene(module, args, _epsilon=epsilon):
            x = args[0]
            return (x*(1 + _epsilon*direction).to(x.dtype),)
        handle = h.body.layers[layer_index].mlp.down_proj.register_forward_pre_hook(intervene)
        with torch.no_grad():
            logits, _, _ = h.step(input_ids, branch_cache(prefix, prefix_length, h.config))
            margin, _ = objective(logits, top_ids)
            values[str(epsilon)] = float(margin)
        handle.remove()
    central = (values['0.25']-values['-0.25'])/.5
    wide_central = values['0.5']-values['-0.5']
    return dict(layer=layer_index, channels=selected.tolist(),
                intervention='activation *= 1 + epsilon * sign(activation * gradient), selected channels only',
                predicted_derivative=predicted, central_derivative=central,
                wide_central_derivative=wide_central, margins=values,
                direction_agrees=predicted > 0 and central > 0,
                note='BF16 finite differences are quantized and local; not a multi-channel deletion guarantee.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='/data1/hf_models/Qwen3-8B')
    parser.add_argument('--out', type=Path, default=Path('results/neuron_calibration'))
    parser.add_argument('--positions', type=int, default=8)
    args = parser.parse_args()
    assert 1 <= args.positions <= 8
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(9921)
    started = time.monotonic()
    h = Probe(args.model)
    assert not h.moe and h.n == 36
    for handle in h.handles:
        handle.remove()
    h.handles = []
    h.capture, h.action = False, 'full'
    data, excluded = fresh_selection_data(h)
    dump(args.out/'dataset.json', data)
    dump(args.out/'sampling.json', dict(excluded_manifests=excluded,
        note='Selection via dense_width_explore.fresh_selection_data; train only used for scores.'))
    print('DATASET_READY '+str(args.out/'dataset.json'), flush=True)
    metadata = dict(command=sys.argv, model=args.model, positions_per_prompt=args.positions,
        code_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        code_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
        native_attention='sdpa', dtype='bfloat16', target_weights_frozen=True,
        channel_shape=[h.n, h.config.intermediate_size], training_prompt_ids=[r['id'] for r in data['train']],
        note='No task labels; next-token top1-vs-top2 native BF16 logit margin. Frozen weights, current-token embedding gradients, detached prefix KV. Validation/test never used for scores.')
    dump(args.out/'metadata.json', metadata)
    column_norms = torch.stack([layer.mlp.down_proj.weight.float().norm(dim=0)
                               for layer in h.body.layers])
    sums = torch.zeros(len(DATASETS), len(METRICS), h.n, h.config.intermediate_size,
                       device='cuda', dtype=torch.float32)
    counts = {d: 0 for d in DATASETS}
    captures, enabled, handles = {}, [False], []
    for li, layer in enumerate(h.body.layers):
        def hook(module, inputs, _li=li):
            if enabled[0]:
                inputs[0].retain_grad()
                captures[_li] = inputs[0]
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook))
    eos = h.model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    positions, checks = [], []
    for ri, row in enumerate(data['train']):
        ids = h.ids(row['prompt'])
        with torch.no_grad():
            _, _, cache = h.step(ids[:, :-1], None)
        cache = detach_cache(cache)
        inp = ids[:, -1:]
        for pos in range(args.positions):
            length = cache.get_seq_length()
            prefix = branch_cache(cache, length, h.config)
            native_reference = None
            if pos == 0 and ri == 0:
                with torch.no_grad():
                    native_reference, _, _ = h.step(inp, branch_cache(prefix, length, h.config))
            captures.clear()
            enabled[0] = True
            embeds = h.body.embed_tokens(inp).detach().requires_grad_(True)
            out = h.body(inputs_embeds=embeds,
                         past_key_values=branch_cache(prefix, length, h.config), use_cache=True)
            logits = h.model.lm_head(out.last_hidden_state)
            margin, top_ids = objective(logits)
            margin.backward()
            enabled[0] = False
            assert len(captures) == h.n
            a = torch.stack([captures[li][0, -1].detach() for li in range(h.n)])
            g = torch.stack([captures[li].grad[0, -1].detach() for li in range(h.n)])
            assert torch.isfinite(a).all() and torch.isfinite(g).all()
            assert all(p.grad is None for p in h.model.parameters())
            observations = channel_observations(a, g, column_norms)
            sums[DATASETS.index(row['dataset'])].add_(observations)
            counts[row['dataset']] += 1
            token = int(top_ids[0])
            positions.append(dict(id=row['id'], dataset=row['dataset'], position=pos,
                prefix_length=length, input_token=int(inp[0, 0]), target_token=token,
                runner_up_token=int(top_ids[1]), margin=float(margin.detach()),
                gradient_l2=float(g.float().norm()), nonzero_gradient_channels=int(g.count_nonzero())))
            if native_reference is not None:
                checks.append(dict(kind='native_input_ids_vs_gradient_inputs_embeds',
                    max_logit_abs_difference=float((native_reference.float()-logits.detach().float()).abs().max()),
                    all_logits_equal=bool(torch.equal(native_reference, logits.detach())),
                    top1_equal=bool(native_reference[0, -1].argmax() == top_ids[0])))
            if pos == 0 and ri < 2:
                for li in (17, 35):
                    checks.append(dict(kind='directional_finite_difference', prompt_id=row['id'],
                        **directional_check(h, prefix, inp, top_ids, li, a[li], g[li])))
            cache = detach_cache(out.past_key_values)
            inp = torch.tensor([[token]], device='cuda', dtype=torch.long)
            captures.clear()
            del logits, out, margin, embeds, a, g, observations
            if token in eos:
                break
        torch.cuda.synchronize()
        print(f'CALIBRATION {ri+1}/{len(data["train"])} positions={len(positions)} elapsed={time.monotonic()-started:.1f}s', flush=True)
        dump(args.out/'positions.json', positions)
        dump(args.out/'sanity.json', checks)
    for handle in handles:
        handle.remove()
    cpu_sums = sums.cpu()
    result = dict(metric_names=METRICS, counts=counts, total_positions=sum(counts.values()),
        global_scores=finalize_scores(cpu_sums.sum(0), sum(counts.values())),
        by_dataset={d:finalize_scores(cpu_sums[i], counts[d]) for i,d in enumerate(DATASETS)},
        raw_sums={d:cpu_sums[i] for i,d in enumerate(DATASETS)},
        column_norms=column_norms.cpu(), dataset_manifest=str(args.out/'dataset.json'),
        note='rms_contribution raw sum is (activation * down-column L2)^2; other raw sums match metric names. Local gradient is only a first-order score.')
    torch.save(result, args.out/'scores.pt')
    metadata.update(elapsed_seconds=time.monotonic()-started, total_positions=len(positions),
                    counts=counts, peak_allocated_bytes=torch.cuda.max_memory_allocated(), status='complete')
    dump(args.out/'metadata.json', metadata)
    print('COMPLETE '+json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
