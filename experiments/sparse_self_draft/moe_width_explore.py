"""Bounded validation-only MoE width screen; full target stays BF16/top-8.

The static channel score is a WEIGHT-ONLY heuristic, not measured neuron
importance. No training or test examples are used to choose the channel masks.
"""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import time
import types

import numpy as np
import torch
from safetensors import safe_open

from expert_kernels import execute_experts, register
from probe import Probe, dump
from quant_draft import pack, install_draft_quant
from runtime_followup import GraphRunner, timer


MODEL = Path('/data1/hf_models/Qwen3-30B-A3B-Instruct-2507')
CONFIGS = {
    'baseline': dict(topk=4, width=768, quant_layers=32),
    'top8_half': dict(topk=8, width=384, quant_layers=48),
    'top4_twothirds': dict(topk=4, width=512, quant_layers=48),
}


@torch.inference_mode()
def narrow_weights(gate_up, down, width):
    """Expert-specific static channels ranked by product of three weight norms.

    Selected channels are sorted for stable packing. Width is aligned to the
    existing group-128 quantizer; selected original channels need not be blocks.
    Conversion is expert-chunked to bound temporary memory.
    """
    experts, two_i, hidden = gate_up.shape
    original_i = two_i // 2
    assert two_i % 2 == 0 and down.shape == (experts, hidden, original_i)
    assert 0 < width <= original_i and width % 128 == 0
    if width == original_i:
        return gate_up, down, torch.arange(width, device=gate_up.device).expand(experts, -1)
    new_gu = torch.empty((experts, 2 * width, hidden), dtype=gate_up.dtype, device=gate_up.device)
    new_down = torch.empty((experts, hidden, width), dtype=down.dtype, device=down.device)
    kept = torch.empty((experts, width), dtype=torch.long, device=gate_up.device)
    for lo in range(0, experts, 8):
        hi = min(lo + 8, experts)
        gate = gate_up[lo:hi, :original_i]
        up = gate_up[lo:hi, original_i:]
        wd = down[lo:hi]
        score = gate.float().square().mean(-1) * up.float().square().mean(-1) * wd.float().square().mean(-2)
        ids = score.topk(width, -1).indices.sort(-1).values
        new_gu[lo:hi, :width] = gate.gather(1, ids[:, :, None].expand(-1, -1, hidden))
        new_gu[lo:hi, width:] = up.gather(1, ids[:, :, None].expand(-1, -1, hidden))
        new_down[lo:hi] = wd.gather(2, ids[:, None, :].expand(-1, hidden, -1))
        kept[lo:hi] = ids
    return new_gu, new_down, kept


def _draft_or_full(h, module, x, layer, original, packed, topk):
    if h.action == 'full' or h.action == layer // (h.n // 6):
        return original(x)
    assert x.numel() == x.shape[-1], 'only q1 draft may read packed narrow weights'
    flat = x.reshape(-1, x.shape[-1])
    _, weights, ids = module.gate(flat)
    return execute_experts(flat, ids[:, :topk], weights[:, :topk], **packed).reshape_as(x)


@torch.inference_mode()
def install_width(h, name, rescue=4):
    config = CONFIGS[name]
    if name == 'baseline':
        size = install_draft_quant(h, .5, 8, layers=32)
        return dict(packed_bytes=size, selected_channels={}, quantized_layers=list(range(32)))
    selected, size, layers = {}, 0, []
    for li, layer in enumerate(h.body.layers):
        if li // (h.n // 6) == rescue:
            # Draft rescue is always full-width original BF16, so avoid an
            # unused packed copy. GraphRunner captures unused base action too.
            continue
        m = layer.mlp
        experts = m.experts
        gu, down, ids = narrow_weights(experts.gate_up_proj, experts.down_proj, config['width'])
        packed = pack(gu, down, 8)
        selected[str(li)] = ids.cpu().tolist()
        del gu, down, ids
        original = m.forward
        def forward(module, x, _li=li, _original=original, _packed=packed, _topk=config['topk']):
            return _draft_or_full(h, module, x, _li, _original, _packed, _topk)
        m.forward = types.MethodType(forward, m)
        size += sum(v.numel() * v.element_size() for v in packed.values() if isinstance(v, torch.Tensor))
        layers.append(li)
        if (li + 1) % 8 == 0:
            print(f'packed {name}: layer {li + 1}/{h.n}, bytes={size}', flush=True)
    return dict(packed_bytes=size, selected_channels=selected, quantized_layers=layers)


def graph_timer(fn, rounds=40):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    latency = timer(graph.replay, rounds)
    result = output.clone()
    del graph, output
    return latency, result


@torch.inference_mode()
def micro(args):
    index = json.loads((args.model / 'model.safetensors.index.json').read_text())['weight_map']
    def weight(key):
        with safe_open(args.model / index[key], framework='pt', device='cuda') as reader:
            return reader.get_tensor(key)
    gu, downs = [], []
    for e in range(128):
        prefix = f'model.layers.24.mlp.experts.{e}'
        gu.append(torch.cat([weight(prefix + '.gate_proj.weight'), weight(prefix + '.up_proj.weight')]))
        downs.append(weight(prefix + '.down_proj.weight'))
    gate_up, down = torch.stack(gu), torch.stack(downs)
    del gu, downs
    x = torch.randn((1, 2048), device='cuda', dtype=torch.bfloat16)
    router = weight('model.layers.24.mlp.gate.weight')
    scores = torch.nn.functional.linear(x, router).float().softmax(-1)
    weights, ids = scores.topk(8, -1)
    weights = (weights / weights.sum(-1, keepdim=True)).bfloat16()
    full_ms, ref = graph_timer(lambda: execute_experts(x, ids, weights, gate_up, down))
    rows = [dict(name='full_bf16_top8', graph_ms=full_ms, relative_to_full=0.)]
    for name, cfg in CONFIGS.items():
        ng, nd, kept = narrow_weights(gate_up, down, cfg['width'])
        packed = pack(ng, nd, 8)
        nids, nw = ids[:, :cfg['topk']], weights[:, :cfg['topk']]
        native = torch.zeros_like(x)
        for slot in range(cfg['topk']):
            e = int(nids[0, slot])
            g, u = ng[e].chunk(2, 0)
            z = torch.nn.functional.silu(torch.nn.functional.linear(x, g)) * torch.nn.functional.linear(x, u)
            native += torch.nn.functional.linear(z, nd[e]) * nw[:, slot:slot+1]
        ms, value = graph_timer(lambda: execute_experts(x, nids, nw, **packed))
        error = float((value.float() - native.float()).norm() / native.float().norm().clamp_min(1e-9))
        assert torch.isfinite(value).all() and error < .05, (name, error)
        row = dict(name=name, **cfg, graph_ms=ms, relative_to_full=float((value.float()-ref.float()).norm()/ref.float().norm()),
                   implementation_error_vs_same_pruned_bf16=error,
                   packed_bytes=sum(v.numel()*v.element_size() for v in packed.values() if isinstance(v, torch.Tensor)))
        rows.append(row)
        print(json.dumps(row), flush=True)
        del packed, ng, nd, kept, value, native
        gc.collect()
    dump(args.out / 'micro.json', dict(rows=rows, note='One actual layer, random hidden vector routed by its actual gate; not generation accuracy or full-model speedup.'))


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault(row['id'], []).append(row)
    baseline_ms, draft_ms, matches, accepted, rounds = [], [], 0, 0, 0
    for rows in groups.values():
        baseline_ms.append(float(np.median([r['baseline']['decode_ms'] / 63 for r in rows])))
        draft_ms.append(float(np.median([r['spec']['decode_ms'] / 63 for r in rows])))
        matches += int(rows[0]['equal'])
        accepted += rows[0]['spec']['accepted']
        rounds += rows[0]['spec']['rounds']
    return dict(prompts=len(groups), baseline_ms_per_token=float(np.mean(baseline_ms)),
                spec_ms_per_token=float(np.mean(draft_ms)), speedup=float(np.sum(baseline_ms)/np.sum(draft_ms)),
                accepted_per_round=accepted/rounds, committed_per_round=1+accepted/rounds,
                complete_output_equal=matches,
                repeat_stable=all(all(r['spec']['tokens']==rows[0]['spec']['tokens'] and r['baseline']['tokens']==rows[0]['baseline']['tokens'] for r in rows) for rows in groups.values()))


@torch.inference_mode()
def validation(args):
    started = time.monotonic()
    print(f'loading model for {args.config}', flush=True)
    h = Probe(str(args.model))
    print(f'model loaded in {time.monotonic()-started:.1f}s', flush=True)
    assert h.moe
    for hook in h.handles:
        hook.remove()
    h.handles = []
    register()
    h.config._experts_implementation = 'local_fused'
    from runtime_kernels import install_norms
    from decode_attention import install_attention
    install_norms(h)
    install_attention(h)
    m = h.body.layers[24].mlp
    x = torch.randn(1, 3, h.config.hidden_size, device='cuda', dtype=torch.bfloat16)
    h.action = 'full'
    before = {q: m(x[:, :q]).clone() for q in (1, 3)}
    print('full-layer reference checks prepared', flush=True)
    # Loading inside inference_mode creates tensors without version counters.
    # Check storage identity and representative original-layer outputs instead.
    references = [(p, p.data_ptr(), p.shape, p.dtype) for p in h.model.parameters()]
    packed = install_width(h, args.config)
    h.action = 'full'
    target_checks = {f'layer24_q{q}_exact': torch.equal(before[q], m(x[:, :q])) for q in (1, 3)}
    target_checks['original_parameter_storage_unchanged'] = all(p.data_ptr()==ptr and p.shape==shape and p.dtype==dtype for p, ptr, shape, dtype in references)
    assert all(target_checks.values()), target_checks
    dump(args.out / 'packing.json', packed)
    dump(args.out / 'target_checks.json', target_checks)
    del references, before, x
    runner = GraphRunner(h, .5, 4, [2])
    data = json.loads(args.dataset.read_text())
    rows = data['validation']
    assert len(rows) == 8
    dump(args.out / 'dataset.json', dict(validation=rows))
    dump(args.out / 'metadata.json', dict(config=args.config, **CONFIGS[args.config], rescue=4, k=2,
        target='Original BF16/top8 parameters; common local_fused/RMSNorm/fast_attention/static KV/CUDA graphs',
        score='Product of gate/up row mean square and down column mean square; static weight-only proxy, not calibrated importance',
        selection_split='validation only', output_tokens=64, ignore_eos=True, timed_tokens=63,
        repeats=args.repeats, code_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        gpu=torch.cuda.get_device_name(), packed_bytes=packed['packed_bytes']))
    ids = h.ids(rows[0]['prompt'])
    eager = runner.generate(ids, 64, eager=True)
    graph = runner.generate(ids, 64)
    repeated = runner.generate(ids, 64)
    assert eager['tokens'] == graph['tokens'] == repeated['tokens'], 'full-target eager/graph/reset mismatch'
    runner.graphs['full_draft',1] = runner.graphs['full',1]
    runner.outputs['full_draft',1] = runner.outputs['full',1]
    forced = runner.generate(ids,64,action='full_draft',k=2,force_reject=True)
    assert forced['forced'] > 0 and forced['rejected']==forced['rounds']
    dump(args.out/'checks.json',dict(graph_eager_equal=True,reset_equal=True,
         forced_rejection_equal=forced['tokens']==graph['tokens'],forced_rejection=forced))
    records = []
    with (args.out / 'validation.jsonl').open('w') as stream:
        for i, row in enumerate(rows):
            ids = h.ids(row['prompt'])
            runner.generate(ids, 64)
            runner.generate(ids, 64, action=4, k=2)
            for repeat in range(args.repeats):
                result = {}
                for label in (('baseline','spec') if (i+repeat)%2==0 else ('spec','baseline')):
                    result[label] = runner.generate(ids,64,**({} if label=='baseline' else dict(action=4,k=2)))
                record = dict(id=row['id'],dataset=row['dataset'],repeat=repeat,**result,
                              equal=result['baseline']['tokens']==result['spec']['tokens'])
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                records.append(record)
            print(f'{args.config}: validation {i+1}/{len(rows)}',flush=True)
    profile = runner.generate(h.ids(rows[0]['prompt']),64,action=4,k=2,profile=True)
    dump(args.out/'stage_profile.json',profile)
    summary = summarize(records)
    summary.update(status='validation_complete',elapsed_seconds=time.monotonic()-started,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    dump(args.out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('micro','validation'),required=True)
    parser.add_argument('--model',type=Path,default=MODEL)
    parser.add_argument('--dataset',type=Path,default=Path('results/engineering_holdout/dataset.json'))
    parser.add_argument('--config',choices=tuple(CONFIGS),default='baseline')
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20260929)
    (micro if args.mode=='micro' else validation)(args)


if __name__=='__main__':
    main()
