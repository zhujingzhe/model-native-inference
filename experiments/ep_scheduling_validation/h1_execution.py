"""Actual EP2 Qwen3 block execution for the H1 scheduling experiment.

This is a controlled block experiment, not a serving benchmark. Native routing
is the default. Inputs and past KV are synthetic; all learned weights are real.
The executable does no CUDA work until ``main`` launches its two workers.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
MODEL = Path('/data1/hf_models/Qwen3-30B-A3B-Instruct-2507')
FEATURES = ROOT.parent / 'moe_neuron_modules/results/pilot_v1/features.npz'
METHODS = ('maxutil', 'defer2', 'defer4', 'round_robin', 'progress')


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def block_cases(query_lengths=(16, 64), num_layers=6):
    """Each chunk executes a suffix of the same real layer interval."""
    if num_layers < 1:
        raise ValueError('num_layers must be positive')
    cases = []
    for query in query_lengths:
        if query < 1:
            raise ValueError('query lengths must be positive')
        for kv_name, lengths in [('uniform', [512] * 4), ('mixed', [64, 512, 4096, 16384])]:
            for depth_name, depths in [('uniform', [num_layers] * 4),
                                       ('mixed', [min(2, num_layers), min(4, num_layers), num_layers, num_layers])]:
                cases.append(dict(name=f'q{query}_kv_{kv_name}_depth_{depth_name}',
                                  query_length=query, kv_lengths=lengths,
                                  depths=depths, starting_layers=[num_layers-d for d in depths]))
    return cases


def choose_simple(method, ready, min_run, cursor, num_chunks):
    """Two explicitly new controls; these do not inspect future routing."""
    if method not in ('round_robin', 'progress'):
        raise ValueError(method)
    if len(ready) <= min_run:
        selected = list(range(len(ready)))
    elif method == 'round_robin':
        selected = sorted(range(len(ready)), key=lambda i: (ready[i]['id']-cursor) % num_chunks)[:min_run]
    else:
        selected = sorted(range(len(ready)),
                          key=lambda i: (ready[i]['remaining_layers'], -ready[i]['defer_age'], ready[i]['id']))[:min_run]
    if selected:
        cursor = (ready[selected[-1]]['id'] + 1) % num_chunks
    return selected, cursor


def check_schedule_choice(ready_ids, selected_ids, min_run):
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise ValueError('schedule must select a nonempty set of unique chunks')
    if not set(selected_ids) <= set(ready_ids):
        raise ValueError('replay tried to select a chunk that is not ready')
    if len(selected_ids) < min(min_run, len(ready_ids)):
        raise ValueError('schedule violated the minimum run-set size')


def causal_mask(torch, query, past, device):
    # SDPA's ordinary upper-left is_causal mask is wrong when past > 0.
    q = torch.arange(query, device=device)[:, None] + past
    k = torch.arange(past + query, device=device)[None, :]
    return (k <= q)[None, None]


class FixedPastKV:
    """One layer's fixed past and writable current chunk; no repeated growth."""
    def __init__(self, keys, values, past):
        self.keys, self.values, self.past = keys, values, past

    def update(self, key_states, value_states, layer_idx, **kwargs):
        if key_states.shape[-2] != self.keys.shape[-2] - self.past:
            raise ValueError('current query length changed')
        self.keys[:, :, self.past:].copy_(key_states)
        self.values[:, :, self.past:].copy_(value_states)
        return self.keys, self.values


def load_banks(torch, rank, model_path, layer_indices, device):
    """Read only local routed experts; Attention/Norm/Router are replicated."""
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (
        Qwen3MoeAttention, Qwen3MoeRMSNorm, Qwen3MoeTopKRouter, Qwen3MoeRotaryEmbedding,
    )
    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    config._attn_implementation = 'sdpa'
    if (config.num_experts, config.num_experts_per_tok) != (128, 8):
        raise ValueError('this EP2 experiment requires the frozen 128-expert/top-8 model')
    index = json.loads((model_path / 'model.safetensors.index.json').read_text())['weight_map']
    banks = []
    # A small shard-handle cache avoids reopening a file for every tensor.
    handles = {}
    try:
        def tensor(key):
            shard = index[key]
            if shard not in handles:
                handles[shard] = safe_open(model_path / shard, framework='pt', device='cpu')
                handles[shard].__enter__()
            return handles[shard].get_tensor(key).to(device=device, dtype=torch.bfloat16)

        for physical_layer in layer_indices:
            prefix = f'model.layers.{physical_layer}.'
            with torch.device('meta'):
                attention = Qwen3MoeAttention(config, physical_layer)
                input_norm = Qwen3MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
                post_norm = Qwen3MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
                router = Qwen3MoeTopKRouter(config)
            attention.load_state_dict({k: tensor(prefix + 'self_attn.' + k)
                                       for k in attention.state_dict()}, assign=True)
            input_norm.load_state_dict({'weight': tensor(prefix + 'input_layernorm.weight')}, assign=True)
            post_norm.load_state_dict({'weight': tensor(prefix + 'post_attention_layernorm.weight')}, assign=True)
            router.load_state_dict({'weight': tensor(prefix + 'mlp.gate.weight')}, assign=True)
            w1 = torch.empty((64, 2*config.moe_intermediate_size, config.hidden_size),
                             dtype=torch.bfloat16, device=device)
            w2 = torch.empty((64, config.hidden_size, config.moe_intermediate_size),
                             dtype=torch.bfloat16, device=device)
            for local, expert in enumerate(range(rank*64, (rank+1)*64)):
                p = prefix + f'mlp.experts.{expert}.'
                w1[local, :config.moe_intermediate_size].copy_(tensor(p + 'gate_proj.weight'))
                w1[local, config.moe_intermediate_size:].copy_(tensor(p + 'up_proj.weight'))
                w2[local].copy_(tensor(p + 'down_proj.weight'))
            mapping = torch.full((128,), -1, device=device, dtype=torch.int32)
            mapping[rank*64:(rank+1)*64] = torch.arange(64, device=device, dtype=torch.int32)
            for module in (attention, input_norm, post_norm, router):
                module.eval().requires_grad_(False)
            banks.append(SimpleNamespace(layer=physical_layer, attention=attention,
                                         input_norm=input_norm, post_norm=post_norm, router=router,
                                         w1=w1, w2=w2, expert_map=mapping))
    finally:
        for handle in handles.values():
            handle.__exit__(None, None, None)
    rope = Qwen3MoeRotaryEmbedding(config).to(device)
    return config, banks, rope


def make_inputs(torch, config, case, draw, rank, device, banks, rope, routing):
    import numpy as np
    query = case['query_length']
    generator = torch.Generator(device=device).manual_seed(11717 + draw*1009 + rank)
    chunks = []
    history = np.load(FEATURES) if routing == 'historical' else None
    try:
        for chunk_id, (past, depth) in enumerate(zip(case['kv_lengths'], case['depths'])):
            initial = torch.randn((1, query, config.hidden_size), generator=generator,
                                  dtype=torch.bfloat16, device=device) * 0.1
            masks = causal_mask(torch, query, past, device)
            positions = torch.arange(past, past+query, device=device)[None]
            pos_emb = rope(initial, positions)
            layers = {}
            for relative in range(len(banks)-depth, len(banks)):
                shape = (1, config.num_key_value_heads, past+query, config.head_dim)
                cache = FixedPastKV(torch.randn(shape, generator=generator, dtype=torch.bfloat16, device=device)*0.1,
                                    torch.randn(shape, generator=generator, dtype=torch.bfloat16, device=device)*0.1, past)
                frozen = None
                if history is not None:
                    rng = np.random.default_rng(8181 + draw*1009 + chunk_id*127 + banks[relative].layer)
                    rows = rng.choice(len(history['expert_ids']), 2*query, replace=False)
                    ids = torch.as_tensor(history['expert_ids'][rows, banks[relative].layer],
                                          dtype=torch.int32, device=device)
                    weights = torch.as_tensor(history['weights'][rows, banks[relative].layer],
                                              dtype=torch.bfloat16, device=device)
                    frozen = (ids[rank*query:(rank+1)*query].contiguous(),
                              weights[rank*query:(rank+1)*query].contiguous())
                layers[relative] = dict(cache=cache, frozen=frozen)
            chunks.append(dict(id=chunk_id, depth=depth, start=len(banks)-depth,
                               past=past, initial=initial, mask=masks, positions=pos_emb, layers=layers))
    finally:
        if history is not None:
            history.close()
    return chunks


def validate_local_ffn(torch, banks, device, fused_experts):
    """Per-layer independent eager FFN check, outside all measurements."""
    results = []
    for bank in banks:
        x = torch.linspace(-.2, .2, 4*bank.w1.shape[-1], device=device).reshape(4, -1).to(torch.bfloat16)
        # Explicitly include both local and remote logical experts.
        ids = torch.tensor([[0, 1, 63, 64, 65, 126, 127, 30]]*4, device=device, dtype=torch.int32)
        weights = torch.full((4, 8), .125, device=device, dtype=torch.bfloat16)
        actual = fused_experts(x, bank.w1, bank.w2, weights, ids,
                               global_num_experts=128, expert_map=bank.expert_map)
        reference = torch.zeros_like(x)
        for expert in (0, 1, 63, 64, 65, 126, 127, 30):
            local = int(bank.expert_map[expert].item())
            if local < 0:
                continue
            row, slot = torch.where(ids == expert)
            gate, up = torch.nn.functional.linear(x[row], bank.w1[local]).chunk(2, -1)
            value = torch.nn.functional.linear(torch.nn.functional.silu(gate)*up, bank.w2[local])
            reference.index_add_(0, row, value * weights[row, slot, None])
        torch.testing.assert_close(actual, reference, rtol=.04, atol=.01)
        delta = actual.float()-reference.float()
        results.append(dict(layer=bank.layer, max_abs=float(delta.abs().max()),
                            rms=float(delta.square().mean().sqrt()), rtol=.04, atol=.01))
    return results


def execute(torch, dist, banks, chunks, method, min_run, fused_experts, comm_stream,
            *, routing='native', replay=None, timeline=True, override=None):
    from h1_policies import OfficialMaxUtilPolicy, next_deferred_steps
    from vllm.model_executor.layers.fused_moe import override_config
    from contextlib import nullcontext

    num_layers, query = len(banks), chunks[0]['initial'].shape[1]
    compute_stream = torch.cuda.current_stream()
    official = None
    if method in ('maxutil', 'defer2', 'defer4') and replay is None:
        official = OfficialMaxUtilPolicy(min_run, {'maxutil': 0, 'defer2': 2, 'defer4': 4}[method])
        # Official masks are model-engine setup, not a per-request operation.
        official.balancer.prepare(len(chunks)); official._mask_capacity = len(chunks)
    states = [dict(id=c['id'], layer=c['start'], defer_age=0, hidden=c['initial'].clone(),
                   source=c, prepared=None) for c in chunks]
    rows, decisions, done = [], [], {}
    attention_calls = ffn_calls = 0
    decision_ms = count_readback_ms = 0.0
    cursor = 0

    def event(required=False):
        return torch.cuda.Event(enable_timing=timeline) if timeline or required else None

    def record(ev):
        if ev is not None:
            ev.record()

    def prepare(state):
        nonlocal attention_calls
        relative, source = state['layer'], state['source']
        bank, kv = banks[relative], source['layers'][relative]
        e = {k: event(k in ('dispatch_end', 'ffn_end', 'combine_end')) for k in
             ('attention_start', 'attention_end', 'routing_end', 'dispatch_end',
              'ffn_start', 'ffn_end', 'combine_end')}
        e['residual_end'] = torch.cuda.Event(enable_timing=True)
        record(e['attention_start'])
        normalized = bank.input_norm(state['hidden'])
        attention, _ = bank.attention(normalized, source['positions'], source['mask'], kv['cache'])
        residual = state['hidden'] + attention
        normalized = bank.post_norm(residual).reshape(query, -1).contiguous()
        record(e['attention_end'])
        _, native_weights, native_ids = bank.router(normalized)
        ids, weights = native_ids.to(torch.int32), native_weights
        if routing == 'historical':
            ids, weights = kv['frozen']
        record(e['routing_end'])
        route_ready = torch.cuda.Event()
        route_ready.record()
        gathered_h = torch.empty((2*query, normalized.shape[-1]), device=normalized.device, dtype=normalized.dtype)
        gathered_i = torch.empty((2*query, 8), device=ids.device, dtype=ids.dtype)
        gathered_w = torch.empty((2*query, 8), device=weights.device, dtype=weights.dtype)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(route_ready)
            dist.all_gather_into_tensor(gathered_h, normalized)
            dist.all_gather_into_tensor(gathered_i, ids.contiguous())
            dist.all_gather_into_tensor(gathered_w, weights.contiguous())
            record(e['dispatch_end'])
        # NCCL uses these source allocations on a different stream. In
        # particular normalized/native_weights otherwise die at prepare exit.
        normalized.record_stream(comm_stream)
        ids.record_stream(comm_stream)
        weights.record_stream(comm_stream)
        data = dict(chunk=state['id'], relative_layer=relative, layer=bank.layer,
                    past_tokens=source['past'], query_tokens_per_rank=query,
                    remaining_layers=num_layers-relative, residual=residual,
                    gathered_h=gathered_h, gathered_i=gathered_i, gathered_w=gathered_w,
                    native_ids=native_ids, ids=ids, events=e, ready_step=len(decisions),
                    weights=weights,
                    counts=None, defer_age_on_selection=None)
        state['prepared'] = data
        rows.append(data)
        attention_calls += 1

    # Input clones/cache construction are outside the measured interval.
    torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    began = time.perf_counter(); start.record()
    for state in states:
        prepare(state)
    ready = states[:]
    while ready:
        read_started = time.perf_counter()
        if replay is None:
            for state in ready:
                data = state['prepared']
                if data['counts'] is None:
                    # Only already-produced routing may enter the online decision.
                    data['events']['dispatch_end'].synchronize()
                    counts = torch.stack([(data['gathered_i'] < 64).sum(),
                                          (data['gathered_i'] >= 64).sum()])
                    data['counts'] = counts.cpu().tolist()
        count_readback_ms += (time.perf_counter()-read_started)*1000
        descriptors = [dict(id=s['id'], counts=s['prepared']['counts'],
                            remaining_layers=num_layers-s['layer'], defer_age=s['defer_age']) for s in ready]
        decision_started = time.perf_counter()
        if replay is not None:
            if len(decisions) >= len(replay):
                raise ValueError('replay schedule ended early')
            expected = replay[len(decisions)]
            if expected['ready'] != [s['id'] for s in ready]:
                raise ValueError('replay ready-list ordering changed')
            selected_ids = expected['selected']
            check_schedule_choice([s['id'] for s in ready], selected_ids, min_run)
            indices = [[s['id'] for s in ready].index(i) for i in selected_ids]
        elif official is not None:
            indices = official.select([s['counts'] for s in descriptors],
                                      [s['defer_age'] for s in descriptors])
        else:
            indices, cursor = choose_simple(method, descriptors, min_run, cursor, len(chunks))
        decision_ms += (time.perf_counter()-decision_started)*1000
        chosen = [ready[i] for i in indices]
        decisions.append(dict(step=len(decisions), ready=[s['id'] for s in ready],
                              selected=[s['id'] for s in chosen], descriptors=descriptors))
        ages = next_deferred_steps([s['defer_age'] for s in ready], indices)
        selected_set = set(indices)
        deferred = [s for i, s in enumerate(ready) if i not in selected_set]
        for i, state in enumerate(ready):
            if i in selected_set:
                state['prepared']['defer_age_on_selection'] = state['defer_age']
                state['prepared']['selected_step'] = len(decisions)-1
            state['defer_age'] = ages[i]
        # As in EasyInfra, each chunk uses its own actual layer bank. All chosen
        # FFNs are submitted first; combines may overlap subsequent chunk FFNs.
        for state in chosen:
            data, bank = state['prepared'], banks[state['layer']]
            compute_stream.wait_event(data['events']['dispatch_end'])
            record(data['events']['ffn_start'])
            with override_config(override) if override is not None else nullcontext():
                partial = fused_experts(data['gathered_h'], bank.w1, bank.w2,
                                        data['gathered_w'], data['gathered_i'],
                                        global_num_experts=128, expert_map=bank.expert_map)
            record(data['events']['ffn_end'])
            local_output = torch.empty((query, bank.w1.shape[-1]), device=partial.device, dtype=partial.dtype)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(data['events']['ffn_end'])
                dist.reduce_scatter_tensor(local_output, partial)
                record(data['events']['combine_end'])
            # Tell the allocator that NCCL still consumes these tensors.
            partial.record_stream(comm_stream)
            local_output.record_stream(compute_stream)
            data['local_output'] = local_output
            ffn_calls += 1
        newly_ready = []
        for state in chosen:
            data = state['prepared']
            compute_stream.wait_event(data['events']['combine_end'])
            state['hidden'] = data['residual'] + data['local_output'][None]
            record(data['events']['residual_end'])
            state['layer'] += 1
            if state['layer'] == num_layers:
                done[state['id']] = data['events']['residual_end']
            else:
                newly_ready.append(state)
        # Match the upstream pool boundary: complete all chosen epilogues,
        # then advance their next Attention/routing stages in chosen order.
        for state in newly_ready:
            prepare(state)
        # Exact official ready ordering: deferred, then newly returned chunks.
        ready = deferred + newly_ready
    if replay is not None and len(decisions) != len(replay):
        raise ValueError('replay schedule has unused rounds')
    end.record(); end.synchronize()
    wall_ms = (time.perf_counter()-began)*1000
    expected_work = sum(c['depth'] for c in chunks)
    if attention_calls != expected_work or ffn_calls != expected_work:
        raise AssertionError('Attention/FFN work count changed')
    timeline_rows, route_rows = [], []
    for row in rows:
        ev = row['events']
        record_row = {k: row[k] for k in ('chunk', 'relative_layer', 'layer', 'past_tokens',
                     'query_tokens_per_rank', 'remaining_layers', 'ready_step', 'selected_step',
                     'defer_age_on_selection')}
        record_row['counts'] = [(row['gathered_i'] < 64).sum().item(),
                                (row['gathered_i'] >= 64).sum().item()]
        if timeline:
            record_row['gpu_event_ms'] = {k: start.elapsed_time(v) for k, v in ev.items()}
            record_row['dispatch_to_ffn_ms'] = ev['dispatch_end'].elapsed_time(ev['ffn_start'])
            record_row['attention_ms'] = ev['attention_start'].elapsed_time(ev['attention_end'])
            record_row['ffn_ms'] = ev['ffn_start'].elapsed_time(ev['ffn_end'])
            record_row['combine_wait_and_work_ms'] = ev['ffn_end'].elapsed_time(ev['combine_end'])
        timeline_rows.append(record_row)
        route_rows.append(dict(chunk=row['chunk'], layer=row['layer'],
                               ids=row['ids'].cpu().tolist(),
                               weights=row['weights'].float().cpu().tolist(),
                               native_ids=row['native_ids'].cpu().tolist()))
    outputs = {s['id']: s['hidden'].cpu() for s in states}
    result = dict(wall_ms=wall_ms, gpu_elapsed_ms=start.elapsed_time(end),
                  chunk_completion_ms={str(i): start.elapsed_time(ev) for i, ev in done.items()},
                  decision_cpu_ms=decision_ms, routing_count_wait_and_readback_cpu_ms=count_readback_ms,
                  attention_calls=attention_calls, ffn_calls=ffn_calls,
                  total_global_assignments=expected_work*2*query*8,
                  decisions=decisions, timeline=timeline_rows, routes=route_rows)
    return result, outputs


def compare_outputs(torch, reference, observed):
    details = {}
    for key in reference:
        delta = reference[key].float()-observed[key].float()
        details[str(key)] = dict(exact=bool(torch.equal(reference[key], observed[key])),
                                 max_abs=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()))
        torch.testing.assert_close(reference[key], observed[key], rtol=.04, atol=.01)
    return dict(all_exact=all(v['exact'] for v in details.values()),
                all_close=True, chunks=details, rtol=.04, atol=.01)


def worker(rank, port, options):
    import torch
    import torch.distributed as dist
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=2,
                            timeout=timedelta(seconds=180))
    output = Path(options['out'])
    started = time.monotonic()
    records = []
    try:
        with torch.inference_mode():
            layers = list(range(options['layer_start'], options['layer_start']+options['num_layers']))
            config, banks, rope = load_banks(torch, rank, Path(options['model']), layers, torch.device('cuda', rank))
            checks = validate_local_ffn(torch, banks, rank, fused_experts)
            save(output / f'ffn_checks_rank{rank}.json', checks)
            comm_stream = torch.cuda.Stream()
            cases = block_cases(options['query_lengths'], options['num_layers'])
            if options['case_filter']:
                cases = [c for c in cases if options['case_filter'] in c['name']]
            if not cases:
                raise ValueError('no cases matched --case-filter')
            for case_index, case in enumerate(cases):
                for draw in range(options['draws']):
                    if time.monotonic()-started > options['max_seconds']:
                        raise TimeoutError('H1 worker reached its frozen wall-clock limit')
                    chunks = make_inputs(torch, config, case, draw, rank, torch.device('cuda', rank),
                                         banks, rope, options['routing'])
                    method_order = list(options['methods'])
                    offset = (case_index+draw) % len(method_order)
                    method_order = method_order[offset:]+method_order[:offset]
                    reference_outputs = reference_routes = None
                    warmups, schedules = {}, {}
                    for method in method_order:
                        result, observed = execute(torch, dist, banks, chunks, method, options['min_run'],
                                                   fused_experts, comm_stream, routing=options['routing'])
                        schedules[method] = result['decisions']
                        if reference_outputs is None:
                            reference_outputs, reference_routes = observed, result['routes']
                            torch.save(observed, output / f"{case['name']}_draw{draw}_reference_rank{rank}.pt")
                            save(output / f"{case['name']}_draw{draw}_routes_rank{rank}.json", reference_routes)
                        correctness = compare_outputs(torch, reference_outputs, observed)
                        if sorted(result['routes'], key=lambda r: (r['chunk'], r['layer'])) != sorted(reference_routes, key=lambda r: (r['chunk'], r['layer'])):
                            raise AssertionError('the same block produced different routing across methods')
                        warmups[method] = dict(correctness=correctness, decisions=result['decisions'])
                    save(output / f"{case['name']}_draw{draw}_warmup_rank{rank}.json", warmups)
                    for repeat in range(options['repeats']):
                        order = method_order[repeat % len(method_order):]+method_order[:repeat % len(method_order)]
                        modes = options['execution'] if repeat % 2 == 0 else options['execution'][::-1]
                        for mode in modes:
                            for method in order:
                                if time.monotonic()-started > options['max_seconds']:
                                    raise TimeoutError('H1 worker reached its frozen wall-clock limit')
                                result, observed = execute(torch, dist, banks, chunks, method, options['min_run'],
                                    fused_experts, comm_stream, routing=options['routing'],
                                    replay=schedules[method] if mode == 'replay' else None,
                                    timeline=repeat == 0)
                                correctness = compare_outputs(torch, reference_outputs, observed)
                                route_equal = sorted(result['routes'], key=lambda r: (r['chunk'], r['layer'])) == sorted(reference_routes, key=lambda r: (r['chunk'], r['layer']))
                                if not route_equal:
                                    raise AssertionError('measured routing changed from the warmup reference')
                                result.pop('routes')
                                record = dict(case=case, draw=draw, repeat=repeat, rank=rank,
                                              method=method, execution=mode, routing=options['routing'],
                                              physical_layers_zero_based=layers, route_equal=True,
                                              correctness=correctness, result=result)
                                records.append(record)
                                save(output / f'rank_{rank}.json', records)
                        if rank == 0:
                            print(case['name'], 'draw', draw, 'repeat', repeat, 'complete', flush=True)
                    if options['profile'] and case_index == 0 and draw == 0:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
                            execute(torch, dist, banks, chunks, 'maxutil', options['min_run'],
                                    fused_experts, comm_stream, routing=options['routing'])
                        prof.export_chrome_trace(str(output / f'profile_rank{rank}.json'))
                    del chunks, reference_outputs
            save(output / f'memory_rank{rank}.json', dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                                        gpu_name=torch.cuda.get_device_name(rank)))
    finally:
        dist.destroy_process_group()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', type=Path, default=MODEL)
    p.add_argument('--layer-start', type=int, default=30, help='zero based; default means human layers 31..36')
    p.add_argument('--num-layers', type=int, default=6)
    p.add_argument('--query-lengths', default='16,64')
    p.add_argument('--draws', type=int, default=3)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--min-run', type=int, default=3)
    p.add_argument('--case-filter', default='')
    p.add_argument('--routing', choices=('native', 'historical'), default='native')
    p.add_argument('--execution', default='online,replay')
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--max-seconds', type=float, default=1100)
    p.add_argument('--profile', action='store_true')
    args = vars(p.parse_args())
    args['query_lengths'] = [int(x) for x in args['query_lengths'].split(',')]
    args['execution'] = args['execution'].split(',')
    args['methods'] = args['methods'].split(',')
    if not set(args['execution']) <= {'online', 'replay'} or not args['execution']:
        p.error('execution must be online and/or replay')
    if not set(args['methods']) <= set(METHODS) or not args['methods']:
        p.error('unknown method')
    if not (1 <= args['min_run'] <= 4) or args['draws'] < 1 or args['repeats'] < 1:
        p.error('require min-run in 1..4 and positive draws/repeats')
    if args['layer_start'] < 0 or args['layer_start']+args['num_layers'] > 48:
        p.error('layer interval must lie within the actual 48-layer model')
    return args


def main():
    import torch.multiprocessing as mp
    options = parse_args()
    output = options['out']
    output.mkdir(parents=True, exist_ok=False)
    serializable = {k: str(v) if isinstance(v, Path) else v for k, v in options.items()}
    serializable.update(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                        input='synthetic hidden and fixed past KV; actual Qwen3 learned weights',
                        units='four local microbatches on each of two EP ranks; block, not request',
                        attention='official HF Qwen3MoeAttention with offset causal SDPA mask',
                        communication='NCCL allgather + reduce_scatter; one shared comm stream',
                        fusion='per-chunk per-layer expert bank; no cross-layer virtual bank',
                        replay='decisions captured in legal native online warmup; no online selection/readback',
                        timing='block wall includes online count wait/readback and decision CPU time; excludes setup',
                        root_seed=11717)
    save(output / 'design.json', serializable)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    started = time.time()
    try:
        mp.spawn(worker, args=(port, serializable), nprocs=2, join=True)
    except BaseException as error:
        save(output / 'completion.json', dict(completed=False, error=repr(error),
                                              elapsed_seconds=time.time()-started))
        raise
    save(output / 'completion.json', dict(completed=True, elapsed_seconds=time.time()-started))


if __name__ == '__main__':
    main()
