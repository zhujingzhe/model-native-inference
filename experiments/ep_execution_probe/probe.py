"""Two-rank, single-layer EP replay using existing vLLM BF16 kernels."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parent
MODEL = Path('/data1/hf_models/Qwen3-30B-A3B-Instruct-2507')
FEATURES = ROOT.parent / 'moe_neuron_modules/results/pilot_v1/features.npz'
H, I, E, K, LAYER = 2048, 768, 128, 8, 31
SEED = 231023


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def placement(ids, packed):
    counts = np.bincount(ids.reshape(-1), minlength=E)
    if not packed:
        slots = [list(range(64)), list(range(64, 128))]
    else:
        slots, load = [[], []], [0, 0]
        for expert in sorted(range(E), key=lambda e: (-int(counts[e]), e)):
            possible = [r for r in range(2) if len(slots[r]) < 64]
            rank = min(possible, key=lambda r: (load[r], len(slots[r]), r))
            slots[rank].append(expert)
            load[rank] += int(counts[expert])
        slots = [sorted(s) for s in slots]
    metrics = []
    for group in slots:
        rows = counts[group]
        metrics.append(dict(assignments=int(rows.sum()), active_experts=int((rows > 0).sum()),
                            max_expert_rows=int(rows.max()),
                            expert_rows=rows.tolist(), expert_ids=group,
                            padded_rows_m16=int(((rows + 15) // 16 * 16).sum())))
    return slots, metrics


def conditions():
    with np.load(FEATURES) as data:
        ids = data['expert_ids'][:, LAYER].astype(np.int64)
        key = 'weights' if 'weights' in data else 'router_weights'
        if key not in data:
            key = next(k for k in data.files if 'weight' in k)
        weights = data[key][:, LAYER].astype(np.float32)
    cases = []
    for batch in (1, 8, 32, 128):
        for draw in range(3):
            rng = np.random.default_rng(SEED + 100 * batch + draw)
            selected = rng.choice(len(ids), 2 * batch, replace=False)
            cases.append(dict(name=f'real_b{batch}_d{draw}', family='real', batch=batch,
                              source_rows=selected.tolist(), ids=ids[selected], weights=weights[selected]))
        for kind in ('concentrated', 'spread'):
            routed = []
            for row in range(2 * batch):
                offset = 0 if kind == 'concentrated' else (4 * row) % 64
                routed.append([*(offset + np.arange(4)), *(64 + offset + np.arange(4))])
            routed = np.asarray(routed, dtype=np.int64)
            cases.append(dict(name=f'{kind}_b{batch}', family=kind, batch=batch,
                              source_rows=[], ids=routed,
                              weights=np.full_like(routed, 1 / K, dtype=np.float32)))
    return cases


def load_weights():
    from safetensors import safe_open
    index = json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map']
    banks = {name: torch.empty((E, I, H) if name != 'down_proj' else (E, H, I),
                               dtype=torch.bfloat16) for name in ('gate_proj', 'up_proj', 'down_proj')}
    keys = {}
    for expert in range(E):
        for name in banks:
            key = f'model.layers.{LAYER}.mlp.experts.{expert}.{name}.weight'
            keys.setdefault(index[key], []).append((expert, name, key))
    for shard, rows in keys.items():
        with safe_open(MODEL / shard, framework='pt', device='cpu') as file:
            for expert, name, key in rows:
                banks[name][expert].copy_(file.get_tensor(key))
    return torch.cat([banks['gate_proj'], banks['up_proj']], dim=1).cuda(), banks['down_proj'].cuda()


@torch.inference_mode()
def reference(hidden, ids, weights, w1, w2):
    output = torch.zeros_like(hidden)
    for expert in sorted(set(ids.flatten().tolist())):
        token, choice = torch.where(ids == expert)
        gate, up = torch.nn.functional.linear(hidden[token], w1[expert]).chunk(2, dim=-1)
        value = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, w2[expert])
        output.index_add_(0, token, (value.float() * weights[token, choice, None]).to(output.dtype))
    return output


def worker(rank, port, output, marked_graph):
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank, world_size=2, timeout=timedelta(seconds=180))
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    records = []
    try:
        all_w1, all_w2 = load_weights()
        for ci, case in enumerate(conditions()):
            batch = case['batch']
            generator = torch.Generator().manual_seed(SEED + ci)
            hidden = (torch.randn((2 * batch, H), generator=generator) * .1).to(torch.bfloat16).cuda()
            ids = torch.as_tensor(case['ids'], dtype=torch.int32, device='cuda')
            weights = torch.as_tensor(case['weights'], dtype=torch.float32, device='cuda')
            start, end = rank * batch, (rank + 1) * batch
            local_h, local_i, local_w = hidden[start:end].contiguous(), ids[start:end].contiguous(), weights[start:end].contiguous()
            gathered_h, gathered_i, gathered_w = torch.empty_like(hidden), torch.empty_like(ids), torch.empty_like(weights)
            local_out = torch.empty_like(local_h)
            for method in (['static', 'count_packed'] if ci % 2 == 0 else ['count_packed', 'static']):
                slots, metrics = placement(case['ids'], method == 'count_packed')
                order = torch.tensor(slots[rank], device='cuda')
                w1, w2 = all_w1[order].contiguous(), all_w2[order].contiguous()
                expert_map = torch.full((E,), -1, device='cuda', dtype=torch.int32)
                expert_map[order] = torch.arange(64, device='cuda', dtype=torch.int32)
                events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)]

                def forward(mark=False):
                    if mark: events[0].record()
                    dist.all_gather_into_tensor(gathered_h, local_h)
                    dist.all_gather_into_tensor(gathered_i, local_i)
                    dist.all_gather_into_tensor(gathered_w, local_w)
                    if mark: events[1].record()
                    partial = fused_experts(gathered_h, w1, w2, gathered_w, gathered_i,
                                            global_num_experts=E, expert_map=expert_map)
                    if mark: events[2].record()
                    dist.reduce_scatter_tensor(local_out, partial)
                    if mark: events[3].record()
                    return local_out

                with torch.inference_mode():
                    forward()
                    target = reference(hidden, ids, weights, all_w1, all_w2)[start:end]
                    observed = local_out.clone()
                    torch.testing.assert_close(observed, target, rtol=.04, atol=.01)
                    error = float((observed.float() - target.float()).abs().max())
                    for _ in range(8): forward()
                    torch.cuda.synchronize(); dist.barrier()
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        forward(mark=marked_graph)
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    repetitions = []
                    for repeat in range(3):
                        dist.barrier(); torch.cuda.synchronize()
                        outer_start = torch.cuda.Event(enable_timing=True)
                        outer_end = torch.cuda.Event(enable_timing=True)
                        outer_start.record()
                        began = time.perf_counter()
                        for _ in range(20): graph.replay()
                        outer_end.record()
                        torch.cuda.synchronize()
                        wall = (time.perf_counter() - began) * 1000 / 20
                        repetitions.append(dict(wall_ms=wall,
                            dispatch_ms=events[0].elapsed_time(events[1]) if marked_graph else None,
                            expert_ms=events[1].elapsed_time(events[2]) if marked_graph else None,
                            combine_ms=events[2].elapsed_time(events[3]) if marked_graph else None,
                            layer_ms=events[0].elapsed_time(events[3]) if marked_graph else outer_start.elapsed_time(outer_end) / 20))
                    trace = None
                    if case['name'] == 'real_b32_d0' and method == 'static':
                        try:
                            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                                  torch.profiler.ProfilerActivity.CUDA]) as prof:
                                with torch.profiler.record_function('ep_layer_diagnostic'):
                                    forward(mark=True)
                                torch.cuda.synchronize()
                            trace = f'trace_rank{rank}.json'
                            prof.export_chrome_trace(str(Path(output) / trace))
                        except Exception as error_trace:
                            trace = repr(error_trace)
                record = dict(case=case['name'], family=case['family'], batch_per_rank=batch,
                              method=method, rank=rank, source_rows=case['source_rows'],
                              routing_ids=case['ids'].tolist(), routing_weights=case['weights'].tolist(),
                              rank_metrics=metrics, numerical_max_abs_error=error,
                              repetitions=repetitions, trace=trace)
                records.append(record)
                save(Path(output) / f'rank_{rank}.json', records)
                del graph
                dist.barrier()
                if rank == 0: print(case['name'], method, 'done', flush=True)
        save(Path(output) / f'memory_rank{rank}.json', dict(peak_allocated=torch.cuda.max_memory_allocated(),
                                                         gpu_name=torch.cuda.get_device_name()))
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--unmarked-graph', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    save(args.out / 'design.json', dict(model=str(MODEL), layer=LAYER, seed=SEED, source=str(FEATURES),
                                      hidden_source='fixed-seed synthetic random input',
                                      routing_source='historical final-prompt-position routes',
                                      rank_count=2, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                                      torch=torch.__version__, started=started,
                                      graph_replays_per_repeat=20, repeats=3,
                                      marked_graph=not args.unmarked_graph,
                                      oracle_repacking_cost_excluded=True))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    try:
        mp.spawn(worker, args=(port, str(args.out), not args.unmarked_graph), nprocs=2, join=True)
    except BaseException as error:
        save(args.out / 'completion.json', dict(completed=False, error=repr(error),
                                               elapsed_seconds=time.time() - started))
        raise
    save(args.out / 'completion.json', dict(completed=True, elapsed_seconds=time.time() - started))


if __name__ == '__main__':
    main()
