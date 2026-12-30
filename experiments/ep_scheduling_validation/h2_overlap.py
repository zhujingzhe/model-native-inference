"""Real Qwen3-MoE attention / expert-swap overlap stage replay.

This is not a reproduction of FreeBalance, a full decoder, or a serving benchmark.
Logical routes are frozen; only the physical owners of selected real experts change.
GPU execution is explicit opt-in via this script's CLI. Import and tests are CPU-only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import statistics
import time


class PeerCopy:
    """Capture-safe CUDA peer DMA; no cross-device PyTorch stream handshakes.

    Source banks are immutable, and caller supplies destination-stream dependencies.
    CUDA Runtime is loaded from the active environment, never installed or upgraded.
    """
    def __init__(self, torch):
        import ctypes
        import sysconfig
        lib_root = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
        candidates = [*lib_root.glob("cu13/lib/libcudart.so.13"),
                      *lib_root.glob("cuda_runtime/lib/libcudart.so*")]
        if not candidates:
            raise RuntimeError(f"Cannot locate active CUDA Runtime under {lib_root}")
        self.runtime = ctypes.CDLL(str(candidates[0]))
        # cudaMemcpyPeerAsync itself is not stream-capture compatible on this
        # runtime. UVA cudaMemcpyAsync(D2D) uses the same enabled peer mapping.
        self.runtime.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_void_p]
        self.runtime.cudaMemcpyAsync.restype = ctypes.c_int
        self.runtime.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
        self.runtime.cudaDeviceEnablePeerAccess.restype = ctypes.c_int
        for rank in (0, 1):
            with torch.cuda.device(rank):
                result = self.runtime.cudaDeviceEnablePeerAccess(1 - rank, 0)
                if result not in (0, 704):  # cudaErrorPeerAccessAlreadyEnabled
                    raise RuntimeError(f"cudaDeviceEnablePeerAccess failed: {result}")
                if result == 704:
                    self.runtime.cudaGetLastError()

    def copy(self, dst, src, count, rank, stream):
        if count == 0:
            return
        size = count * dst[0].numel() * dst.element_size()
        result = self.runtime.cudaMemcpyAsync(
            dst.data_ptr(), src.data_ptr(), size, 3, stream.cuda_stream)  # cudaMemcpyDeviceToDevice
        if result:
            raise RuntimeError(f"cudaMemcpyAsync(UVA D2D peer) failed: {result}")


@dataclass(frozen=True)
class Shape:
    batch: int
    query: int
    prefix: int

    @property
    def name(self):
        return f"b{self.batch}_q{self.query}_kv{self.prefix}"


def parse_shape(value: str) -> Shape:
    result = Shape(*map(int, value.split(":")))
    if result.batch < 1 or result.query < 1 or result.prefix < 0:
        raise ValueError(f"Invalid shape {value!r}")
    return result


def paper_budget(attention_ms: float, margin_ms: float) -> float:
    """FreeBalance Eq. 10, after profiling the same attention type AND shape."""
    return max(0.0, attention_ms - margin_ms)


def select_prefix(costs_ms, budget_ms: float) -> int:
    """A fixed conflict-free swap order; cumulative cost per one bidirectional link."""
    selected = 0
    for count, cost in enumerate(costs_ms):
        if cost <= budget_ms:
            selected = count
        else:
            break
    return selected


def choose_counts(costs_ms, attention_ms, reference_ms, margin_ms,
                  overlap_ms=None):
    max_count = len(costs_ms) - 1
    values = {
        "no_migration": 0,
        "serial_all": max_count,
        # Diagnostic of reusing a profile across shapes, NOT the paper baseline.
        "frozen_reference_guard": select_prefix(
            costs_ms, paper_budget(reference_ms, margin_ms)),
        "paper_same_shape_guard": select_prefix(
            costs_ms, paper_budget(attention_ms, margin_ms)),
    }
    if overlap_ms is not None:
        # Startup profiling, not an online oracle. Infer on separate measured trials.
        values["shape_overlap_guard"] = select_prefix(
            overlap_ms, max(0.0, attention_ms - margin_ms))
    return values


def output_diagnostics(torch, observed, expected):
    delta = (observed.float() - expected.float()).abs()
    return {
        "bitwise_equal": bool(torch.equal(observed, expected)),
        "max_abs": float(delta.max().item()),
        "mean_abs": float(delta.mean().item()),
        "finite": bool(torch.isfinite(observed).all().item()),
        "allclose_rtol_0.04_atol_0.01": bool(
            torch.allclose(observed, expected, rtol=0.04, atol=0.01)),
    }


def load_cpu_weights(torch, model: Path, layer: int, per_rank: int):
    from safetensors import safe_open
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    attention = {}
    experts = {}
    prefix = f"model.layers.{layer}.self_attn."
    keys = [key for key in weight_map if key.startswith(prefix)]
    for expert in [*range(per_rank), *range(64, 64 + per_rank)]:
        keys.extend(f"model.layers.{layer}.mlp.experts.{expert}.{name}.weight"
                    for name in ("gate_proj", "up_proj", "down_proj"))
    by_shard = {}
    for key in keys:
        by_shard.setdefault(weight_map[key], []).append(key)
    for shard, shard_keys in by_shard.items():
        with safe_open(model / shard, framework="pt", device="cpu") as reader:
            for key in shard_keys:
                value = reader.get_tensor(key).to(dtype=torch.bfloat16)
                if key.startswith(prefix):
                    attention[key[len(prefix):]] = value
                else:
                    experts[key] = value
    banks = []
    for origin in (0, 64):
        w1 = torch.stack([
            torch.cat([experts[f"model.layers.{layer}.mlp.experts.{e}.{name}.weight"]
                       for name in ("gate_proj", "up_proj")], dim=0)
            for e in range(origin, origin + per_rank)])
        w2 = torch.stack([
            experts[f"model.layers.{layer}.mlp.experts.{e}.down_proj.weight"]
            for e in range(origin, origin + per_rank)])
        banks.append((w1.contiguous(), w2.contiguous()))
    return attention, banks


class ReplayCache:
    """Fixed KV storage; each replay overwrites query positions, never grows cache."""
    def __init__(self, key, value, prefix):
        self.key, self.value, self.prefix = key, value, prefix

    def update(self, key, value, layer_idx, *args, **kwargs):
        self.key[:, :, self.prefix:].copy_(key)
        self.value[:, :, self.prefix:].copy_(value)
        return self.key, self.value


class AttentionReplay:
    def __init__(self, torch, config, state, shape, device, seed, execution):
        from transformers.models.qwen3_moe.modeling_qwen3_moe import (
            Qwen3MoeAttention, Qwen3MoeRotaryEmbedding, apply_rotary_pos_emb)
        self.device, self.shape, self.graph = device, shape, None
        with torch.cuda.device(device):
            self.stream = torch.cuda.Stream(device=device)
            self.module = Qwen3MoeAttention(config, layer_idx=0).to(
                device=device, dtype=torch.bfloat16).eval()
            self.module.load_state_dict(state, strict=True)
            rope = Qwen3MoeRotaryEmbedding(config).to(device)
            generator = torch.Generator(device=device).manual_seed(seed)
            self.hidden = torch.randn((shape.batch, shape.query, config.hidden_size),
                                      device=device, dtype=torch.bfloat16,
                                      generator=generator) * .1
            pos = torch.arange(shape.prefix, shape.prefix + shape.query,
                               device=device)[None].expand(shape.batch, -1)
            self.rotary = rope(self.hidden, pos)
            full_shape = (shape.batch, config.num_key_value_heads,
                          shape.prefix + shape.query, config.head_dim)
            key = torch.zeros(full_shape, dtype=torch.bfloat16, device=device)
            value = torch.zeros_like(key)
            if shape.prefix:
                prefix_h = torch.randn((shape.batch, shape.prefix, config.hidden_size),
                                       device=device, dtype=torch.bfloat16,
                                       generator=generator) * .1
                pk = self.module.k_norm(self.module.k_proj(prefix_h).view(
                    shape.batch, shape.prefix, config.num_key_value_heads,
                    config.head_dim)).transpose(1, 2)
                pv = self.module.v_proj(prefix_h).view(
                    shape.batch, shape.prefix, config.num_key_value_heads,
                    config.head_dim).transpose(1, 2)
                prefix_pos = torch.arange(shape.prefix, device=device)[None].expand(
                    shape.batch, -1)
                pcos, psin = rope(prefix_h, prefix_pos)
                _, pk = apply_rotary_pos_emb(pk, pk, pcos, psin)
                key[:, :, :shape.prefix].copy_(pk)
                value[:, :, :shape.prefix].copy_(pv)
            self.cache = ReplayCache(key, value, shape.prefix)
            # Bottom-right causal mask: every query sees prefix and previous queries.
            # For q=1 all cached positions are visible, avoiding SDPA top-left causality.
            if shape.query == 1:
                self.mask = None
            else:
                columns = torch.arange(shape.prefix + shape.query, device=device)
                rows = torch.arange(shape.query, device=device) + shape.prefix
                self.mask = (columns[None, :] <= rows[:, None])[None, None]
            self.output = None
            self.stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self._forward()
            self.stream.synchronize()
            if execution == "graph":
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self._forward()
                self.stream.synchronize()

    def _forward(self):
        self.output, _ = self.module(self.hidden, self.rotary, self.mask,
                                     past_key_values=self.cache)

    def run(self):
        if self.graph is None:
            self._forward()
        else:
            self.graph.replay()
        return self.output


class StageReplay:
    """One host, two GPUs; actual peer copies and two-rank expert execution.

    Source banks are immutable and receiving slots are reset OUTSIDE each trial.
    This isolates a single migration episode. It does not model repeated placement
    history, a full all-to-all backend, NCCL launch costs, or a deployed scheduler.
    """
    def __init__(self, torch, config, banks_cpu, per_rank, window_execution="graph"):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
        self.torch, self.config = torch, config
        self.fused_experts, self.per_rank = fused_experts, per_rank
        self.window_execution = window_execution
        self.peer = PeerCopy(torch)
        self.window_graphs, self.copy_graphs = {}, {}
        self.base, self.resident, self.copy_stream = [], [], []
        for rank in (0, 1):
            with torch.cuda.device(rank):
                original = tuple(x.to(f"cuda:{rank}") for x in banks_cpu[rank])
                self.base.append(original)
                self.resident.append(tuple(x.clone() for x in original))
                self.copy_stream.append(torch.cuda.Stream(device=rank))
        self.bytes_per_expert = sum(x[0].numel() * x.element_size()
                                    for x in self.base[0])
        self.maps = {}
        for count in range(per_rank + 1):
            for rank in (0, 1):
                own = list(range(0 if rank == 0 else 64,
                                 (0 if rank == 0 else 64) + per_rank))
                other = list(range(64 if rank == 0 else 0,
                                   (64 if rank == 0 else 0) + per_rank))
                logical = other[:count] + own[count:]
                mapping = torch.full((config.num_local_experts,), -1,
                                     device=f"cuda:{rank}", dtype=torch.int32)
                mapping[torch.tensor(logical, device=f"cuda:{rank}")] = torch.arange(
                    per_rank, dtype=torch.int32, device=f"cuda:{rank}")
                self.maps[count, rank] = mapping

    def sync(self):
        for rank in (0, 1):
            self.torch.cuda.synchronize(rank)

    def reset(self):
        torch = self.torch
        for rank in (0, 1):
            with torch.cuda.device(rank):
                for dst, src in zip(self.resident[rank], self.base[rank]):
                    dst.copy_(src)
        self.sync()

    def _copy_rank(self, rank, count):
        for dst, src in zip(self.resident[rank], self.base[1 - rank]):
            self.peer.copy(dst, src, count, rank, self.copy_stream[rank])

    def migrate(self, count):
        torch = self.torch
        ends = []
        for rank in (0, 1):
            with torch.cuda.device(rank), torch.cuda.stream(self.copy_stream[rank]):
                self._copy_rank(rank, count)
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                ends.append(end)
        return ends

    def _window_graph(self, runner, rank, count, serial, minimal=False):
        key = (id(runner), rank, count, serial, minimal)
        if key in self.window_graphs:
            return self.window_graphs[key]
        torch = self.torch
        with torch.cuda.device(rank):
            self.sync()
            # Warm peer DMA and the exact attention shape before graph capture.
            with torch.cuda.stream(self.copy_stream[rank]):
                self._copy_rank(rank, count)
            with torch.cuda.stream(runner.stream):
                runner._forward()
            self.sync()
            graph = torch.cuda.CUDAGraph()
            events = {} if minimal else {
                name: torch.cuda.Event(enable_timing=True, external=True)
                for name in ("start", "attention_end", "copy_start", "copy_end", "end")}
            # Internal events enroll/fork/join streams during capture. External
            # timestamp events alone cannot establish the capture-stream relation.
            controls = {name: torch.cuda.Event(enable_timing=False, external=False)
                        for name in ("gate", "attention_end", "copy_end")}
            with torch.cuda.graph(graph, stream=runner.stream):
                if not minimal:
                    events["start"].record(runner.stream)
                controls["gate"].record(runner.stream)
                # Fork onto a copy stream from the same graph start, then join.
                self.copy_stream[rank].wait_event(controls["gate"])
                runner._forward()
                if not minimal:
                    events["attention_end"].record(runner.stream)
                controls["attention_end"].record(runner.stream)
                with torch.cuda.stream(self.copy_stream[rank]):
                    if serial:
                        self.copy_stream[rank].wait_event(controls["attention_end"])
                    if not minimal:
                        events["copy_start"].record(self.copy_stream[rank])
                    self._copy_rank(rank, count)
                    if not minimal:
                        events["copy_end"].record(self.copy_stream[rank])
                    controls["copy_end"].record(self.copy_stream[rank])
                runner.stream.wait_event(controls["copy_end"])
                if not minimal:
                    events["end"].record(runner.stream)
            self.sync()
            result = dict(graph=graph, events=events, output=runner.output)
            self.window_graphs[key] = result
            return result

    def release_window_graphs(self):
        self.sync()
        self.window_graphs.clear()

    def check_transfer(self, count):
        torch = self.torch
        self.sync()
        for rank in (0, 1):
            for bank in (0, 1):
                if not torch.equal(self.resident[rank][bank][:count].cpu(),
                                   self.base[1 - rank][bank][:count].cpu()):
                    return False
                if not torch.equal(self.resident[rank][bank][count:].cpu(),
                                   self.base[rank][bank][count:].cpu()):
                    return False
        return True

    def prepare_tail(self, shape, seed=9301):
        torch = self.torch
        n = 2 * shape.batch * shape.query
        rng = random.Random(seed + n)
        available = [*range(self.per_rank), *range(64, 64 + self.per_rank)]
        k = self.config.num_experts_per_tok
        if len(available) < k:
            raise ValueError("Need at least top-k actual experts")
        ids_cpu = [rng.sample(available, k) for _ in range(n)]
        weights_cpu = [[1.0 / k] * k for _ in range(n)]
        self.routes = []
        self.gathered, self.returned = [], None
        self.route_ids_cpu = ids_cpu
        self.logical_counts = {e: sum(row.count(e) for row in ids_cpu) for e in available}
        for rank in (0, 1):
            with torch.cuda.device(rank):
                self.routes.append((torch.tensor(ids_cpu, dtype=torch.int32, device=rank),
                                    torch.tensor(weights_cpu, dtype=torch.float32, device=rank)))
                self.gathered.append(torch.empty((n, self.config.hidden_size),
                                                dtype=torch.bfloat16, device=rank))
        self.returned = torch.empty_like(self.gathered[0])
        self.sync()

    def tail(self, runners, count, attention_ends, migration_ends, timed=True):
        torch = self.torch
        partial, finishes = [], []
        n_local = runners[0].shape.batch * runners[0].shape.query
        for rank in (0, 1):
            stream = runners[rank].stream
            with torch.cuda.device(rank), torch.cuda.stream(stream):
                stream.wait_event(attention_ends[1 - rank])
                stream.wait_event(migration_ends[rank])
                self.gathered[rank][:n_local].copy_(
                    runners[0].output.reshape(n_local, -1), non_blocking=True)
                self.gathered[rank][n_local:].copy_(
                    runners[1].output.reshape(n_local, -1), non_blocking=True)
                ids, weights = self.routes[rank]
                partial.append(self.fused_experts(
                    self.gathered[rank], *self.resident[rank], weights, ids,
                    global_num_experts=self.config.num_local_experts,
                    expert_map=self.maps[count, rank]))
                done = torch.cuda.Event(enable_timing=timed)
                done.record()
                finishes.append(done)
        self.tail_finishes = finishes
        with torch.cuda.device(0), torch.cuda.stream(runners[0].stream):
            runners[0].stream.wait_event(finishes[1])
            self.returned.copy_(partial[1], non_blocking=True)
            return partial[0] + self.returned

    def window(self, runners, count, serial=False, with_tail=True):
        torch = self.torch
        graphs = None
        if self.window_execution == "graph":
            # Creation/JIT stays outside the timed trial.
            graphs = [self._window_graph(runners[r], r, count, serial) for r in (0, 1)]
        self.reset()
        starts, attn_ends = [], []
        wall_start = time.perf_counter()
        if graphs is None:
            # Diagnostic legacy submission: host launch skew remains measurable.
            for rank in (0, 1):
                with torch.cuda.device(rank), torch.cuda.stream(runners[rank].stream):
                    start = torch.cuda.Event(enable_timing=True)
                    start.record()
                    starts.append(start)
                    runners[rank].run()
                    done = torch.cuda.Event(enable_timing=True)
                    done.record()
                    attn_ends.append(done)
            for rank in (0, 1):
                with torch.cuda.device(rank), torch.cuda.stream(self.copy_stream[rank]):
                    self.copy_stream[rank].wait_event(starts[rank])
                    if serial:
                        for done in attn_ends:
                            self.copy_stream[rank].wait_event(done)
            copy_starts = []
            for rank in (0, 1):
                with torch.cuda.device(rank), torch.cuda.stream(self.copy_stream[rank]):
                    begin = torch.cuda.Event(enable_timing=True)
                    begin.record()
                    copy_starts.append(begin)
            migration_ends = self.migrate(count)
        else:
            graph_completions = []
            for rank in (0, 1):
                with torch.cuda.device(rank), torch.cuda.stream(runners[rank].stream):
                    graphs[rank]["graph"].replay()
                    runners[rank].output = graphs[rank]["output"]
                    done = torch.cuda.Event(enable_timing=False)
                    done.record()
                    graph_completions.append(done)
            starts = [g["events"]["start"] for g in graphs]
            attn_ends = [g["events"]["attention_end"] for g in graphs]
            copy_starts = [g["events"]["copy_start"] for g in graphs]
            migration_ends = [g["events"]["copy_end"] for g in graphs]
        # GPU-0 window marker joins both attention and both migration streams.
        dependency_ends = [*attn_ends, *migration_ends] if graphs is None else graph_completions
        with torch.cuda.device(0), torch.cuda.stream(runners[0].stream):
            for event in dependency_ends:
                runners[0].stream.wait_event(event)
            window_end = torch.cuda.Event(enable_timing=True)
            window_end.record()
        observed = (self.tail(runners, count, attn_ends, migration_ends) if graphs is None
                    else self.tail(runners, count, graph_completions, graph_completions)) if with_tail else None
        with torch.cuda.device(0), torch.cuda.stream(runners[0].stream):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
        self.sync()
        result = {
            "swaps": count,
            "transfer_bytes_total": 2 * count * self.bytes_per_expert,
            "attention_ms_by_rank": [starts[r].elapsed_time(attn_ends[r]) for r in (0, 1)],
            "copy_ms_by_rank": [copy_starts[r].elapsed_time(migration_ends[r]) for r in (0, 1)],
            "window_gpu0_join_ms": starts[0].elapsed_time(window_end),
            "segment_gpu0_join_ms": starts[0].elapsed_time(end),
            "wall_ms": (time.perf_counter() - wall_start) * 1000,
            "serial": serial,
            "with_tail": with_tail,
            "window_execution": self.window_execution,
        }
        attention_ms = result["attention_ms_by_rank"]
        copy_offset_ms = [starts[r].elapsed_time(copy_starts[r]) for r in (0, 1)]
        copy_finish_ms = [starts[r].elapsed_time(migration_ends[r]) for r in (0, 1)]
        result.update(
            copy_start_ms_from_local_start_by_rank=copy_offset_ms,
            copy_finish_ms_from_local_start_by_rank=copy_finish_ms,
            attention_end_ms_from_local_start_by_rank=attention_ms,
            # Timeline intersection proves overlap actually occurred on each rank;
            # CUDA event durations alone must not be interpreted as contention.
            copy_attention_overlap_ms_by_rank=[max(0.0, min(attention_ms[r], copy_finish_ms[r])
                                                     - max(0.0, copy_offset_ms[r]))
                                              if count else 0.0 for r in (0, 1)],
            migration_exposed_local_ms_by_rank=[max(0.0, copy_finish_ms[r] - attention_ms[r])
                                                for r in (0, 1)],
            host_submission_mode=("one graph per rank forks attention and peer copies at GPU start"
                                  if graphs else "single host queues attention, then peer copies"),
        )
        if with_tail:
            result["expert_end_ms_from_local_start_by_rank"] = [
                starts[r].elapsed_time(self.tail_finishes[r]) for r in (0, 1)]
            owner_sets = [set(range(self.per_rank)), set(range(64, 64 + self.per_rank))]
            for rank in (0, 1):
                own, other = sorted(owner_sets[rank]), sorted(owner_sets[1 - rank])
                assigned = other[:count] + own[count:]
                result.setdefault("rank_routed_rows_after_swap", []).append(
                    sum(self.logical_counts[e] for e in assigned))
        if observed is not None:
            result["output"] = observed.detach().clone()
        return result

    def window_minimal(self, runners, count, serial=False):
        """Same graph operations, only dependency events and outer total timing."""
        torch = self.torch
        graphs = [self._window_graph(runners[r], r, count, serial, minimal=True)
                  for r in (0, 1)]
        self.reset()
        wall_start = time.perf_counter()
        with torch.cuda.device(0), torch.cuda.stream(runners[0].stream):
            begin = torch.cuda.Event(enable_timing=True)
            begin.record()
        done_by_rank = []
        for rank in (0, 1):
            with torch.cuda.device(rank), torch.cuda.stream(runners[rank].stream):
                graphs[rank]["graph"].replay()
                runners[rank].output = graphs[rank]["output"]
                done = torch.cuda.Event(enable_timing=False)
                done.record()
                done_by_rank.append(done)
        observed = self.tail(runners, count, done_by_rank, done_by_rank, timed=False)
        with torch.cuda.device(0), torch.cuda.stream(runners[0].stream):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
        self.sync()
        wall_ms = (time.perf_counter() - wall_start) * 1000
        owner_sets = [list(range(self.per_rank)), list(range(64, 64 + self.per_rank))]
        loads = []
        for rank in (0, 1):
            assigned = owner_sets[1 - rank][:count] + owner_sets[rank][count:]
            loads.append(sum(self.logical_counts[e] for e in assigned))
        return dict(swaps=count, transfer_bytes_total=2 * count * self.bytes_per_expert,
                    segment_gpu0_join_ms=begin.elapsed_time(end), wall_ms=wall_ms,
                    serial=serial, with_tail=True, window_execution="graph",
                    timing_components="minimal", rank_routed_rows_after_swap=loads,
                    output=observed.detach().clone())

    def copy_profile(self, count, repeats):
        torch = self.torch
        if count == 0:
            return 0.0
        # Replay exactly two contiguous DMA operations per rank from one graph;
        # exclude Python enqueue gaps and first-use peer initialization.
        for rank in (0, 1):
            key = (rank, count)
            if key in self.copy_graphs:
                continue
            with torch.cuda.device(rank):
                graph = torch.cuda.CUDAGraph()
                begin, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
                with torch.cuda.stream(self.copy_stream[rank]):
                    for _ in range(3):
                        self._copy_rank(rank, count)
                self.copy_stream[rank].synchronize()
                with torch.cuda.graph(graph, stream=self.copy_stream[rank]):
                    begin.record()
                    self._copy_rank(rank, count)
                    end.record()
                self.copy_graphs[key] = (graph, begin, end)
        for _ in range(3):
            for rank in (0, 1):
                with torch.cuda.device(rank), torch.cuda.stream(self.copy_stream[rank]):
                    self.copy_graphs[rank, count][0].replay()
            self.sync()
        records = []
        for _ in range(repeats):
            self.reset()
            for rank in (0, 1):
                with torch.cuda.device(rank), torch.cuda.stream(self.copy_stream[rank]):
                    self.copy_graphs[rank, count][0].replay()
            self.sync()
            records.append(max(self.copy_graphs[r, count][1].elapsed_time(
                self.copy_graphs[r, count][2]) for r in (0, 1)))
        return statistics.median(records)


def profile_attention(torch, runners, repeats, stage=None):
    if stage is not None:
        # Identical graph/event boundaries to the overlapped trial. External
        # event -> Python graph.replay() would add host enqueue gaps to budget.
        for _ in range(3):
            stage.window(runners, 0, with_tail=False)
        records = [stage.window(runners, 0, with_tail=False)["attention_ms_by_rank"]
                   for _ in range(repeats)]
        return [statistics.median(row[r] for row in records) for r in (0, 1)]
    records = []
    for _ in range(repeats):
        times = []
        for rank in (0, 1):
            with torch.cuda.device(rank), torch.cuda.stream(runners[rank].stream):
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                runners[rank].run()
                end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end))
        records.append(times)
    return [statistics.median(row[r] for row in records) for r in (0, 1)]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(
        "/data1/hf_models/Qwen3-30B-A3B-Instruct-2507"))
    parser.add_argument("--layer", type=int, default=16)
    parser.add_argument("--experts-per-rank", type=int, default=8)
    parser.add_argument("--shapes", nargs="+", default=[
        "1:1:128", "1:1:2048", "1:1:8192", "4:1:8192",
        "1:16:0", "1:16:2048", "1:128:0", "1:128:8192"])
    parser.add_argument("--reference-shape", default="1:128:8192")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--calibration-repeats", type=int, default=5)
    parser.add_argument("--margin-ms", type=float, default=.02)
    parser.add_argument("--execution", choices=["graph", "eager"], default="graph")
    parser.add_argument("--window-execution", choices=["graph", "eager"], default="graph")
    parser.add_argument("--timing-components", choices=["diagnostic", "minimal"],
                        default="diagnostic")
    parser.add_argument("--seconds", type=float, default=1100)
    parser.add_argument("--seed", type=int, default=8401)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    if not (4 <= args.experts_per_rank <= 16):
        raise ValueError("experts-per-rank must be between 4 and 16")
    if args.repeats < 1 or args.calibration_repeats < 1 or args.margin_ms < 0:
        raise ValueError("repeats must be positive and margin nonnegative")
    if args.timing_components == "minimal" and args.window_execution != "graph":
        raise ValueError("Minimal timing requires --window-execution graph")
    import torch
    from transformers import AutoConfig
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Expose exactly two reserved GPUs using CUDA_VISIBLE_DEVICES")
    if not all(torch.cuda.can_device_access_peer(a, b) for a, b in [(0, 1), (1, 0)]):
        raise RuntimeError("Bidirectional CUDA peer access is required")
    args.out.mkdir(parents=True)
    began = time.monotonic()
    deadline = began + args.seconds
    config = AutoConfig.from_pretrained(args.model)
    config._attn_implementation = "sdpa"
    metadata = dict(
        scope="controlled real-layer/stage replay, not full-model or serving E2E",
        attention="HF Qwen3MoeAttention with real checkpoint weights; projected synthetic KV",
        attention_execution=args.execution,
        window_execution=args.window_execution,
        timing_components=args.timing_components,
        tail="vLLM fused_experts on two GPUs; peer-copy gather and sum, not NCCL all-to-all",
        freebalance_reproduction=False,
        command_args={key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        torch=torch.__version__, gpus=[torch.cuda.get_device_name(r) for r in (0, 1)],
        physical_visibility=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        started_unix=time.time(), correctness_scope="stage outputs and exact migrated BF16 bytes",
    )
    save_json(args.out / "metadata.json", metadata)
    attention, banks = load_cpu_weights(torch, args.model, args.layer, args.experts_per_rank)
    with torch.inference_mode():
        stage = StageReplay(torch, config, banks, args.experts_per_rank, args.window_execution)
        # Startup calibration is separately measured and included in run resource time.
        calibration_started = time.monotonic()
        copy_costs = [0.0] + [stage.copy_profile(n, args.calibration_repeats)
                             for n in range(1, args.experts_per_rank + 1)]
        # Enforce a conservative monotonic envelope, not optimistic timing noise.
        copy_costs = [max(copy_costs[:i + 1]) for i in range(len(copy_costs))]
        ref_shape = parse_shape(args.reference_shape)
        reference = [AttentionReplay(torch, config, attention, ref_shape, r, args.seed * 100 + r,
                                     args.execution) for r in (0, 1)]
        reference_by_rank = profile_attention(torch, reference, args.calibration_repeats, stage)
        reference_ms = min(reference_by_rank)
        stage.release_window_graphs()
        del reference
        stage.sync()
        save_json(args.out / "copy_calibration.json", dict(
            cumulative_bidirectional_cost_ms=copy_costs,
            bytes_per_expert=stage.bytes_per_expert,
            reference_shape=asdict(ref_shape), reference_attention_ms=reference_ms,
            reference_attention_ms_by_rank=reference_by_rank,
            calibration_wall_seconds=time.monotonic() - calibration_started))
        rows = []
        for shape_index, shape_value in enumerate(args.shapes):
            if time.monotonic() >= deadline:
                break
            shape = parse_shape(shape_value)
            shape_calibration_started = time.monotonic()
            runners = [AttentionReplay(torch, config, attention, shape, r, args.seed * 100 + r,
                                       args.execution) for r in (0, 1)]
            stage.prepare_tail(shape, seed=args.seed + 1000)
            solo = profile_attention(torch, runners, args.calibration_repeats, stage)
            # Same-shape concurrent calibration on a separate set of repeats.
            # Current-shape guard uses migration-exposed delay, not full-stage speedup.
            incremental = [0.0]
            baseline_windows = [stage.window(runners, 0, with_tail=False)[
                "window_gpu0_join_ms"] for _ in range(args.calibration_repeats)]
            solo_window = statistics.median(baseline_windows)
            calibration_windows = []
            for count in range(1, args.experts_per_rank + 1):
                for _ in range(3):
                    stage.window(runners, count, with_tail=False)
                windows = [stage.window(runners, count, with_tail=False)
                           for _ in range(args.calibration_repeats)]
                increment = statistics.median(x["window_gpu0_join_ms"] for x in windows) - solo_window
                # Admissible if exposed cost fits margin; do not call this the paper policy.
                incremental.append(max(0.0, increment))
                calibration_windows.append(dict(swaps=count, records=windows))
            # Guard admission is direct exposed-delay control, maximum allowed = margin.
            overlap_costs = [max(incremental[:i + 1]) for i in range(len(incremental))]
            # Shared count must satisfy BOTH ranks: max(copy cost) <= min(rank budget).
            counts = choose_counts(copy_costs, min(solo), reference_ms, args.margin_ms)
            counts["shape_overlap_guard"] = select_prefix(overlap_costs, args.margin_ms)
            save_json(args.out / f"calibration_{shape.name}.json", dict(
                shape=asdict(shape), attention_solo_ms_by_rank=solo,
                baseline_window_ms=solo_window, overlap_incremental_ms=overlap_costs,
                overlap_records=calibration_windows, selected_swaps=counts,
                logical_routed_rows_by_expert=stage.logical_counts,
                shape_calibration_wall_seconds=time.monotonic() - shape_calibration_started,
                paper_same_shape_budget_ms=paper_budget(min(solo), args.margin_ms)))
            # Warm every count selected by a policy before formal measurements/JIT.
            expected = None
            for count in sorted(set(counts.values())):
                warm = stage.window(runners, count)
                if count == 0:
                    expected = warm.pop("output")
                if args.timing_components == "minimal":
                    stage.window_minimal(runners, count)
            if expected is None:
                raise AssertionError("No-migration reference missing")
            for repeat in range(args.repeats):
                methods = list(counts)
                random.Random(args.seed + 2000 + shape_index * 100 + repeat).shuffle(methods)
                for method in methods:
                    if time.monotonic() >= deadline:
                        break
                    execute = (stage.window_minimal if args.timing_components == "minimal"
                               else stage.window)
                    row = execute(runners, counts[method], serial=(method == "serial_all"))
                    output = row.pop("output")
                    row.update(method=method, repeat=repeat, shape=asdict(shape), shape_name=shape.name)
                    row["output_check"] = output_diagnostics(torch, output, expected)
                    # Exact byte checking is outside timing, but part of run GPU budget.
                    row["transfer_bytes_equal"] = stage.check_transfer(counts[method])
                    row["attention_solo_ms_by_rank"] = solo
                    if "attention_ms_by_rank" in row:
                        row["attention_slowdown_by_rank"] = [
                            row["attention_ms_by_rank"][r] / solo[r] for r in (0, 1)]
                        row["migration_exposed_window_ms"] = max(
                            0.0, row["window_gpu0_join_ms"] - solo_window)
                    rows.append(row)
                    save_json(args.out / "records.json", rows)
                    if (not row["transfer_bytes_equal"] or not row["output_check"]["finite"]
                            or not row["output_check"]["allclose_rtol_0.04_atol_0.01"]):
                        raise AssertionError("Transfer/output correctness failure; see records")
                if time.monotonic() >= deadline:
                    break
            stage.release_window_graphs()
            del runners, expected
            stage.sync()
    save_json(args.out / "completion.json", dict(
        elapsed_seconds=time.monotonic() - began,
        gpu_hours_upper_bound=2 * (time.monotonic() - began) / 3600,
        timed_out=time.monotonic() >= deadline,
        measured_records=len(rows), expected_records=len(args.shapes) * args.repeats * 5,
        output_allclose=all(row["output_check"]["allclose_rtol_0.04_atol_0.01"] for row in rows),
        output_bitwise=all(row["output_check"]["bitwise_equal"] for row in rows),
        transfer_bytes_all_equal=all(row["transfer_bytes_equal"] for row in rows)))


if __name__ == "__main__":
    main()
