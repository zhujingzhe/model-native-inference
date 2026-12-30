"""Run the pinned EasyBalance MaxUtil selector without importing its model engine.

The selection and age-update code is loaded verbatim from upstream source AST.
Only import wiring/device/stream helpers are supplied here. This adapter does not
execute a model and its CPU tests are not performance evidence for EP serving.
"""

from __future__ import annotations

import ast
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Dict, List

import torch


PINNED_COMMIT = "6327f7bf24086547de8f622f2a00fd763024b3e9"
UPSTREAM = Path(__file__).parent / "upstream" / "EasyInfra"


@dataclass(eq=False)
class _ReadyChunk:
    chunk_id: int
    global_tok_device_count: torch.Tensor
    num_deferred_steps: int


class _CpuTorch:
    # torch.cuda.stream(None) still queries the current device in torch 2.13
    # when CUDA is visible. Keep this CPU selector's stream context truly inert
    # without changing global torch state or upstream selection code.
    cuda = SimpleNamespace(stream=lambda _stream: nullcontext())

    def __getattr__(self, name):
        return getattr(torch, name)


def _load_definitions(path: Path, names: set[str], namespace: dict) -> None:
    """Load named upstream definitions, bypassing unrelated engine imports."""
    source = ast.parse(path.read_text(), filename=str(path))
    definitions = []
    found = set()
    for node in source.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            node_names = {node.name}
        elif isinstance(node, ast.Assign):
            node_names = {n.id for n in node.targets if isinstance(n, ast.Name)}
        else:
            continue
        if node_names & names:
            definitions.append(node)
            found.update(node_names & names)
    if found != names:
        raise RuntimeError(f"Missing upstream definitions in {path}: {names - found}")
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)


class OfficialMaxUtilPolicy:
    """Official MaxUtil, including tie-breaking, optional defer cap and ordering.

    ``select`` receives ready-chunk-by-EP-rank token counts, and returns positions
    in that same ready list. The caller owns actual model/KV/progress state. For
    the next round, retain ``last_deferred_steps`` for unexecuted ready chunks;
    newly ready chunks start at zero. Counts must describe already available
    routing decisions, not future layers.

    ``device='cpu'`` performs no CUDA initialization. A CUDA device is supported
    when the experiment coordinator explicitly runs GPU work; do not hide its
    count copies or synchronization time from end-to-end measurements.
    """

    def __init__(
        self,
        min_run_chunks: int = 3,
        max_deferred_steps: int = 0,
        device: str = "cpu",
        upstream: Path = UPSTREAM,
    ) -> None:
        if min_run_chunks < 1 or max_deferred_steps < 0:
            raise ValueError("Require min_run_chunks >= 1 and max_deferred_steps >= 0")
        self.device = torch.device(device)
        self.last_deferred_steps: list[int] = []
        self._mask_capacity = 0
        namespace = {
            "torch": _CpuTorch() if self.device.type == "cpu" else torch,
            "time": time,
            "Enum": Enum,
            "List": List,
            "Dict": Dict,
            "ChunkBlock": _ReadyChunk,
            "get_device": lambda: str(self.device),
            "get_current_stream": lambda: None,
            "create_overlap_stream": lambda: torch.cuda.Stream(device=self.device),
        }
        schedule = upstream / "easyinfra" / "schedule"
        _load_definitions(
            upstream / "easyinfra" / "utils" / "tensors.py",
            {"_to_cpu_list"}, namespace,
        )
        _load_definitions(
            schedule / "utils.py",
            {"ids_of_chunk_list", "pop_elements_of_list"}, namespace,
        )
        _load_definitions(
            schedule / "cross_layer_balancer.py",
            {"MoeBalanceStrategyType", "_SCHEDULE_CUDA_STREAM", "_init_schedule_stream",
             "DEFAULT_HEAVIEST_DEVICE", "MoeCrossLayerBalancer"}, namespace,
        )
        self.balancer = namespace["MoeCrossLayerBalancer"](
            num_min_run_chunks=min_run_chunks,
            num_max_deferred_steps=max_deferred_steps,
            cross_layer_scheduling_strategy="enumerate_max_util",
            record_decide_time=False,
        )

    def select(self, device_counts, deferred_steps=None) -> list[int]:
        counts = torch.as_tensor(device_counts, device=self.device)
        if counts.numel() == 0:
            self.last_deferred_steps = []
            return []
        if counts.ndim != 2 or counts.shape[1] < 1:
            raise ValueError("device_counts must have shape (ready_chunks, ep_ranks)")
        if bool((counts < 0).any()) or bool((counts.sum(1) <= 0).any()):
            raise ValueError("Each ready chunk must have nonnegative, nonempty routing")
        ages = [0] * len(counts) if deferred_steps is None else list(deferred_steps)
        if len(ages) != len(counts) or any(age < 0 for age in ages):
            raise ValueError("deferred_steps must match the ready list and be nonnegative")
        chunks = [
            _ReadyChunk(
                chunk_id=i,
                global_tok_device_count=counts[i],
                num_deferred_steps=int(ages[i]),
            )
            for i in range(len(counts))
        ]
        if len(chunks) > self._mask_capacity:
            self.balancer.prepare(len(chunks))
            self._mask_capacity = len(chunks)
        self.balancer.prepare_each_step([], chunks)
        for chunk in chunks:
            self.balancer.add_ready_chunk(chunk)
        selected, _ = self.balancer.sync_decide_which_run()
        indices = [chunk.chunk_id for chunk in selected]
        self.balancer.finalize_each_step()
        self.last_deferred_steps = [chunk.num_deferred_steps for chunk in chunks]
        return indices


def run_all(device_counts) -> list[int]:
    """No cross-layer deferral; retain the ready-list order."""
    return list(range(len(device_counts)))


def next_deferred_steps(ages, selected) -> list[int]:
    """Explicit state update matching upstream finalize_each_step."""
    selected = set(selected)
    return [0 if i in selected else int(age) + 1 for i, age in enumerate(ages)]
