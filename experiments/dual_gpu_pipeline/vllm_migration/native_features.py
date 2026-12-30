"""Untimed feature copies at an existing native compiled attention boundary.

Pinned to Qwen3/vLLM 0.30's cached split graph. No target graph retracing or
arithmetic change: only copy an already-materialized residual and final hidden.
"""

import operator
from pathlib import Path

import torch


class NativeFeatureCollector:
    def __init__(self, worker, layer):
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx._graph_pickler import GraphPickler
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        self.worker, self.layer = worker, layer
        self.model, self.runner = worker.get_model(), worker.model_runner
        assert type(self.model).__name__ == "Qwen3ForCausalLM"
        assert worker.vllm_config.parallel_config.tensor_parallel_size == 1
        assert worker.vllm_config.scheduler_config.max_num_seqs == 1
        assert not hasattr(worker, "migration_pipeline")
        compiled = self.model.model.aot_compiled_fn._artifacts.compiled_fn
        name = f"submod_{2 * layer}"
        graph = compiled.graph_module
        if isinstance(graph, bytes):
            graph = GraphPickler.loads(graph, FakeTensorMode(shape_env=ShapeEnv()))
        piece = getattr(graph, name)
        output = next(n for n in piece.graph.nodes if n.op == "output").args[0]
        # Verify that output 4 is the residual of layer+1 input RMSNorm, not Q/K
        # or the uninitialized attention output (some have the same width).
        assert len(output) == 5
        residual = output[4]
        assert residual.target is operator.getitem and residual.args[1] == 1
        norm = residual.args[0]
        assert "fused_add_rms_norm" in str(norm.target)
        weight = norm.args[2]
        if "get_data_attr" in str(weight.target):
            weight = weight.args[0]
        assert f"layers_modules_{layer}_modules_input_layernorm" in str(weight)
        submods = compiled.optimized_call.keywords["__vllm_submods__"]
        index = compiled.submod_names.index(name)
        self.original_piece = submods[index]
        assert callable(self.original_piece)
        submods[index] = self.capture_piece
        self.original_prepare = self.runner.prepare_inputs
        self.runner.prepare_inputs = self.prepare
        self.batch = None
        self.rows = []
        self.feature = torch.empty((1, self.model.config.hidden_size),
                                   device=self.runner.device, dtype=torch.bfloat16)
        self.recapturing = True
        self.capture_calls = 0
        # Keep the native FULL decode execution/attention metadata. Disabling
        # graphs changes attention dispatch and is not a valid teacher reference.
        # Recapture only FULL graphs with the additional D2D residual copy; the
        # already-captured PIECEWISE prefill path and compiled kernels stay intact.
        from vllm.config import CUDAGraphMode
        manager = self.runner.cudagraph_manager
        self.original_fullgraph = manager.run_fullgraph
        descriptors = manager._capture_descs
        full = descriptors[CUDAGraphMode.FULL]
        assert len(full) == 1 and full[0].num_tokens == 1
        self.original_graphs = dict(manager.graphs)
        manager.graphs.clear()
        manager._capture_descs = {CUDAGraphMode.FULL: full}
        try:
            self.runner.capture_model()
        finally:
            manager._capture_descs = descriptors
            self.recapturing = False
        assert self.capture_calls >= 2
        manager.run_fullgraph = self.fullgraph
        self.metadata = {"layer": layer, "submodule": name, "output_index": 4,
                         "feature": "native compiled merged residual before next attention",
                         "target": "native compiled normalized final hidden",
                         "execution": "native FULL decode graph recaptured with residual copy",
                         "timing_valid": False}

    def prepare(self, *args, **kwargs):
        self.batch = self.original_prepare(*args, **kwargs)
        assert self.batch.num_reqs == 1
        return self.batch

    def capture_piece(self, *args, **kwargs):
        output = self.original_piece(*args, **kwargs)
        if self.recapturing:
            assert output[4].shape == (1, self.model.config.hidden_size)
            self.feature.copy_(output[4])
            self.capture_calls += 1
        return output

    @torch.inference_mode()
    def fullgraph(self, desc):
        output = self.original_fullgraph(desc)
        if not self.batch.has_prefill:
            assert desc.num_tokens == 1
            positions = self.runner.input_buffers.positions[:1]
            input_ids = self.runner.input_buffers.input_ids[:1]
            self.rows.append({"position": int(positions.item()),
                              "input_token": int(input_ids.item()),
                              "feature": self.feature.cpu(), "target": output.cpu()})
        return output

    def flush(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        if not self.rows:
            raise ValueError("no decode features collected")
        positions = [row["position"] for row in self.rows]
        if positions != list(range(positions[0], positions[0] + len(positions))):
            raise ValueError("flush must contain exactly one contiguous request")
        data = {**self.metadata,
                "positions": torch.tensor(positions),
                "input_tokens": torch.tensor([row["input_token"] for row in self.rows]),
                "feature": torch.cat([row["feature"] for row in self.rows]),
                "target": torch.cat([row["target"] for row in self.rows])}
        torch.save(data, path)
        self.rows.clear()
        return {"path": str(path), "positions": len(positions)}
