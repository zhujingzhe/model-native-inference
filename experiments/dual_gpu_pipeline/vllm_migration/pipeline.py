"""Experimental two-device execution inside vLLM's native V2 runner.

Narrow pilot: Qwen3, TP=1, one request, BF16, FlashAttention on SM80.
The native scheduler, block tables, model layers, logits and sampler remain in use.
Only model forward and outer graph dispatch are replaced. Each decode stage has
its own CUDA graph. This is not a generic vLLM plugin or an upstream contribution.
"""

import copy
import inspect
from dataclasses import fields, replace

import torch

from vllm.forward_context import get_forward_context, set_forward_context
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata


def copy_metadata(source, device, *, decode=False, max_model_len=None):
    values = {
        field.name: getattr(source, field.name).to(device, copy=True)
        for field in fields(source)
        if isinstance(getattr(source, field.name), torch.Tensor)
    }
    if decode:
        values["max_seq_len"] = max_model_len
    return replace(source, **values)


def update_metadata(destination, source):
    for field in fields(source):
        value = getattr(source, field.name)
        if isinstance(value, torch.Tensor):
            target = getattr(destination, field.name)
            if target.shape != value.shape:
                raise ValueError(f"decode metadata shape changed: {field.name}")
            target.copy_(value, non_blocking=True)


class NativePipeline:
    def __init__(self, worker, split_layer, checkpoint, speculate, predictor,
                 compile_stages=False):
        self.worker = worker
        self.runner = worker.model_runner
        self.model = worker.get_model()
        self.config = worker.vllm_config
        assert type(self.runner).__module__ == "vllm.v1.worker.gpu.model_runner"
        assert type(self.model).__name__ == "Qwen3ForCausalLM"
        assert self.config.parallel_config.tensor_parallel_size == 1
        assert self.config.parallel_config.pipeline_parallel_size == 1
        assert self.config.scheduler_config.max_num_seqs == 1
        assert self.config.speculative_config is None
        assert self.config.quant_config is None
        assert torch.cuda.device_count() >= 2
        assert torch.cuda.get_device_capability(0) == (8, 0)
        assert torch.cuda.get_device_capability(1) == (8, 0)
        assert not self.config.cache_config.enable_prefix_caching
        self.back_device, self.front_device = torch.device("cuda:0"), torch.device("cuda:1")
        assert worker.device == self.back_device
        self.layers = self.model.model.layers
        assert 0 < split_layer < len(self.layers)
        assert 0 <= checkpoint <= split_layer
        assert all(type(x.self_attn.attn.impl).__name__ == "FlashAttentionImpl"
                   for x in self.layers)
        self.split = split_layer
        self.checkpoint = checkpoint or split_layer
        self.speculate = speculate
        self.compile_stages = compile_stages
        self.max_model_len = self.config.model_config.max_model_len
        self.block_size = self.config.cache_config.block_size
        self.front_names = [x.self_attn.attn.layer_name for x in self.layers[:self.split]]
        self.back_names = [x.self_attn.attn.layer_name for x in self.layers[self.split:]]
        self.pending = None
        self.graphs_ready = False
        self.batch = None
        self.diagnostic_rows = None
        self.diagnostic_tensors = None
        self.stats = {"decode_steps": 0, "attempts": 0, "accepted": 0,
                      "rejected": 0, "block_boundary_skips": 0,
                      "cancelled_unsubmitted_layers": 0, "prefills": 0}
        torch.cuda.synchronize(0)
        # RoPE modules are cached/shared across layers. Do not move the back
        # layers' shared instance along with the front layers.
        front_rope = copy.deepcopy(self.layers[0].self_attn.rotary_emb)
        for layer in self.layers[:self.split]:
            layer.self_attn.rotary_emb = front_rope
            layer.to(self.front_device)
            attn = layer.self_attn.attn
            attn.kv_cache = attn.kv_cache.to(self.front_device)
        if compile_stages:
            # Native FX pieces span the layer boundary: output projection/MLP,
            # then the next layer's norm/QKV/RoPE. Cut before opaque attention
            # so we do not introduce a new residual materialization boundary.
            boundary = self.layers[self.split]
            boundary.input_layernorm.to(self.front_device)
            for module in (boundary.self_attn.qkv_proj, boundary.self_attn.q_norm,
                           boundary.self_attn.k_norm):
                module.to(self.front_device)
            boundary.self_attn.rotary_emb = front_rope
        self.model.model.embed_tokens.to(self.front_device)
        self.probe_norm = copy.deepcopy(self.model.model.norm).to(self.front_device)
        self.probe_weight = self.model.lm_head.weight.detach().to(self.front_device)
        self.adapter = torch.nn.Identity()
        if predictor:
            from early_predictor import load_predictor

            self.adapter = load_predictor(
                predictor, split_layer, self.model.config.hidden_size,
                self.front_device, self.probe_weight.dtype,
            )
        self.predictor = predictor or "untrained_logit_lens"
        self.proposal_cpu = torch.empty(1, dtype=torch.int64, pin_memory=True)
        self.proposal_ready = torch.cuda.Event()
        self.front_stream = torch.cuda.Stream(device=self.front_device)
        self.front_fn = self._compute_front
        self.resume_fn = self._compute_resume
        self.back_fn = self._compute_back
        self.probe_fn = self._probe
        if compile_stages:
            from vllm.compilation.backends import VllmBackend
            # Native cache entries are addressed by partition index and range.
            # Our functions are outside the native model's traced source set;
            # include them so editing the extension cannot reuse stale kernels.
            self.config.compilation_config.traced_files.add(__file__)
            adapter_source = inspect.getsourcefile(type(self.adapter))
            if adapter_source:
                self.config.compilation_config.traced_files.add(adapter_source)
            self._prepare_compiled_stages()
            proposal_kind = f"{type(self.adapter).__name__}_r{getattr(self.adapter, 'rank', 0)}"
            self.probe_fn = torch.compile(
                self.probe_fn, fullgraph=True,
                backend=VllmBackend(self.config, prefix=f"migration_probe_{proposal_kind}_k{self.split}"),
            )
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        self._install()

    def _prepare_compiled_stages(self):
        """Match native backed-dynamic AOT capture, including its profile shape.

        AOT capture traces fake tensors; it does not run a dummy attention or
        write KV. The unguarded callable is restricted to the same fixed model,
        dtypes and contiguous layouts as this batch-one pilot, like native vLLM.
        Each stopping point has its own callable (stop is not a dynamic input).
        """
        from vllm.compilation.backends import VllmBackend

        def compile_one(fn, args, name, device):
            signatures = [(value.dtype, value.device, value.shape[1:]) for value in args]
            for value in args:
                torch._dynamo.mark_dynamic(value, 0)
            with torch.cuda.device(device), set_forward_context(
                None, self.config, num_tokens=self.max_model_len, slot_mapping={},
            ), torch._dynamo.config.patch(enable_aot_compile=True):
                compiled = torch.compile(
                    fn, fullgraph=True, dynamic=False,
                    backend=VllmBackend(
                        self.config, prefix=f"migration_attention_boundary_{name}_k{self.split}_c{self.checkpoint}",
                    ),
                    options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
                ).aot_compile((args, {}))
            compiled.disable_guard_check()
            def checked(*values):
                # Native vLLM owns stable buffers; this extension additionally
                # crosses devices. Enforce the AOT contract before dropping
                # Dynamo's shape>=2 guard to support one-token decode.
                if len(values) != len(signatures):
                    raise ValueError("compiled stage input count differs")
                size = values[0].shape[0]
                for value, (dtype, expected_device, tail) in zip(values, signatures):
                    if (value.dtype != dtype or value.device != expected_device or
                        value.shape[1:] != tail or value.shape[0] != size or
                        not value.is_contiguous() or not 1 <= size <= self.max_model_len):
                        raise ValueError("compiled stage input violates native buffer contract")
                return compiled(*values)
            return checked

        size, width = self.max_model_len, self.model.config.hidden_size
        dtype = self.model.lm_head.weight.dtype
        with torch.cuda.device(self.front_device):
            ids = torch.zeros(size, device=self.front_device,
                              dtype=self.runner.input_buffers.input_ids.dtype)
            pos = torch.zeros(size, device=self.front_device,
                              dtype=self.runner.input_buffers.positions.dtype)
            hidden = torch.zeros(size, width, device=self.front_device, dtype=dtype)
            residual = torch.zeros_like(hidden)
            front_calls = {}
            for stop in sorted({self.split, self.checkpoint}):
                def make_front(end):
                    def front(input_ids, positions):
                        return self._compute_front(input_ids, positions, end)
                    return front
                front_calls[stop] = compile_one(
                    make_front(stop), (ids, pos), f"front{stop}", self.front_device,
                )
            self.front_fn = lambda input_ids, positions, stop: front_calls[stop](input_ids, positions)
            if self.checkpoint < self.split:
                attention = self.layers[self.checkpoint].self_attn
                packed_width = attention.q_size + 2 * attention.kv_size
                hidden = torch.zeros(size, packed_width, device=self.front_device, dtype=dtype)
                def resume(h, r, p):
                    return self._compute_resume(h, r, p)
                self.resume_fn = compile_one(
                    resume, (hidden, residual, pos), "resume", self.front_device,
                )
        with torch.cuda.device(self.back_device):
            attention = self.layers[self.split].self_attn
            packed_width = attention.q_size + 2 * attention.kv_size
            hidden = torch.zeros(size, packed_width, device=self.back_device, dtype=dtype)
            residual = torch.zeros(size, width, device=self.back_device, dtype=dtype)
            pos = torch.zeros(size, device=self.back_device,
                              dtype=self.runner.input_buffers.positions.dtype)
            def back(h, r, p):
                return self._compute_back(h, r, p)
            self.back_fn = compile_one(back, (hidden, residual, pos), "back", self.back_device)

    def _install(self):
        original_prepare = self.runner.prepare_inputs
        original_execute = self.runner.execute_model

        def prepare(*args, **kwargs):
            result = original_prepare(*args, **kwargs)
            if result.num_reqs != 1:
                raise ValueError("native pipeline pilot only supports one request")
            self.batch = result
            return result

        def execute(scheduler_output, *args, **kwargs):
            # Fence auxiliary writes before native cache blocks can be reused.
            removed = set(scheduler_output.finished_req_ids)
            removed.update(scheduler_output.preempted_req_ids or ())
            if self.pending and self.pending[0] in removed:
                self.drain()
            return original_execute(scheduler_output, *args, **kwargs)

        self.runner.prepare_inputs = prepare
        self.runner.execute_model = execute
        self.model.forward = self.forward
        # Native V0 is untouched in its own engine. V1/V2 bypass ONLY the outer
        # full-model graph and use the same stage graphs below instead.
        self.runner.cudagraph_manager._graphs_captured = False

    def drain(self):
        self.front_stream.synchronize()
        self.pending = None

    def _context(self, metadata, names):
        return set_forward_context(
            {name: metadata for name in names}, self.config,
            num_tokens=metadata.num_actual_tokens,
            slot_mapping={name: metadata.slot_mapping for name in names},
            skip_compiled=True,
        )

    def _front(self, stop):
        with self._context(self.front_meta, self.front_names):
            return self.front_fn(self.front_ids, self.front_pos, stop)

    def _compute_front(self, input_ids, positions, stop):
        hidden = self.model.model.embed_tokens(input_ids)
        residual = None
        for layer in self.layers[:stop]:
            hidden, residual = layer(positions, hidden, residual)
        if self.compile_stages:
            return self._pack_attention_boundary(hidden, residual, positions, stop)
        return hidden, residual

    def _pack_attention_boundary(self, hidden, residual, positions, boundary):
        layer = self.layers[boundary]
        hidden, residual = layer.input_layernorm(hidden, residual)
        attention = layer.self_attn
        qkv, _ = attention.qkv_proj(hidden)
        q, k, v = qkv.split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
        q = attention.q_norm(q.view(*q.shape[:-1], -1, attention.head_dim)).view(q.shape)
        k = attention.k_norm(k.view(*k.shape[:-1], -1, attention.head_dim)).view(k.shape)
        q, k = attention.rotary_emb(positions, q, k)
        return torch.cat((q, k, v), dim=-1), residual

    def _resume(self):
        with self._context(self.front_meta, self.front_names):
            return self.resume_fn(self.resume_hidden, self.resume_residual, self.front_pos)

    def _compute_resume(self, hidden, residual, positions):
        start = self.checkpoint
        if self.compile_stages:
            hidden, residual = self._unpack_attention_boundary(hidden, residual, start)
            start += 1
        for layer in self.layers[start:self.split]:
            hidden, residual = layer(positions, hidden, residual)
        if self.compile_stages:
            return self._pack_attention_boundary(hidden, residual, positions, self.split)
        return hidden, residual

    def _unpack_attention_boundary(self, hidden, residual, boundary):
        layer = self.layers[boundary]
        attention = layer.self_attn
        q, k, v = hidden.split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
        hidden = attention.attn(q, k, v)
        hidden, _ = attention.o_proj(hidden)
        hidden, residual = layer.post_attention_layernorm(hidden, residual)
        hidden = layer.mlp(hidden)
        return hidden, residual

    def _back(self):
        with self._context(self.back_meta, self.back_names):
            return self.back_fn(self.back_hidden, self.back_residual, self.back_pos)

    def _compute_back(self, hidden, residual, positions):
        start = self.split
        if self.compile_stages:
            hidden, residual = self._unpack_attention_boundary(hidden, residual, start)
            start += 1
        for layer in self.layers[start:]:
            hidden, residual = layer(positions, hidden, residual)
        hidden, _ = self.model.model.norm(hidden, residual)
        return hidden

    def _call_probe(self):
        return self.probe_fn()

    def _probe(self):
        # The transform is proposal-only. Reusable target H and residual remain
        # separate, preserving native fused-add/RMSNorm rounding and KV values.
        feature = (self.probe_residual if self.compile_stages else
                   self.probe_hidden + self.probe_residual)
        normalized = self.probe_norm(self.adapter(feature))
        logits = torch.nn.functional.linear(normalized, self.probe_weight)
        return logits[:, :self.model.config.vocab_size].argmax(dim=-1)

    @staticmethod
    def _capture(fn, device, stream):
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.device(device), torch.cuda.stream(stream):
            for _ in range(2):
                fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = fn()
        stream.synchronize()
        return graph, output

    def _prepare_graphs(self, metadata, input_ids, positions):
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        hidden_size = self.model.config.hidden_size
        dtype = self.model.lm_head.weight.dtype
        with torch.cuda.device(self.front_device), torch.cuda.stream(self.front_stream):
            self.front_meta = copy_metadata(
                metadata, self.front_device, decode=True,
                max_model_len=self.max_model_len,
            )
            self.front_ids = input_ids.to(self.front_device, copy=True)
            self.front_pos = positions.to(self.front_device, copy=True)
            self.probe_hidden = torch.zeros(1, hidden_size, dtype=dtype, device=self.front_device)
            self.probe_residual = torch.zeros_like(self.probe_hidden)
            attention = self.layers[self.checkpoint].self_attn
            resume_width = (attention.q_size + 2 * attention.kv_size
                            if self.compile_stages else hidden_size)
            self.resume_hidden = torch.zeros(1, resume_width, dtype=dtype, device=self.front_device)
            self.resume_residual = torch.zeros_like(self.probe_hidden)
        self.full_graph, self.full_output = self._capture(
            lambda: self._front(self.split), self.front_device, self.front_stream,
        )
        if self.checkpoint < self.split:
            self.partial_graph, self.partial_output = self._capture(
                lambda: self._front(self.checkpoint), self.front_device, self.front_stream,
            )
            self.resume_graph, self.resume_output = self._capture(
                self._resume, self.front_device, self.front_stream,
            )
        self.probe_graph, self.probe_output = self._capture(
            self._call_probe, self.front_device, self.front_stream,
        )
        with torch.cuda.device(self.back_device):
            self.back_meta = copy_metadata(
                metadata, self.back_device, decode=True,
                max_model_len=self.max_model_len,
            )
            self.back_pos = positions.clone()
            attention = self.layers[self.split].self_attn
            back_width = (attention.q_size + 2 * attention.kv_size
                          if self.compile_stages else hidden_size)
            self.back_hidden = torch.zeros(1, back_width, dtype=dtype, device=self.back_device)
            self.back_residual = torch.zeros(1, hidden_size, dtype=dtype, device=self.back_device)
            capture_stream = torch.cuda.Stream(device=self.back_device)
        self.back_graph, self.back_output = self._capture(
            self._back, self.back_device, capture_stream,
        )
        self.graphs_ready = True

    def _prefill(self, input_ids, positions, metadata):
        self.drain()
        self.stats["prefills"] += 1
        with torch.cuda.device(self.front_device), torch.cuda.stream(self.front_stream):
            front_meta = copy_metadata(metadata, self.front_device)
            front_ids = input_ids.to(self.front_device)
            front_pos = positions.to(self.front_device)
            with self._context(front_meta, self.front_names):
                hidden, residual = self.front_fn(front_ids, front_pos, self.split)
        with torch.cuda.device(self.back_device):
            torch.cuda.current_stream().wait_stream(self.front_stream)
            hidden = hidden.to(self.back_device)
            residual = residual.to(self.back_device)
            back_pos = positions.clone()
            with self._context(metadata, self.back_names):
                hidden = self.back_fn(hidden, residual, back_pos)
        return hidden

    @staticmethod
    def _difference(reference, value):
        delta = reference.float() - value.float()
        return {"max_abs": delta.abs().max().item(),
                "mean_abs": delta.abs().mean().item(),
                "equal_fraction": reference.eq(value).float().mean().item()}

    def _diagnose_decode(self, input_ids, positions, metadata):
        """Compare execution paths on identical confirmed KV; commit only raw KV.

        This is intentionally synchronized and must not be used for timing.
        Each trial overwrites only the current slot. The last front/back trial
        is the raw path, so later positions never inherit candidate KV errors.
        """
        assert not self.speculate and self.compile_stages
        with torch.cuda.device(self.front_device), torch.cuda.stream(self.front_stream):
            update_metadata(self.front_meta, metadata)
            self.front_ids.copy_(input_ids, non_blocking=True)
            self.front_pos.copy_(positions, non_blocking=True)
            self.full_graph.replay()
            compiled_front = tuple(x.clone() for x in self.full_output)
            with self._context(self.front_meta, self.front_names):
                raw_front = self._compute_front(self.front_ids, self.front_pos, self.split)
            raw_front = tuple(x.clone() for x in raw_front)
        self.front_stream.synchronize()

        with torch.cuda.device(self.back_device):
            update_metadata(self.back_meta, metadata)
            self.back_pos.copy_(positions)
            raw_front_back = tuple(x.to(self.back_device) for x in raw_front)
            compiled_front_back = tuple(x.to(self.back_device) for x in compiled_front)
            outputs = {}
            for name, front in (("compiled_front_compiled_back", compiled_front_back),
                                ("raw_front_compiled_back", raw_front_back)):
                self.back_hidden.copy_(front[0])
                self.back_residual.copy_(front[1])
                self.back_graph.replay()
                outputs[name] = self.back_output.clone()
            with self._context(self.back_meta, self.back_names):
                outputs["compiled_front_raw_back"] = self._compute_back(
                    compiled_front_back[0].clone(), compiled_front_back[1].clone(),
                    self.back_pos,
                )
                outputs["raw_front_raw_back"] = self._compute_back(
                    raw_front_back[0].clone(), raw_front_back[1].clone(), self.back_pos,
                )
            raw = outputs["raw_front_raw_back"]
            row = {"request": self.batch.req_ids[0], "position": int(positions.item()),
                   "input_token": int(input_ids.item()),
                   "front_hidden": self._difference(raw_front_back[0], compiled_front_back[0]),
                   "front_residual": self._difference(raw_front_back[1], compiled_front_back[1]),
                   "outputs": {}}
            for name, value in outputs.items():
                logits = self.model.compute_logits(value)
                top = logits[0].float().topk(8)
                row["outputs"][name] = {
                    **self._difference(raw, value),
                    "argmax": int(logits[0].argmax().item()),
                    "top_ids": top.indices.cpu().tolist(),
                    "top_logits": top.values.cpu().tolist(),
                }
            self.diagnostic_rows.append(row)
            self.diagnostic_tensors.append({
                "request": row["request"], "position": row["position"],
                "raw_front": tuple(x.cpu() for x in raw_front_back),
                "compiled_front": tuple(x.cpu() for x in compiled_front_back),
                **{name: value.cpu() for name, value in outputs.items()},
            })
        return raw

    @torch.inference_mode()
    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None, **kwargs):
        assert inputs_embeds is None and intermediate_tensors is None
        assert self.batch is not None
        metadata = next(iter(get_forward_context().attn_metadata.values()))
        assert isinstance(metadata, FlashAttentionMetadata)
        assert not metadata.use_cascade and metadata.scheduler_metadata is None
        if input_ids.numel() != 1 or self.batch.has_prefill:
            return self._prefill(input_ids, positions, metadata)
        if not self.graphs_ready:
            self._prepare_graphs(metadata, input_ids, positions)
        req_id = self.batch.req_ids[0]
        position = int(self.batch.num_computed_tokens_np[0])
        request_index = int(self.batch.idx_mapping_np[0])
        max_seq_len = int(self.runner.req_states.max_seq_len[request_index])
        self.stats["decode_steps"] += 1
        if self.diagnostic_rows is not None:
            return self._diagnose_decode(input_ids, positions, metadata)
        hit = False
        if self.pending is not None:
            pending_req, pending_pos = self.pending
            if (pending_req, pending_pos) == (req_id, position):
                actual_token = int(input_ids.item())
                self.proposal_ready.synchronize()  # Only proposal, not draft layers.
                hit = actual_token == int(self.proposal_cpu[0])
                self.stats["accepted" if hit else "rejected"] += 1
                if not hit:
                    self.stats["cancelled_unsubmitted_layers"] += self.split - self.checkpoint
            else:
                self.drain()
        self.pending = None
        with torch.cuda.device(self.front_device), torch.cuda.stream(self.front_stream):
            if hit:
                if self.checkpoint < self.split:
                    self.resume_hidden.copy_(self.partial_output[0])
                    self.resume_residual.copy_(self.partial_output[1])
                    self.resume_graph.replay()
                    front_output = self.resume_output
                else:
                    front_output = self.full_output
            else:
                update_metadata(self.front_meta, metadata)
                self.front_ids.copy_(input_ids, non_blocking=True)
                self.front_pos.copy_(positions, non_blocking=True)
                self.full_graph.replay()
                front_output = self.full_output
            # Retain predictor features before another front graph overwrites H/R.
            if not self.compile_stages:
                self.probe_hidden.copy_(front_output[0])
            self.probe_residual.copy_(front_output[1])

        with torch.cuda.device(self.back_device):
            back_stream = torch.cuda.current_stream()
            back_stream.wait_stream(self.front_stream)
            update_metadata(self.back_meta, metadata)
            self.back_pos.copy_(positions)
            self.back_hidden.copy_(front_output[0], non_blocking=True)
            self.back_residual.copy_(front_output[1], non_blocking=True)
            copies_done = torch.cuda.Event()
            copies_done.record(back_stream)
            self.back_graph.replay()

        more_output = position + 2 < max_seq_len
        same_block = (position + 1) % self.block_size != 0
        if self.speculate and more_output and same_block:
            with torch.cuda.device(self.front_device), torch.cuda.stream(self.front_stream):
                self.front_stream.wait_event(copies_done)
                self.probe_graph.replay()
                self.proposal_cpu.copy_(self.probe_output, non_blocking=True)
                self.proposal_ready.record(self.front_stream)
                self.front_ids.copy_(self.probe_output)
                self.front_pos.add_(1)
                self.front_meta.seq_lens.add_(1)
                self.front_meta.slot_mapping.add_(1)
                if self.checkpoint < self.split:
                    self.partial_graph.replay()
                else:
                    self.full_graph.replay()
            self.pending = (req_id, position + 1)
            self.stats["attempts"] += 1
        elif self.speculate and more_output and not same_block:
            self.stats["block_boundary_skips"] += 1
        return self.back_output

    def describe(self):
        return {"split_layer": self.split, "checkpoint": self.checkpoint,
                "speculate": self.speculate, "predictor": self.predictor,
                "stats": dict(self.stats), "stage_graphs_ready": self.graphs_ready,
                "compile_stages": self.compile_stages,
                "stage_compiler": "VllmBackend_backed_AOT_attention_boundary" if self.compile_stages else None,
                "boundary": (f"before attention of layer {self.split + 1}; its norm/QKV/RoPE on front GPU"
                             if self.compile_stages else f"after layer {self.split}"),
                "checkpoint_boundary": (f"before attention of layer {self.checkpoint + 1}"
                                        if self.compile_stages else f"after layer {self.checkpoint}"),
                "cancelled_layer_counter_unit": ("unsubmitted attention/MLP bodies; boundary norm/QKV already executed"
                                                 if self.compile_stages else "unsubmitted complete layers"),
                "prefill_compiled": self.compile_stages,
                "front_device": str(self.front_device),
                "back_device": str(self.back_device), "pending": self.pending,
                "integration": "native V2 runner; native Qwen3 layers and paged KV; outer graph replaced with stage graphs"}
