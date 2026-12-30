"""Two-GPU pipeline with locally captured front/back/probe CUDA Graphs.

The verifier starts before the probe, allowing them to overlap. Optional
speculation checkpoints launch only a prefix until the verifier accepts the
candidate. This implementation retains host acceptance decisions, so it is not
a fully device-driven decoder.
"""

import time

import torch

from dual_gpu_inference import DualGPUInference, sync_devices


class DualGPUGraphInference(DualGPUInference):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.overlap_probe = True
        self._graphs_ready = False
        dtype = self.model.model.embed_tokens.weight.dtype
        width = self.model.model.config["hidden_size"]
        self._front_ids = torch.zeros((1, 1), dtype=torch.long, device=self.draft_device)
        self._front_pos = torch.zeros_like(self._front_ids)
        self._back_hidden = torch.zeros((1, 1, width), dtype=dtype, device=self.verify_device)
        self._back_pos = torch.zeros((1, 1), dtype=torch.long, device=self.verify_device)
        self._probe_hidden = torch.zeros((1, 1, width), dtype=dtype, device=self.draft_device)

        def front():
            return super(DualGPUGraphInference, self)._run_front(self._front_ids, self._front_pos)

        def back():
            return super(DualGPUGraphInference, self)._run_back(self._back_hidden, self._back_pos)

        self._front_graph, self._front_result = self._capture(front, self.draft_device, self.draft_stream)
        self._back_graph, self._back_result = self._capture(back, self.verify_device, self.verify_stream)
        self._probe_graphs = {}
        saved_mode = self.probe_mode
        for mode in ("prob", "margin", "argmax"):
            self.probe_mode = mode

            def probe():
                return super(DualGPUGraphInference, self)._probe(self._probe_hidden)

            self._probe_graphs[mode] = self._capture(probe, self.draft_device, self.draft_stream)
        self.probe_mode = saved_mode
        self._graphs_ready = True
        # Zero preserves the original monolithic speculative front graph.
        self.speculation_checkpoint = 0
        self._speculation_graphs = {}
        self._fused_speculation_graphs = {}
        self._fused_token_ready = {}
        self._fused_tokens = {}
        self._probe_ready = torch.cuda.Event()
        self._decision_stream = torch.cuda.Stream(device=self.draft_device)
        self.profile_speculation = False
        self.speculation_profile = []

    def prepare_fused_checkpoint(self, layer):
        """Capture argmax prediction and B's prefix together, without a host gate."""
        if not 0 < layer < self.split_layer:
            raise ValueError("fused checkpoint must be between 1 and split_layer - 1")
        if layer in self._fused_speculation_graphs:
            return
        token = torch.zeros(1, dtype=torch.long, device=self.draft_device)
        # An external record node is required: the independent decision stream
        # waits on a token produced *inside* this graph, not on the whole prefix.
        ready = torch.cuda.Event(enable_timing=True, external=True)

        def prefix():
            logits = self._draft_logits(self._probe_hidden)
            token.copy_(torch.argmax(logits[:, -1, :], dim=-1))
            ready.record(self.draft_stream)
            hidden = self.model.model.embed_tokens(token.view(1, 1))
            for idx in range(layer):
                hidden = self.model.model.layers[idx](
                    hidden, self._front_pos, self.front_cache, self.front_rotary,
                )
            return hidden

        prefix_graph, prefix_result = self._capture(prefix, self.draft_device, self.draft_stream)

        def suffix():
            hidden = prefix_result
            for idx in range(layer, self.split_layer):
                hidden = self.model.model.layers[idx](
                    hidden, self._front_pos, self.front_cache, self.front_rotary,
                )
            return hidden

        suffix_graph, suffix_result = self._capture(suffix, self.draft_device, self.draft_stream)
        self._fused_speculation_graphs[layer] = (prefix_graph, prefix_result, suffix_graph, suffix_result)
        self._fused_tokens[layer] = token
        self._fused_token_ready[layer] = ready

    def _profile_prefix_start(self):
        if self.profile_speculation:
            self._prefix_start = torch.cuda.Event(enable_timing=True)
            self._prefix_end = torch.cuda.Event(enable_timing=True)
            self._prefix_start.record(self.draft_stream)

    def _profile_prefix_end(self):
        if self.profile_speculation:
            self._prefix_end.record(self.draft_stream)

    def _probe_and_start_speculation(self, front_hidden, position_ids):
        layer = self.speculation_checkpoint
        graph, _, _, _ = self._fused_speculation_graphs[layer]
        self.draft_stream.wait_stream(torch.cuda.current_stream(self.draft_device))
        with torch.cuda.device(self.draft_device), torch.cuda.stream(self.draft_stream):
            self._probe_hidden.copy_(front_hidden)
            self._front_pos.copy_(position_ids)
            self._profile_prefix_start()
            graph.replay()
            self._profile_prefix_end()
        # No caller wait or .item(): B starts directly from GPU argmax.
        return self._fused_tokens[layer], layer

    def prepare_speculation_checkpoint(self, layer):
        """Capture prefix/suffix graphs outside timing; never enqueue both blindly.

        The prefix writes only future KV slots. On a miss the suffix is never
        launched, the prefix is drained, and normal decoding overwrites those
        slots before reading them. Confirmed history is never modified.
        """
        if not 0 < layer < self.split_layer:
            raise ValueError("checkpoint must be between 1 and split_layer - 1")
        if layer in self._speculation_graphs:
            return

        def prefix():
            hidden = self.model.model.embed_tokens(self._front_ids)
            for idx in range(layer):
                hidden = self.model.model.layers[idx](
                    hidden, self._front_pos, self.front_cache, self.front_rotary,
                )
            return hidden

        prefix_graph, prefix_result = self._capture(prefix, self.draft_device, self.draft_stream)

        def suffix():
            hidden = prefix_result
            for idx in range(layer, self.split_layer):
                hidden = self.model.model.layers[idx](
                    hidden, self._front_pos, self.front_cache, self.front_rotary,
                )
            return hidden

        suffix_graph, suffix_result = self._capture(suffix, self.draft_device, self.draft_stream)
        self._speculation_graphs[layer] = (prefix_graph, prefix_result, suffix_graph, suffix_result)

    def _start_speculation(self, input_ids, position_ids):
        layer = self.speculation_checkpoint
        if not layer:
            return super()._start_speculation(input_ids, position_ids)
        prefix_graph, _, _, _ = self._speculation_graphs[layer]
        # Called on draft_stream. Do not put a prefix wait on the independent
        # decision stream: it must observe A's answer before B finishes.
        self._front_ids.copy_(input_ids)
        self._front_pos.copy_(position_ids)
        self._profile_prefix_start()
        prefix_graph.replay()
        self._profile_prefix_end()
        return layer

    def _resolve_speculation(self, pending, true_token, draft_token):
        if not self.speculation_checkpoint:
            return super()._resolve_speculation(pending, true_token, draft_token)
        layer = pending
        if self.profile_speculation:
            decision_start = time.perf_counter()
            prefix_ready = self._prefix_end.query()
        # A is ready, but argmax/fused paths have no confidence.item() barrier.
        # Wait for just their token event, not B's speculative prefix.
        with torch.cuda.device(self.draft_device), torch.cuda.stream(self._decision_stream):
            if self.probe_mode == "fused":
                self._decision_stream.wait_event(self._fused_token_ready[layer])
            elif self.probe_mode == "argmax":
                self._decision_stream.wait_event(self._probe_ready)
            hit = true_token.to(self.draft_device, non_blocking=True).eq(draft_token).item()
        if self.profile_speculation:
            decision_ms = (time.perf_counter() - decision_start) * 1000
        hidden = None
        if hit:
            graphs = self._fused_speculation_graphs if self.probe_mode == "fused" else self._speculation_graphs
            _, _, suffix_graph, suffix_result = graphs[layer]
            with torch.cuda.device(self.draft_device), torch.cuda.stream(self.draft_stream):
                if self.profile_speculation:
                    suffix_start = torch.cuda.Event(enable_timing=True)
                    suffix_start.record(self.draft_stream)
                suffix_graph.replay()
                hidden = suffix_result.clone()
        # Finish at most the submitted prefix on a miss. This protects KV and
        # graph input buffers from racing with the next corrected front pass.
        if self.profile_speculation:
            drain_start = time.perf_counter()
        self.draft_stream.synchronize()
        if self.profile_speculation:
            drain_ms = (time.perf_counter() - drain_start) * 1000
            prefix_start = (self._fused_token_ready[layer] if self.probe_mode == "fused"
                            else self._prefix_start)
            self.speculation_profile.append({
                "hit": hit, "checkpoint": layer,
                "prefix_ready_at_verifier_host_return": prefix_ready,
                "prefix_gpu_ms": prefix_start.elapsed_time(self._prefix_end),
                "decision_host_ms": decision_ms,
                "prefix_to_suffix_gap_gpu_ms": self._prefix_end.elapsed_time(suffix_start) if hit else None,
                "miss_drain_host_ms": drain_ms if not hit else None,
            })
        return hidden, hit, self.split_layer if hit else layer

    @staticmethod
    def _capture(fn, device, stream):
        with torch.cuda.device(device), torch.inference_mode():
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = fn()
            stream.synchronize()
            return graph, output

    def _run_front(self, input_ids, position_ids):
        if not self._graphs_ready or input_ids.shape[1] != 1:
            return super()._run_front(input_ids, position_ids)
        caller = torch.cuda.current_stream(self.draft_device)
        self.draft_stream.wait_stream(caller)
        with torch.cuda.device(self.draft_device), torch.cuda.stream(self.draft_stream):
            self._front_ids.copy_(input_ids)
            self._front_pos.copy_(position_ids)
            self._front_graph.replay()
            # The next speculative replay must not overwrite hidden currently
            # being transferred to the verifier on the other GPU.
            result = self._front_result.clone()
        caller.wait_stream(self.draft_stream)
        return result

    def _run_back(self, front_hidden, position_ids):
        if not self._graphs_ready or front_hidden.shape[1] != 1:
            return super()._run_back(front_hidden, position_ids)
        caller = torch.cuda.current_stream(self.verify_device)
        self.verify_stream.wait_stream(caller)
        with torch.cuda.device(self.verify_device), torch.cuda.stream(self.verify_stream):
            self._back_hidden.copy_(front_hidden, non_blocking=True)
            self._back_pos.copy_(position_ids)
            self._back_graph.replay()
            result = self._back_result
        caller.wait_stream(self.verify_stream)
        return result

    def _probe(self, front_hidden):
        if not self._graphs_ready:
            return super()._probe(front_hidden)
        caller = torch.cuda.current_stream(self.draft_device)
        self.draft_stream.wait_stream(caller)
        with torch.cuda.device(self.draft_device), torch.cuda.stream(self.draft_stream):
            self._probe_hidden.copy_(front_hidden)
            graph, result = self._probe_graphs[self.probe_mode]
            graph.replay()
            if self.probe_mode == "argmax":
                self._probe_ready.record(self.draft_stream)
        caller.wait_stream(self.draft_stream)
        return result

    def stage_timings(self, input_ids, repeats=12):
        """Isolated stage GPU times and synchronized pair wall time (ms).

        Diagnostic only: these repeats are NOT valid generated tokens and are
        outside the reported generation timings. Events enclose the actual
        front/back dispatch, including clone and P2P copy respectively.
        """
        import statistics
        import time

        with torch.inference_mode():
            token = self._prefill(input_ids.to(self.draft_device))
            token = token.to(self.draft_device).view(1, 1)
            pos = torch.tensor([[input_ids.shape[1]]], device=self.draft_device)
            pos_back = pos.to(self.verify_device)
            hidden = self._run_front(token, pos)
            sync_devices(self.draft_device, self.verify_device)

            def measure(fn, device, stream):
                values = []
                for _ in range(repeats):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.device(device), torch.cuda.stream(stream):
                        start.record()
                        fn()
                        end.record()
                    end.synchronize()
                    values.append(start.elapsed_time(end))
                return statistics.median(values)

            front_ms = measure(lambda: self._run_front(token, pos), self.draft_device, self.draft_stream)
            back_ms = measure(lambda: self._run_back(hidden, pos_back), self.verify_device, self.verify_stream)
            self.probe_mode = "prob"
            probe_ms = measure(lambda: self._probe(hidden), self.draft_device, self.draft_stream)
            copy_target = torch.empty_like(hidden, device=self.verify_device)
            copy_ms = measure(lambda: copy_target.copy_(hidden, non_blocking=True), self.verify_device, self.verify_stream)
            pairs = []
            for _ in range(repeats):
                sync_devices(self.draft_device, self.verify_device)
                start = time.perf_counter()
                with torch.cuda.stream(self.verify_stream):
                    self._run_back(hidden, pos_back)
                with torch.cuda.stream(self.draft_stream):
                    self._run_front(token, pos)
                sync_devices(self.draft_device, self.verify_device)
                pairs.append((time.perf_counter() - start) * 1000)
            return {"front_ms": front_ms, "back_ms": back_ms, "probe_ms": probe_ms, "hidden_p2p_ms": copy_ms, "pair_wall_ms": statistics.median(pairs)}
