"""Opt-in, untimed execution/KV diagnostics; never installed by benchmarks."""

from pathlib import Path

import torch


class ReplayMarker:
    def __init__(self, owner, name, graph):
        self.owner, self.name, self.graph = owner, name, graph

    def replay(self):
        if self.owner.trace_active:
            with torch.profiler.record_function(f"migration/{self.name}"):
                self.graph.replay()
        else:
            self.graph.replay()
        if self.name == "probe" and self.owner.mode in ("hit", "reject", "alternate"):
            self.owner.override_proposal()


class ExecutionDiagnostic:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        assert pipeline.graphs_ready and pipeline.pending is None
        self.mode, self.trace_active = "real", False
        self.reference_kv = None
        self.reference_key = None
        self.profiler = None
        for name in ("full", "partial", "resume", "probe", "back"):
            attribute = f"{name}_graph"
            if hasattr(pipeline, attribute):
                setattr(pipeline, attribute, ReplayMarker(self, name, getattr(pipeline, attribute)))

    def configure(self, mode, request_id, input_count, expected_ids):
        assert mode in ("none", "real", "hit", "reject", "alternate")
        assert self.pipeline.pending is None and not self.trace_active
        self.mode, self.request_id = mode, request_id
        self.input_count, self.expected_ids = input_count, expected_ids
        self.pipeline.speculate = mode != "none"
        self.start_stats = dict(self.pipeline.stats)
        self.overrides = []

    def override_proposal(self):
        pipeline = self.pipeline
        # AsyncLLM appends an internal uniqueness suffix to the external ID.
        assert len(pipeline.batch.req_ids) == 1
        internal_id = pipeline.batch.req_ids[0]
        assert (internal_id == self.request_id or
                internal_id.rpartition("-")[0] == self.request_id), (internal_id, self.request_id)
        position = int(pipeline.batch.num_computed_tokens_np[0])
        index = position - self.input_count + 1
        assert 1 <= index < len(self.expected_ids) - 1
        correct = self.mode == "hit" or (self.mode == "alternate" and index % 2 == 1)
        target = self.expected_ids[index]
        proposal = target if correct else (target + 1) % pipeline.model.config.vocab_size
        pipeline.probe_output.fill_(proposal)
        self.overrides.append({"position": position, "expected_accept": correct})

    def confirmed_kv(self):
        pipeline = self.pipeline
        assert pipeline.pending is None
        length = self.input_count + len(self.expected_ids) - 1
        values = []
        for index, layer in enumerate(pipeline.layers):
            metadata = pipeline.front_meta if index < pipeline.split else pipeline.back_meta
            assert int(metadata.seq_lens[0].item()) == length
            blocks = (length + pipeline.block_size - 1) // pipeline.block_size
            ids = metadata.block_table[0, :blocks].long()
            cache = layer.self_attn.attn.kv_cache
            # Pinned FA2 layout: [block, kv_head, block_offset, concatenated K/V].
            assert cache.ndim == 4 and cache.shape[2] == pipeline.block_size
            logical = cache.index_select(0, ids).transpose(1, 2).reshape(
                -1, cache.shape[1], cache.shape[3])[:length]
            values.append(logical.cpu())
        return values

    def check(self, reference=False):
        assert not self.trace_active
        actual = self.confirmed_kv()
        key = self.input_count, tuple(self.expected_ids)
        differences = []
        if reference:
            assert self.mode == "none"
            self.reference_kv, self.reference_key = actual, key
        else:
            assert self.reference_key == key and self.reference_kv is not None
            for index, (left, right) in enumerate(zip(self.reference_kv, actual)):
                if not torch.equal(left, right):
                    differences.append({"layer": index,
                                        "different_elements": int(left.ne(right).sum()),
                                        "max_abs": float((left.float() - right.float()).abs().max())})
        stats = {key: value - self.start_stats[key] for key, value in self.pipeline.stats.items()}
        expected_hits = sum(row["expected_accept"] for row in self.overrides)
        if self.mode in ("hit", "reject", "alternate"):
            assert stats["attempts"] == len(self.overrides)
            assert stats["accepted"] == expected_hits
            assert stats["rejected"] == len(self.overrides) - expected_hits
        return {"timing_valid": False, "mode": self.mode, "stats": stats,
                "confirmed_kv_layers": len(actual), "confirmed_kv_positions": actual[0].shape[0],
                "kv_reference_stored": reference, "kv_exact": not differences,
                "kv_differences": differences, "forced_proposals": len(self.overrides),
                "pending": self.pipeline.pending}

    def profile_start(self):
        assert self.mode == "real" and not self.trace_active and self.profiler is None
        self.profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            experimental_config=torch._C._profiler._ExperimentalConfig(
                enable_cuda_sync_events=True),
        )
        self.profiler.start()
        self.trace_active = True

    def profile_finish(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        self.trace_active = False
        self.profiler.stop()
        self.profiler.export_chrome_trace(str(path))
        self.profiler = None
        return {"path": str(path), "timing_valid": False}
