"""Observations and explicit opt-in installation of the experimental pipeline."""


class MigrationWorkerExtension:
    def migration_execution_start(self):
        from vllm_migration.execution_diagnostic import ExecutionDiagnostic

        assert not hasattr(self, "execution_diagnostic")
        self.execution_diagnostic = ExecutionDiagnostic(self.migration_pipeline)
        return {"timing_valid": False}

    def migration_execution_configure(self, **kwargs):
        self.execution_diagnostic.configure(**kwargs)

    def migration_execution_check(self, reference=False):
        return self.execution_diagnostic.check(reference)

    def migration_profile_start(self):
        self.execution_diagnostic.profile_start()

    def migration_profile_finish(self, path):
        return self.execution_diagnostic.profile_finish(path)

    def migration_features_start(self, layer=18):
        from vllm_migration.native_features import NativeFeatureCollector

        if hasattr(self, "native_features"):
            raise RuntimeError("feature collector already installed")
        self.native_features = NativeFeatureCollector(self, layer)
        return self.native_features.metadata

    def migration_features_flush(self, path):
        return self.native_features.flush(path)

    def migration_native_diagnostic_start(self):
        from vllm_migration.diagnostic_native import NativeDiagnostic

        self.native_diagnostic = NativeDiagnostic(self)
        compiled = self.get_model().model.aot_compiled_fn._artifacts.compiled_fn
        return {"timing_valid": False, "committed_path": "native_compiled",
                "compiled_type": str(type(compiled)), "compiled_fields": list(vars(compiled)),
                "optimized_type": str(type(compiled.optimized_call))}

    def migration_native_diagnostic_finish(self, tensor_path):
        from pathlib import Path
        import torch

        path = Path(tensor_path)
        if path.exists():
            raise FileExistsError(path)
        torch.save(self.native_diagnostic.tensors, path)
        return self.native_diagnostic.rows

    def migration_diagnostic_start(self):
        pipeline = self.migration_pipeline
        if pipeline.speculate or not pipeline.compile_stages:
            raise ValueError("diagnostics require compiled stages without speculation")
        pipeline.diagnostic_rows, pipeline.diagnostic_tensors = [], []
        return {"timing_valid": False, "committed_path": "raw"}

    def migration_diagnostic_finish(self, tensor_path):
        from pathlib import Path
        import torch

        path = Path(tensor_path)
        if path.exists():
            raise FileExistsError(path)
        pipeline = self.migration_pipeline
        torch.save(pipeline.diagnostic_tensors, path)
        rows = pipeline.diagnostic_rows
        pipeline.diagnostic_rows = pipeline.diagnostic_tensors = None
        return rows

    def migration_install(self, split_layer=18, checkpoint=0, speculate=False,
                          predictor=None, compile_stages=False):
        import torch
        from vllm_migration.pipeline import NativePipeline

        if hasattr(self, "migration_pipeline"):
            raise RuntimeError("pipeline already installed")
        with torch.inference_mode():
            self.migration_pipeline = NativePipeline(
                self, split_layer, checkpoint, speculate, predictor, compile_stages,
            )
        return self.migration_pipeline.describe()

    def migration_describe(self):
        import torch

        model = self.get_model()
        runner = self.model_runner
        layers = model.model.layers
        return {
            "worker": type(self).__module__ + "." + type(self).__name__,
            "runner": type(runner).__module__ + "." + type(runner).__name__,
            "model": type(model).__module__ + "." + type(model).__name__,
            "device": str(self.device),
            "native_layer_count": len(layers),
            "attention_backends": sorted({
                type(layer.self_attn.attn.impl).__name__
                for layer in layers if hasattr(layer, "self_attn")
            }),
            "flash_attention_versions": sorted({
                layer.self_attn.attn.impl.vllm_flash_attn_version
                for layer in layers if hasattr(layer, "self_attn")
                and hasattr(layer.self_attn.attn.impl, "vllm_flash_attn_version")
            }),
            "kv_caches": [
                {"layer": index, "shape": list(layer.self_attn.attn.kv_cache.shape),
                 "device": str(layer.self_attn.attn.kv_cache.device)}
                for index, layer in enumerate(layers) if hasattr(layer, "self_attn")
            ],
            "compilation_config": str(self.vllm_config.compilation_config),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "pipeline": (self.migration_pipeline.describe()
                         if hasattr(self, "migration_pipeline") else None),
        }
