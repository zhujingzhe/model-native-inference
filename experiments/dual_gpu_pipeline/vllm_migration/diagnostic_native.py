"""Untimed native compiled/eager comparison on the same confirmed KV history."""

import torch
from vllm.forward_context import get_forward_context, set_forward_context


class NativeDiagnostic:
    def __init__(self, worker):
        self.worker = worker
        self.model = worker.get_model()
        self.original = self.model.forward
        self.rows = []
        self.tensors = []
        self.model.forward = self.forward
        worker.model_runner.cudagraph_manager._graphs_captured = False

    @torch.inference_mode()
    def forward(self, input_ids, positions, **kwargs):
        compiled = self.original(input_ids=input_ids, positions=positions, **kwargs)
        if input_ids.numel() != 1:
            return compiled
        compiled = compiled.clone()
        ctx = get_forward_context()
        with set_forward_context(
            ctx.attn_metadata, self.worker.vllm_config,
            num_tokens=1, slot_mapping=ctx.slot_mapping,
            skip_compiled=True, is_padding=ctx.is_padding,
        ):
            raw = self.original(input_ids=input_ids, positions=positions, **kwargs).clone()
        # Restore all current-slot KV to the compiled target's values.
        committed = self.original(input_ids=input_ids, positions=positions, **kwargs)
        if not torch.equal(compiled, committed):
            raise RuntimeError("repeated native forward differs on identical history")
        outputs = {}
        for name, value in (("native_compiled", compiled), ("native_raw", raw)):
            logits = self.model.compute_logits(value)[0]
            top = logits.float().topk(8)
            outputs[name] = {"argmax": logits.argmax().item(),
                             "top_ids": top.indices.cpu().tolist(),
                             "top_logits": top.values.cpu().tolist()}
        delta = (compiled.float() - raw.float()).abs()
        self.rows.append({"position": positions.item(), "input_token": input_ids.item(),
                          "equal_fraction": compiled.eq(raw).float().mean().item(),
                          "max_abs": delta.max().item(), "mean_abs": delta.mean().item(),
                          "outputs": outputs})
        self.tensors.append({"position": positions.item(),
                             "native_compiled": compiled.cpu(), "native_raw": raw.cpu()})
        return committed
