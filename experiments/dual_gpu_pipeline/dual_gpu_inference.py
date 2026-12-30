import copy
import os
import time

import torch
from transformers import AutoTokenizer

from clean_cache import StaticKVCache
from clean_loader import load_hf_weights
from clean_model import CleanQwen3ForCausalLM


MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
PROMPT = "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。"


def build_config():
    return {
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
    }


def sync_devices(*devices):
    for device in devices:
        torch.cuda.synchronize(torch.device(device))


def build_cache(model, device, max_seq_len):
    return StaticKVCache(
        max_batch_size=1,
        max_seq_len=max_seq_len,
        n_layers=model.model.config["num_hidden_layers"],
        n_kv_heads=model.model.config["num_key_value_heads"],
        head_dim=model.model.config["head_dim"],
        dtype=model.model.embed_tokens.weight.dtype,
        device=device,
    )


def normal_greedy_generate(model, tokenizer, prompt, max_new_tokens, device, max_seq_len):
    cache = build_cache(model, device, max_seq_len)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

    sync_devices(device)
    start = time.perf_counter()

    generated_ids = []
    with torch.inference_mode():
        logits = model(input_ids, position_ids, cache)
        curr_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
        generated_ids.append(curr_token_id)

        for step in range(max_new_tokens - 1):
            curr_input = torch.tensor([[curr_token_id]], device=device)
            curr_pos = torch.tensor([[seq_len + step]], device=device)
            logits = model(curr_input, curr_pos, cache)
            curr_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
            generated_ids.append(curr_token_id)

    sync_devices(device)
    elapsed = time.perf_counter() - start
    del cache
    torch.cuda.empty_cache()
    return tokenizer.decode(generated_ids), elapsed, len(generated_ids)


class DualGPUInference:
    def __init__(
        self,
        model,
        tokenizer,
        split_layer,
        threshold,
        verify_device,
        draft_device,
        max_seq_len,
        probe_mode,
        draft_adapter=None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.split_layer = split_layer
        self.threshold = threshold
        self.verify_device = verify_device
        self.draft_device = draft_device
        self.max_seq_len = max_seq_len
        self.probe_mode = probe_mode
        self.overlap_probe = False
        self.num_layers = self.model.model.config["num_hidden_layers"]
        self.verify_stream = torch.cuda.Stream(device=self.verify_device)
        self.draft_stream = torch.cuda.Stream(device=self.draft_device)
        self.auto_disable = os.environ.get("AUTO_DISABLE", "0") == "1"
        self.auto_warmup_steps = int(os.environ.get("AUTO_WARMUP_STEPS", "32"))
        self.auto_min_attempts = int(os.environ.get("AUTO_MIN_ATTEMPTS", "8"))
        self.auto_min_hit_rate = float(os.environ.get("AUTO_MIN_HIT_RATE", "0.75"))
        self.predict_interval = max(1, int(os.environ.get("PREDICT_INTERVAL", "1")))
        self.miss_cooldown = max(0, int(os.environ.get("MISS_COOLDOWN", "0")))
        self.low_margin_cooldown = max(0, int(os.environ.get("LOW_MARGIN_COOLDOWN", "0")))

        self._place_modules()
        self.draft_adapter = (draft_adapter if draft_adapter is not None else torch.nn.Identity())
        self.draft_adapter.to(device=self.draft_device, dtype=self.draft_lm_head.weight.dtype)
        self.draft_adapter.eval().requires_grad_(False)
        self.front_cache = build_cache(self.model, self.draft_device, self.max_seq_len)
        self.back_cache = build_cache(self.model, self.verify_device, self.max_seq_len)

    def _place_modules(self):
        self.model.model.embed_tokens.to(self.draft_device)
        for idx, layer in enumerate(self.model.model.layers):
            layer.to(self.draft_device if idx < self.split_layer else self.verify_device)

        self.model.model.norm.to(self.verify_device)
        self.model.lm_head.to(self.verify_device)

        self.front_rotary = copy.deepcopy(self.model.model.rotary_emb).to(self.draft_device)
        self.back_rotary = copy.deepcopy(self.model.model.rotary_emb).to(self.verify_device)
        self.draft_norm = copy.deepcopy(self.model.model.norm).to(self.draft_device)
        self.draft_lm_head = copy.deepcopy(self.model.lm_head).to(self.draft_device)

        torch.cuda.empty_cache()

    def _run_front(self, input_ids, position_ids):
        input_ids = input_ids.to(self.draft_device, non_blocking=True)
        position_ids = position_ids.to(self.draft_device, non_blocking=True)
        hidden_states = self.model.model.embed_tokens(input_ids)
        for idx in range(self.split_layer):
            hidden_states = self.model.model.layers[idx](
                hidden_states,
                position_ids,
                self.front_cache,
                self.front_rotary,
            )
        return hidden_states

    def _run_back(self, front_hidden, position_ids):
        hidden_states = front_hidden.to(self.verify_device, non_blocking=True)
        position_ids = position_ids.to(self.verify_device, non_blocking=True)
        for idx in range(self.split_layer, self.num_layers):
            hidden_states = self.model.model.layers[idx](
                hidden_states,
                position_ids,
                self.back_cache,
                self.back_rotary,
            )
        hidden_states = self.model.model.norm(hidden_states)
        return self.model.lm_head(hidden_states)

    def _draft_logits(self, front_hidden):
        # Proposal-only transform: the verifier and reusable target hidden/KV
        # continue to use the unmodified target computation.
        return self.draft_lm_head(self.draft_norm(self.draft_adapter(front_hidden)))

    def _probe(self, front_hidden):
        logits = self._draft_logits(front_hidden)
        last_logits = logits[:, -1, :]

        if self.probe_mode == "argmax":
            return torch.argmax(last_logits, dim=-1), None

        if self.probe_mode == "margin":
            top2 = torch.topk(last_logits, k=2, dim=-1)
            token_id = top2.indices[:, 0]
            confidence = top2.values[:, 0] - top2.values[:, 1]
            return token_id, confidence

        probs = torch.softmax(last_logits, dim=-1)
        max_prob, token_id = torch.max(probs, dim=-1)
        return token_id, max_prob

    def _prefill(self, input_ids):
        seq_len = input_ids.shape[1]
        front_pos = torch.arange(seq_len, device=self.draft_device).unsqueeze(0)
        back_pos = torch.arange(seq_len, device=self.verify_device).unsqueeze(0)
        front_hidden = self._run_front(input_ids, front_pos)
        logits = self._run_back(front_hidden, back_pos)
        next_token_id = torch.argmax(logits[:, -1, :], dim=-1)
        return next_token_id

    def _submit_verification(self, front_hidden, position_ids):
        self.verify_stream.wait_stream(torch.cuda.current_stream(self.draft_device))
        with torch.cuda.stream(self.verify_stream):
            logits = self._run_back(front_hidden, position_ids)
            return torch.argmax(logits[:, -1, :], dim=-1)

    def _start_speculation(self, input_ids, position_ids):
        return self._run_front(input_ids, position_ids)

    def _probe_and_start_speculation(self, front_hidden, position_ids):
        raise NotImplementedError("fused prediction requires a prepared segmented Graph runner")

    def _resolve_speculation(self, pending, true_token, draft_token):
        """Return hidden, acceptance, and the number of front layers executed."""
        self.draft_stream.synchronize()
        hit = true_token.to(self.draft_device, non_blocking=True).eq(draft_token).item()
        return pending if hit else None, hit, self.split_layer

    def generate(self, prompt, max_new_tokens):
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.draft_device)
        generated_ids, stats = self.generate_ids(input_ids, max_new_tokens)
        ids = generated_ids.cpu().tolist()
        return self.tokenizer.decode(ids), stats, len(ids)

    def generate_ids(self, input_ids, max_new_tokens, *, on_prefill_complete=None):
        """Generate exactly max_new_tokens, exposing IDs for lossless checks.

        Fixed-length greedy decoding, matching the single-GPU benchmark. EOS
        does not stop generation. Existing cache slots are overwritten and
        future slots are masked, so the runner can be reused across prompts.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Only batch_size=1 is supported")
        if max_new_tokens < 1 or input_ids.shape[1] < 1:
            raise ValueError("Prompt and output must be nonempty")
        if input_ids.shape[1] + max_new_tokens > self.max_seq_len:
            raise ValueError("prompt plus generated tokens exceeds max_seq_len")
        input_ids = input_ids.to(self.draft_device)
        seq_len = input_ids.shape[1]
        front_positions = torch.arange(
            seq_len,
            seq_len + max_new_tokens + 1,
            device=self.draft_device,
        ).unsqueeze(0)
        back_positions = torch.arange(
            seq_len,
            seq_len + max_new_tokens + 1,
            device=self.verify_device,
        ).unsqueeze(0)

        stats = {
            "attempts": 0,
            "hits": 0,
            "misses": 0,
            "front_serial": 0,
            "front_reused": 0,
            "back_time": 0.0,
            "front_time": 0.0,
            "probe_time": 0.0,
            "total_loop": 0.0,
            "spec_disabled_at": -1,
            "probe_skipped": 0,
            "draft_layers_executed": 0,
            "draft_layers_skipped": 0,
            "miss_layers_executed": 0,
            "early_stops": 0,
        }

        generated_ids = []
        with torch.inference_mode():
            curr_token_tensor = self._prefill(input_ids)
            curr_token_draft = curr_token_tensor.to(self.draft_device, non_blocking=True).view(1, 1)
            generated_ids.append(curr_token_tensor.detach())
            if on_prefill_complete is not None:
                on_prefill_complete()

            draft_ready = False
            current_front_hidden = None
            spec_disabled = self.probe_mode == "off"
            next_probe_step = 0

            sync_devices(self.verify_device, self.draft_device)
            loop_start = time.perf_counter()

            for step in range(max_new_tokens - 1):
                if draft_ready:
                    front_hidden = current_front_hidden
                    stats["front_reused"] += 1
                else:
                    front_start = time.perf_counter()
                    front_input = curr_token_draft
                    front_pos = front_positions[:, step : step + 1]
                    front_hidden = self._run_front(front_input, front_pos)
                    stats["front_time"] += time.perf_counter() - front_start
                    stats["front_serial"] += 1

                back_pos = back_positions[:, step : step + 1]
                if self.overlap_probe:
                    back_start = time.perf_counter()
                    true_token_tensor = self._submit_verification(front_hidden, back_pos)

                can_probe = (
                    not spec_disabled
                    and step < max_new_tokens - 2
                    and step >= next_probe_step
                    and (step % self.predict_interval == 0)
                )

                pending_draft = None
                front_start = None
                draft_started = False

                if not can_probe:
                    should_draft = False
                    if not spec_disabled:
                        stats["probe_skipped"] += 1
                else:
                    probe_start = time.perf_counter()
                    if self.probe_mode == "fused":
                        front_start = probe_start
                        draft_token_tensor, pending_draft = self._probe_and_start_speculation(
                            front_hidden, front_positions[:, step + 1 : step + 2],
                        )
                        should_draft = draft_started = True
                    else:
                        draft_token_tensor, confidence_tensor = self._probe(front_hidden)
                        should_draft = (confidence_tensor is None or
                                        confidence_tensor.item() >= self.threshold)
                    stats["probe_time"] += time.perf_counter() - probe_start
                    if not should_draft and self.low_margin_cooldown:
                        next_probe_step = step + 1 + self.low_margin_cooldown
                next_front_hidden = None
                if not self.overlap_probe:
                    back_start = time.perf_counter()
                    true_token_tensor = self._submit_verification(front_hidden, back_pos)

                if should_draft:
                    stats["attempts"] += 1
                    if not draft_started:
                        front_start = time.perf_counter()
                        self.draft_stream.wait_stream(torch.cuda.current_stream(self.draft_device))
                        with torch.cuda.stream(self.draft_stream):
                            next_input = draft_token_tensor.view(1, 1)
                            next_pos = front_positions[:, step + 1 : step + 2]
                            pending_draft = self._start_speculation(next_input, next_pos)

                self.verify_stream.synchronize()
                stats["back_time"] += time.perf_counter() - back_start

                if should_draft:
                    next_front_hidden, draft_hit, layers_executed = self._resolve_speculation(
                        pending_draft, true_token_tensor, draft_token_tensor,
                    )
                    stats["front_time"] += time.perf_counter() - front_start
                    stats["draft_layers_executed"] += layers_executed
                    stats["draft_layers_skipped"] += self.split_layer - layers_executed
                    if draft_hit:
                        stats["hits"] += 1
                        draft_ready = True
                        current_front_hidden = next_front_hidden
                    else:
                        stats["misses"] += 1
                        stats["miss_layers_executed"] += layers_executed
                        stats["early_stops"] += int(layers_executed < self.split_layer)
                        draft_ready = False
                        current_front_hidden = None
                        if self.miss_cooldown:
                            next_probe_step = step + 1 + self.miss_cooldown
                else:
                    draft_ready = False
                    current_front_hidden = None

                curr_token_tensor = true_token_tensor.detach()
                curr_token_draft = curr_token_tensor.to(self.draft_device, non_blocking=True).view(1, 1)
                generated_ids.append(curr_token_tensor)

                if self.auto_disable and not spec_disabled:
                    attempts = stats["attempts"]
                    hit_rate = stats["hits"] / attempts if attempts else 0.0
                    too_few_attempts = (
                        step + 1 >= self.auto_warmup_steps
                        and attempts < self.auto_min_attempts
                    )
                    too_many_misses = (
                        attempts >= self.auto_min_attempts
                        and hit_rate < self.auto_min_hit_rate
                    )
                    if too_few_attempts or too_many_misses:
                        spec_disabled = True
                        draft_ready = False
                        current_front_hidden = None
                        stats["spec_disabled_at"] = step + 1

            sync_devices(self.verify_device, self.draft_device)
            stats["total_loop"] = time.perf_counter() - loop_start

        generated_ids = torch.cat([token.reshape(-1) for token in generated_ids])
        return generated_ids, stats


def report(name, elapsed, token_count):
    print(f"{name}: {elapsed:.4f}s, {token_count / elapsed:.2f} tok/s")


def main():
    verify_device = os.environ.get("VERIFY_DEVICE", "cuda:0")
    draft_device = os.environ.get("DRAFT_DEVICE", "cuda:1")
    split_layer = int(os.environ.get("SPLIT_LAYER", "28"))
    threshold = float(os.environ.get("THRESHOLD", "0.8"))
    probe_mode = os.environ.get("PROBE_MODE", "prob")
    max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "100"))
    max_seq_len = int(os.environ.get("MAX_SEQ_LEN", "1024"))
    run_baseline = os.environ.get("RUN_BASELINE", "1") == "1"

    print("Initializing Model...")
    model = CleanQwen3ForCausalLM(build_config()).to(verify_device).to(torch.bfloat16)
    load_hf_weights(model, MODEL_PATH)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    prompt = os.environ.get("PROMPT", PROMPT)

    print(f"Prompt: {prompt}")
    print(f"Generated tokens measured: {max_new_tokens}")
    print(
        "Dual config: "
        f"verify={verify_device}, draft={draft_device}, split={split_layer}, "
        f"threshold={threshold}, probe_mode={probe_mode}"
    )

    normal_text = None
    normal_time = None
    normal_tokens = None
    if run_baseline:
        normal_text, normal_time, normal_tokens = normal_greedy_generate(
            model, tokenizer, prompt, max_new_tokens, verify_device, max_seq_len
        )
        report("Normal greedy", normal_time, normal_tokens)
        print(f"Normal output: {normal_text}")

    dual = DualGPUInference(
        model,
        tokenizer,
        split_layer=split_layer,
        threshold=threshold,
        verify_device=verify_device,
        draft_device=draft_device,
        max_seq_len=max_seq_len,
        probe_mode=probe_mode,
    )

    sync_devices(verify_device, draft_device)
    start = time.perf_counter()
    dual_text, stats, dual_tokens = dual.generate(prompt, max_new_tokens)
    sync_devices(verify_device, draft_device)
    dual_time = time.perf_counter() - start

    report("Dual GPU speculative", dual_time, dual_tokens)
    if normal_time is not None:
        print(f"Speedup: {normal_time / dual_time:.3f}x")
        print(f"Output match: {normal_text == dual_text}")
    print(f"Dual output: {dual_text}")

    hit_rate = stats["hits"] / stats["attempts"] if stats["attempts"] else 0.0
    print(
        "Stats: "
        f"Attempts={stats['attempts']}, Hits={stats['hits']}, "
        f"Misses={stats['misses']}, HitRate={hit_rate:.2%}, "
        f"FrontSerial={stats['front_serial']}, FrontReused={stats['front_reused']}, "
        f"ProbeSkipped={stats['probe_skipped']}, "
        f"SpecDisabledAt={stats['spec_disabled_at']}"
    )
    print("Timings:")
    for key in ("front_time", "probe_time", "back_time", "total_loop"):
        print(f"  {key}: {stats[key]:.4f}s")


if __name__ == "__main__":
    main()
