import torch

from clean_cache import StaticKVCache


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


class EagerGreedyInference:
    """Optimized eager greedy decoding used as the fair reference path."""

    def __init__(self, model, device, max_seq_len, max_new_tokens):
        self.model = model
        self.device = torch.device(device)
        self.max_seq_len = max_seq_len
        self.max_new_tokens = max_new_tokens
        self.cache = build_cache(model, self.device, max_seq_len)
        self.positions = torch.arange(max_seq_len, device=self.device).view(-1, 1)
        self.output_ids = torch.empty(
            max_new_tokens, dtype=torch.long, device=self.device
        )

    def _validate(self, input_ids, max_new_tokens):
        if input_ids.shape[0] != 1:
            raise ValueError("Only batch_size=1 is supported")
        if not 1 <= max_new_tokens <= self.max_new_tokens:
            raise ValueError(
                f"max_new_tokens must be in [1, {self.max_new_tokens}]"
            )
        if input_ids.shape[1] + max_new_tokens > self.max_seq_len:
            raise ValueError("prompt plus generated tokens exceeds max_seq_len")

    def generate_ids(self, input_ids, max_new_tokens, *, on_prefill_complete=None):
        self._validate(input_ids, max_new_tokens)
        input_ids = input_ids.to(self.device)
        prompt_len = input_ids.shape[1]
        prompt_positions = self.positions[:prompt_len].view(1, -1)

        with torch.inference_mode():
            logits = self.model(input_ids, prompt_positions, self.cache)
            token = torch.argmax(logits[:, -1, :], dim=-1)
            self.output_ids[0].copy_(token[0])
            if on_prefill_complete is not None:
                on_prefill_complete()

            for output_idx in range(1, max_new_tokens):
                position_ids = self.positions[
                    prompt_len + output_idx - 1 : prompt_len + output_idx
                ]
                logits = self.model(
                    token.view(1, 1), position_ids, self.cache
                )
                token = torch.argmax(logits[:, -1, :], dim=-1)
                self.output_ids[output_idx].copy_(token[0])

        return self.output_ids[:max_new_tokens]


class CUDAGraphGreedyInference(EagerGreedyInference):
    """Greedy decoding with the complete one-token decode step captured.

    Prefill remains eager because its shape depends on the prompt.  The steady
    state decode path has a fixed shape and is replayed without the per-layer
    Python and CUDA launch overhead of the eager implementation.
    """

    def __init__(self, model, device, max_seq_len, max_new_tokens):
        super().__init__(model, device, max_seq_len, max_new_tokens)
        self.static_input_ids = torch.zeros(
            (1, 1), dtype=torch.long, device=self.device
        )
        self.static_position_ids = torch.zeros(
            (1, 1), dtype=torch.long, device=self.device
        )
        self.static_output_index = torch.zeros(
            (1,), dtype=torch.long, device=self.device
        )
        self.graph = None
        self.output_token = None
        self.capture()

    def capture(self):
        if self.graph is not None:
            return

        current_stream = torch.cuda.current_stream(self.device)
        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(current_stream)
        with torch.cuda.stream(warmup_stream), torch.inference_mode():
            for _ in range(3):
                logits = self.model(
                    self.static_input_ids,
                    self.static_position_ids,
                    self.cache,
                )
                token = torch.argmax(logits[:, -1, :], dim=-1)
                self.output_ids.scatter_(0, self.static_output_index, token)
        current_stream.wait_stream(warmup_stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.inference_mode():
            logits = self.model(
                self.static_input_ids,
                self.static_position_ids,
                self.cache,
            )
            self.output_token = torch.argmax(logits[:, -1, :], dim=-1)
            self.output_ids.scatter_(
                0, self.static_output_index, self.output_token
            )

    def replay(self, input_ids, position_ids, output_index):
        self.static_input_ids.copy_(input_ids)
        self.static_position_ids.copy_(position_ids)
        self.static_output_index.fill_(output_index)
        self.graph.replay()
        return self.output_token

    def generate_ids(self, input_ids, max_new_tokens, *, on_prefill_complete=None):
        self._validate(input_ids, max_new_tokens)
        input_ids = input_ids.to(self.device)
        prompt_len = input_ids.shape[1]
        prompt_positions = self.positions[:prompt_len].view(1, -1)

        with torch.inference_mode():
            logits = self.model(input_ids, prompt_positions, self.cache)
            token = torch.argmax(logits[:, -1, :], dim=-1)
            self.output_ids[0].copy_(token[0])
            if on_prefill_complete is not None:
                on_prefill_complete()

            for output_idx in range(1, max_new_tokens):
                position_ids = self.positions[
                    prompt_len + output_idx - 1 : prompt_len + output_idx
                ]
                token = self.replay(
                    token.view(1, 1), position_ids, output_idx
                )

        return self.output_ids[:max_new_tokens]
