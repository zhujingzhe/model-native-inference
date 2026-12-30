import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_inference import MODEL_PATH, PROMPT


def synchronize(device):
    torch.cuda.synchronize(torch.device(device))


def generate(model, encoded_prompt, max_new_tokens, strategy, assistant_model=None):
    pad_token_id = model.generation_config.pad_token_id
    if isinstance(pad_token_id, (list, tuple)):
        pad_token_id = pad_token_id[0]
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": pad_token_id,
    }
    if strategy == "prompt_lookup":
        kwargs.update(
            prompt_lookup_num_tokens=int(
                os.environ.get("PROMPT_LOOKUP_TOKENS", "10")
            ),
            max_matching_ngram_size=int(
                os.environ.get("PROMPT_LOOKUP_NGRAM", "3")
            ),
        )
    elif strategy == "assistant":
        kwargs["assistant_model"] = assistant_model
    elif strategy != "baseline":
        raise ValueError(f"Unknown strategy: {strategy}")

    return model.generate(**encoded_prompt, **kwargs)


def timed_generate(
    model,
    encoded_prompt,
    max_new_tokens,
    strategy,
    device,
    assistant_model=None,
):
    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = generate(
            model,
            encoded_prompt,
            max_new_tokens,
            strategy,
            assistant_model,
        )
    synchronize(device)
    elapsed = time.perf_counter() - start
    prompt_length = encoded_prompt["input_ids"].shape[1]
    return output[0, prompt_length:].detach().cpu(), elapsed


def main():
    device = os.environ.get("DEVICE", "cuda:0")
    target_path = os.environ.get("TARGET_MODEL_PATH", MODEL_PATH)
    draft_path = os.environ.get("DRAFT_MODEL_PATH")
    strategy = os.environ.get("DRAFT_STRATEGY", "prompt_lookup")
    prompt = os.environ.get("PROMPT", PROMPT)
    max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "64"))
    warmup_tokens = min(
        max_new_tokens, int(os.environ.get("WARMUP_TOKENS", "8"))
    )
    rounds = int(os.environ.get("ROUNDS", "5"))

    if strategy == "assistant" and not draft_path:
        raise ValueError("DRAFT_MODEL_PATH is required for assistant strategy")
    if rounds < 1:
        raise ValueError("ROUNDS must be at least 1")

    tokenizer = AutoTokenizer.from_pretrained(
        target_path, trust_remote_code=True
    )
    target = AutoModelForCausalLM.from_pretrained(
        target_path,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(device).eval()
    encoded_prompt = tokenizer(prompt, return_tensors="pt").to(device)

    assistant = None
    if strategy == "assistant":
        assistant = AutoModelForCausalLM.from_pretrained(
            draft_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
        ).to(device).eval()
        if assistant.config.vocab_size != target.config.vocab_size:
            raise ValueError("Target and assistant vocabularies differ")
        assistant.generation_config.num_assistant_tokens = int(
            os.environ.get("NUM_ASSISTANT_TOKENS", "5")
        )
        assistant.generation_config.num_assistant_tokens_schedule = (
            os.environ.get("ASSISTANT_SCHEDULE", "heuristic")
        )

    timed_generate(
        target,
        encoded_prompt,
        warmup_tokens,
        "baseline",
        device,
    )
    timed_generate(
        target,
        encoded_prompt,
        warmup_tokens,
        strategy,
        device,
        assistant,
    )

    baseline_times = []
    draft_times = []
    baseline_output = None
    draft_output = None
    for round_idx in range(rounds):
        order = (
            ("baseline", strategy)
            if round_idx % 2 == 0
            else (strategy, "baseline")
        )
        for current in order:
            output, elapsed = timed_generate(
                target,
                encoded_prompt,
                max_new_tokens,
                current,
                device,
                assistant,
            )
            if current == "baseline":
                baseline_times.append(elapsed)
                baseline_output = output
            else:
                draft_times.append(elapsed)
                draft_output = output

    baseline_median = statistics.median(baseline_times)
    draft_median = statistics.median(draft_times)
    exact_match = torch.equal(baseline_output, draft_output)
    token_count = len(baseline_output)

    print(
        f"Baseline: {baseline_median:.4f}s, "
        f"{token_count / baseline_median:.2f} tok/s, "
        f"rounds={[round(value, 4) for value in baseline_times]}"
    )
    print(
        f"{strategy}: {draft_median:.4f}s, "
        f"{len(draft_output) / draft_median:.2f} tok/s, "
        f"rounds={[round(value, 4) for value in draft_times]}"
    )
    print(f"Speedup: {baseline_median / draft_median:.3f}x")
    print(f"Exact token match: {exact_match}")
    print(f"Output: {tokenizer.decode(draft_output.tolist())}")


if __name__ == "__main__":
    main()
