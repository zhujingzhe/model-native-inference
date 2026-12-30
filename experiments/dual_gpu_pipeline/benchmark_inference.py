import os
import time

import torch
from transformers import AutoTokenizer

from clean_cache import StaticKVCache
from clean_loader import load_hf_weights
from clean_model import CleanQwen3ForCausalLM
from parallel_inference import ParallelInference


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

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    generated_ids = []
    with torch.inference_mode():
        logits = model(input_ids, position_ids, cache)
        curr_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
        generated_ids.append(curr_token_id)

        for step in range(max_new_tokens):
            curr_input = torch.tensor([[curr_token_id]], device=device)
            curr_pos = torch.tensor([[seq_len + step]], device=device)
            logits = model(curr_input, curr_pos, cache)
            curr_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
            generated_ids.append(curr_token_id)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return tokenizer.decode(generated_ids), elapsed, len(generated_ids)


def parallel_generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens,
    device,
    max_seq_len,
    start_check_layer,
    stream_b_end_layer,
    threshold,
):
    runner = ParallelInference(
        model,
        tokenizer,
        start_check_layer=start_check_layer,
        stream_b_end_layer=stream_b_end_layer,
        threshold=threshold,
        device=device,
        use_cuda_graph=os.environ.get("USE_CUDA_GRAPH", "0") == "1",
        debug_serial=os.environ.get("DEBUG_SERIAL", "0") == "1",
        verbose=os.environ.get("VERBOSE", "0") == "1",
    )
    runner.main_cache = build_cache(model, device, max_seq_len)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    text = runner.generate(prompt, max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return text, elapsed, max_new_tokens + 1


def report(name, elapsed, token_count):
    print(f"{name}: {elapsed:.4f}s, {token_count / elapsed:.2f} tok/s")


def parse_configs():
    raw = os.environ.get("CONFIGS")
    if not raw:
        return [
            (
                int(os.environ.get("START_CHECK_LAYER", "28")),
                int(os.environ.get("STREAM_B_END_LAYER", "20")),
                float(os.environ.get("THRESHOLD", "0.8")),
            )
        ]

    configs = []
    for item in raw.split(","):
        parts = item.strip().split(":")
        if len(parts) == 2:
            start_check_layer = int(os.environ.get("START_CHECK_LAYER", "28"))
            stream_b_end_layer = int(parts[0])
            threshold = float(parts[1])
        elif len(parts) == 3:
            start_check_layer = int(parts[0])
            stream_b_end_layer = int(parts[1])
            threshold = float(parts[2])
        else:
            raise ValueError(
                "CONFIGS entries must be stream_b:threshold or start:stream_b:threshold"
            )
        configs.append((start_check_layer, stream_b_end_layer, threshold))
    return configs


def main():
    device = os.environ.get("DEVICE", "cuda:0")
    dtype = torch.bfloat16
    max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "50"))
    max_seq_len = int(os.environ.get("MAX_SEQ_LEN", "1024"))

    print("Initializing Model...")
    model = CleanQwen3ForCausalLM(build_config()).to(device).to(dtype)
    load_hf_weights(model, MODEL_PATH)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    prompt = os.environ.get("PROMPT", PROMPT)

    print(f"Prompt: {prompt}")
    print(f"Measured generated tokens: {max_new_tokens + 1}")
    configs = parse_configs()
    print(f"Parallel configs: {configs}, DEBUG_SERIAL={os.environ.get('DEBUG_SERIAL', '0')}")

    normal_text, normal_time, normal_tokens = normal_greedy_generate(
        model, tokenizer, prompt, max_new_tokens, device, max_seq_len
    )

    print("\nBenchmark:")
    report("Normal greedy", normal_time, normal_tokens)
    print(f"Normal output: {normal_text}")

    for start_check_layer, stream_b_end_layer, threshold in configs:
        print(
            "\nParallel run: "
            f"start={start_check_layer}, stream_b={stream_b_end_layer}, threshold={threshold}"
        )
        parallel_text, parallel_time, parallel_tokens = parallel_generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens,
            device,
            max_seq_len,
            start_check_layer,
            stream_b_end_layer,
            threshold,
        )
        report("Parallel early-exit", parallel_time, parallel_tokens)
        print(f"Speedup: {normal_time / parallel_time:.3f}x")
        print(f"Output match: {normal_text == parallel_text}")
        print(f"Parallel output: {parallel_text}")


if __name__ == "__main__":
    main()
