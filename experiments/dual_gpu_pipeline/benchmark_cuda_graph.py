import os
import statistics
import time

import torch
from transformers import AutoTokenizer

from benchmark_inference import MODEL_PATH, PROMPT, build_config
from clean_loader import load_hf_weights
from clean_model import CleanQwen3ForCausalLM
from cuda_graph_inference import CUDAGraphGreedyInference, EagerGreedyInference


def timed_generate(runner, input_ids, max_new_tokens):
    torch.cuda.synchronize(runner.device)
    start = time.perf_counter()
    output_ids = runner.generate_ids(input_ids, max_new_tokens)
    torch.cuda.synchronize(runner.device)
    elapsed = time.perf_counter() - start
    return output_ids.detach().cpu(), elapsed


def report(name, times, token_count):
    median = statistics.median(times)
    print(
        f"{name}: median={median:.4f}s, {token_count / median:.2f} tok/s, "
        f"rounds={[round(value, 4) for value in times]}"
    )
    return median


def main():
    device = os.environ.get("DEVICE", "cuda:0")
    max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "64"))
    max_seq_len = int(os.environ.get("MAX_SEQ_LEN", "1024"))
    warmup_tokens = int(os.environ.get("WARMUP_TOKENS", "8"))
    rounds = int(os.environ.get("ROUNDS", "5"))
    prompt = os.environ.get("PROMPT", PROMPT)

    if rounds < 1:
        raise ValueError("ROUNDS must be at least 1")
    if not 1 <= warmup_tokens <= max_new_tokens:
        raise ValueError("WARMUP_TOKENS must be in [1, MAX_NEW_TOKENS]")

    print("Initializing model...")
    model = CleanQwen3ForCausalLM(build_config()).to(device).to(torch.bfloat16)
    load_hf_weights(model, MODEL_PATH)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    print("Capturing complete decode CUDA Graph...")
    eager = EagerGreedyInference(
        model, device, max_seq_len, max_new_tokens
    )
    graphed = CUDAGraphGreedyInference(
        model, device, max_seq_len, max_new_tokens
    )

    timed_generate(eager, input_ids, warmup_tokens)
    timed_generate(graphed, input_ids, warmup_tokens)

    eager_times = []
    graph_times = []
    eager_output = None
    graph_output = None
    for round_idx in range(rounds):
        # Alternate ordering to reduce thermal and frequency-order bias.
        runners = (
            (("eager", eager), ("graph", graphed))
            if round_idx % 2 == 0
            else (("graph", graphed), ("eager", eager))
        )
        for name, runner in runners:
            output, elapsed = timed_generate(
                runner, input_ids, max_new_tokens
            )
            if name == "eager":
                eager_times.append(elapsed)
                eager_output = output
            else:
                graph_times.append(elapsed)
                graph_output = output

    outputs_match = torch.equal(eager_output, graph_output)
    eager_median = report("Optimized eager", eager_times, max_new_tokens)
    graph_median = report("Full decode CUDA Graph", graph_times, max_new_tokens)
    print(f"Speedup: {eager_median / graph_median:.3f}x")
    print(f"Exact token match: {outputs_match}")
    print(f"Output: {tokenizer.decode(graph_output.tolist())}")

    if not outputs_match:
        raise RuntimeError("CUDA Graph output differs from eager greedy output")


if __name__ == "__main__":
    main()
