"""Quickly inspect model config and module structure for a local HF model (Qwen3-14B).

Avoid loading real weights into CPU/GPU memory by using accelerate.init_empty_weights.
Falls back gracefully if accelerate isn't available.
"""

from transformers import AutoConfig, AutoModelForCausalLM

model_dir = "/data1/hf_models/Qwen3-14B"

def print_config(cfg):
    fields = [
        "architectures","model_type","hidden_size","num_hidden_layers","num_attention_heads",
        "num_key_value_heads","intermediate_size","vocab_size","max_position_embeddings",
        "rope_theta","rope_scaling","torch_dtype"
    ]
    print("=== Config Summary ===")
    for f in fields:
        print(f"{f}: {getattr(cfg, f, None)}")
    # Derived estimates
    if hasattr(cfg, "hidden_size") and hasattr(cfg, "num_hidden_layers") and hasattr(cfg, "num_attention_heads"):
        try:
            hs = cfg.hidden_size
            layers = cfg.num_hidden_layers
            heads = cfg.num_attention_heads
            print(f"approx per-head dim: {hs // heads if heads else 'n/a'}")
            print(f"layers x hidden_size: {layers} x {hs}")
        except Exception:
            pass
    print("======================\n")

def build_empty_model(cfg):
    try:
        from accelerate import init_empty_weights
    except ImportError:
        print("[warn] accelerate not installed; installing or printing only config.")
        return None
    try:
        from contextlib import nullcontext
        # Some custom models may not fully support meta init; guard with try.
        with init_empty_weights():
            m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        return m
    except Exception as e:
        print(f"[warn] meta init failed: {e}. Will try normal lazy init (may allocate memory).")
        try:
            # This will load weights; for huge models may OOM. User can interrupt.
            return AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, low_cpu_mem_usage=True)
        except Exception as e2:
            print(f"[error] fallback load failed: {e2}")
            return None

def main():
    print(f"Inspecting model directory: {model_dir}")
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    print_config(cfg)
    model = build_empty_model(cfg)
    if model is None:
        print("No model instance; only config printed.")
        return
    # Print module structure (truncated if huge)
    print("=== Model Module Tree (root print) ===")
    print(model.__class__)
    try:
        print(model)  # For meta weights this is fine.
    except Exception as e:
        print(f"[warn] printing model failed: {e}")
    # Parameter count
    try:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total params (may be meta or real): {total_params:,}")
    except Exception as e:
        print(f"[warn] counting params failed: {e}")

if __name__ == "__main__":
    main()