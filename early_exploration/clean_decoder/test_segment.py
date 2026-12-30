import torch
import time
from transformers import AutoTokenizer
from clean_model import CleanQwen3ForCausalLM
from clean_cache import StaticKVCache
from clean_loader import load_hf_weights

# Configuration
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
DEVICE = "cuda:1"
DTYPE = torch.bfloat16

def test_segment():
    print("Initializing CleanQwen3...")
    config = {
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
    
    model = CleanQwen3ForCausalLM(config).to(DEVICE).to(DTYPE)
    load_hf_weights(model, MODEL_PATH)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    prompt = "Hello, world!"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    
    # 1. Full Run
    print("\n--- Full Run (0-36) ---")
    kv_cache_full = StaticKVCache(1, 1024, 36, 8, 128, DTYPE, DEVICE)
    with torch.no_grad():
        logits_full = model(input_ids, position_ids, kv_cache_full)
    
    # 2. Segmented Run
    print("\n--- Segmented Run (0-18, 18-36) ---")
    kv_cache_seg = StaticKVCache(1, 1024, 36, 8, 128, DTYPE, DEVICE)
    split_layer = 18
    
    with torch.no_grad():
        # Part 1: 0 to 18
        hidden_states = model(input_ids, position_ids, kv_cache_seg, start_layer=0, end_layer=split_layer)
        print(f"Part 1 Output Shape: {hidden_states.shape}")
        
        # Part 2: 18 to 36
        # Note: input_ids is None, hidden_states is provided
        logits_seg = model(input_ids=None, position_ids=position_ids, kv_cache=kv_cache_seg, 
                           hidden_states=hidden_states, start_layer=split_layer, end_layer=36)
        print(f"Part 2 Output Shape: {logits_seg.shape}")

    # Compare
    diff = (logits_full - logits_seg).abs().max()
    print(f"\nMax Difference: {diff.item()}")
    
    if diff < 1e-3:
        print("SUCCESS: Segmented execution matches full execution.")
    else:
        print("FAILURE: Outputs diverge.")

if __name__ == "__main__":
    test_segment()
