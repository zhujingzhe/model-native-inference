import torch
import time
from transformers import AutoTokenizer
from clean_model import CleanQwen3ForCausalLM
from clean_cache import StaticKVCache
from clean_loader import load_hf_weights

# Configuration
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
DEVICE = "cuda:1" # Use GPU 1 as GPU 0 is full
DTYPE = torch.bfloat16

def test_clean_inference():
    print("Initializing CleanQwen3...")
    # Load Config (Mocking it for now based on previous read)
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
    
    # Load Weights
    load_hf_weights(model, MODEL_PATH)
    model.eval()
    
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # Input
    prompt = "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    
    print(f"Input: {prompt}")
    print(f"Input IDs: {input_ids.shape}")
    
    # KV Cache
    kv_cache = StaticKVCache(
        max_batch_size=1,
        max_seq_len=1024,
        n_layers=config['num_hidden_layers'],
        n_kv_heads=config['num_key_value_heads'],
        head_dim=config['head_dim'],
        dtype=DTYPE,
        device=DEVICE
    )
    
    # Prefill
    print("Running Prefill...")
    t0 = time.time()
    with torch.no_grad():
        # For prefill, we pass all tokens. 
        # Position IDs: [0, 1, ..., seq_len-1]
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
        
        # We need to update cache for each token? 
        # Our StaticKVCache.update assumes single token update for now?
        # Let's check clean_cache.py.
        # Yes, update() takes position_ids and writes to it.
        # But for prefill, we usually want to write a chunk.
        # Let's modify clean_cache.py to support chunk update or just loop for now.
        # Looping is slow for prefill.
        # But wait, CleanQwen3Model.forward loops over layers.
        # Inside layer, it calls kv_cache.update().
        
        # Let's just run forward.
        logits = model(input_ids, position_ids, kv_cache)
        
    t1 = time.time()
    print(f"Prefill Time: {t1-t0:.4f}s")
    
    # Decode
    next_token_logits = logits[:, -1, :]
    next_token_id = torch.argmax(next_token_logits).item()
    print(f"Next Token: {tokenizer.decode([next_token_id])}")
    
    # Generation Loop
    generated_ids = [next_token_id]
    curr_token_id = next_token_id
    
    print("Running Generation...")
    for _ in range(20):
        curr_input = torch.tensor([[curr_token_id]], device=DEVICE)
        position_ids = torch.tensor([[seq_len]], device=DEVICE)
        
        with torch.no_grad():
            logits = model(curr_input, position_ids, kv_cache)
            
        next_token_id = torch.argmax(logits[:, -1, :]).item()
        generated_ids.append(next_token_id)
        curr_token_id = next_token_id
        seq_len += 1
        
        print(tokenizer.decode([curr_token_id]), end="", flush=True)
        
    print("\nDone.")

if __name__ == "__main__":
    test_clean_inference()
