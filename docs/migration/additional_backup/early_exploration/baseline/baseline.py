import sys
import os
import time
import torch

# 添加 inference1 目录到路径以导入 clean_model 等模块
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../inference1")))

from clean_model import CleanQwen3ForCausalLM
from clean_loader import load_hf_weights
from clean_cache import StaticKVCache
from transformers import AutoTokenizer

def run_baseline():
    MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
    DEVICE = "cuda:0" # 使用与 parallel_inference 相同的设备以便对比
    DTYPE = torch.bfloat16
    
    print(f"Initializing Model on {DEVICE}...")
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
    
    # 1. 加载模型
    model = CleanQwen3ForCausalLM(config).to(DEVICE).to(DTYPE)
    load_hf_weights(model, MODEL_PATH)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # 2. 初始化 KV Cache
    kv_cache = StaticKVCache(
        max_batch_size=1,
        max_seq_len=1024,
        n_layers=config['num_hidden_layers'],
        n_kv_heads=config['num_key_value_heads'],
        head_dim=config['head_dim'],
        dtype=DTYPE,
        device=DEVICE
    )
    
    prompt = "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。"
    max_new_tokens = 30
    
    print(f"Prompt: {prompt}")
    print(f"Max New Tokens: {max_new_tokens}")
    
    # 3. 推理过程
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    seq_len = input_ids.shape[1]
    
    generated_ids = []
    
    # 计时开始
    t0 = time.perf_counter()
    
    # --- Prefill ---
    print("Running Prefill...")
    position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_ids=input_ids, position_ids=position_ids, kv_cache=kv_cache)
    
    next_token = torch.argmax(logits[:, -1, :]).item()
    generated_ids.append(next_token)
    curr_token = next_token
    
    t_prefill_end = time.perf_counter()
    print(f"Prefill Done. First Token: {tokenizer.decode([next_token])}")
    
    # --- Decode Loop ---
    print("Running Decode...")
    for step in range(max_new_tokens - 1): # 已经生成了 1 个
        current_pos = seq_len + step + 1
        
        # 准备输入
        curr_input_ids = torch.tensor([[curr_token]], device=DEVICE)
        curr_position_ids = torch.tensor([[current_pos]], device=DEVICE)
        
        with torch.no_grad():
            logits = model(
                input_ids=curr_input_ids, 
                position_ids=curr_position_ids, 
                kv_cache=kv_cache
            )
            
        next_token = torch.argmax(logits[:, -1, :]).item()
        generated_ids.append(next_token)
        curr_token = next_token
        
    t_end = time.perf_counter()
    
    output_text = tokenizer.decode(generated_ids)
    total_time = t_end - t0
    decode_time = t_end - t_prefill_end
    
    print(f"\nOutput: {output_text}")
    print("-" * 30)
    print(f"Total Time: {total_time:.4f}s")
    print(f"Decode Time: {decode_time:.4f}s (for {max_new_tokens-1} tokens)")
    print(f"Tokens per second: {(max_new_tokens-1)/decode_time:.2f}")

if __name__ == "__main__":
    run_baseline()
