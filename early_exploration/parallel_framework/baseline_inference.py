import os
import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

# 指定使用 2 号 GPU (索引从 0 开始，所以是 "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
MAX_NEW_TOKENS = 400

def main():
    print(f"Loading model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        offload_folder="./offload"
    )
    model.eval()
    
    prompt = "请解释一下量子纠缠的基本原理。"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    
    print(f"\nPrompt: {prompt}")
    print("="*60)
    
    start_time = time.time()
    
    # Standard Generation
    output = model.generate(
        input_ids, 
        max_new_tokens=MAX_NEW_TOKENS, 
        do_sample=False, # Greedy for fair comparison
        use_cache=True
    )
    
    end_time = time.time()
    
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    print("="*60)
    print(f"Generated: {generated_text}")
    print(f"Time: {end_time - start_time:.2f}s")
    print(f"Tokens: {MAX_NEW_TOKENS}")
    print(f"Speed: {MAX_NEW_TOKENS / (end_time - start_time):.2f} tokens/s")

if __name__ == "__main__":
    main()
