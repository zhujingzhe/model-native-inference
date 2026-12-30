from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cpu")

print(f"Model rotary: {model.model.rotary_emb}")
print(f"Layer 0 rotary: {getattr(model.model.layers[0].self_attn, 'rotary_emb', 'None')}")

if hasattr(model.model.layers[0].self_attn, 'rotary_emb'):
    print(f"Layer 0 rotary dim: {model.model.layers[0].self_attn.rotary_emb.dim}")

print(f"Model rotary inv_freq shape: {model.model.rotary_emb.inv_freq.shape}")
