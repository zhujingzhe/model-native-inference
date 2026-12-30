import torch
from transformers import AutoModelForCausalLM
from clean_model import CleanQwen3ForCausalLM

def load_hf_weights(clean_model, hf_model_path):
    print(f"Loading HF model from {hf_model_path} to extract weights...")
    # Load HF model to CPU to save GPU memory, we only need weights
    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_model_path, 
        device_map="cpu", 
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    
    print("Copying weights to CleanQwen3...")
    
    # 1. Embeddings
    clean_model.model.embed_tokens.weight.data.copy_(hf_model.model.embed_tokens.weight.data)
    
    # 2. Layers
    for i, clean_layer in enumerate(clean_model.model.layers):
        hf_layer = hf_model.model.layers[i]
        
        # Attention
        clean_layer.self_attn.q_proj.weight.data.copy_(hf_layer.self_attn.q_proj.weight.data)
        if hf_layer.self_attn.q_proj.bias is not None:
            clean_layer.self_attn.q_proj.bias.data.copy_(hf_layer.self_attn.q_proj.bias.data)
        
        clean_layer.self_attn.k_proj.weight.data.copy_(hf_layer.self_attn.k_proj.weight.data)
        if hf_layer.self_attn.k_proj.bias is not None:
            clean_layer.self_attn.k_proj.bias.data.copy_(hf_layer.self_attn.k_proj.bias.data)
        
        clean_layer.self_attn.v_proj.weight.data.copy_(hf_layer.self_attn.v_proj.weight.data)
        if hf_layer.self_attn.v_proj.bias is not None:
            clean_layer.self_attn.v_proj.bias.data.copy_(hf_layer.self_attn.v_proj.bias.data)
        
        clean_layer.self_attn.o_proj.weight.data.copy_(hf_layer.self_attn.o_proj.weight.data)
        # o_proj usually has no bias
        
        # Q/K Norms
        clean_layer.self_attn.q_norm.weight.data.copy_(hf_layer.self_attn.q_norm.weight.data)
        clean_layer.self_attn.k_norm.weight.data.copy_(hf_layer.self_attn.k_norm.weight.data)
        
        # MLP
        clean_layer.mlp.gate_proj.weight.data.copy_(hf_layer.mlp.gate_proj.weight.data)
        clean_layer.mlp.up_proj.weight.data.copy_(hf_layer.mlp.up_proj.weight.data)
        clean_layer.mlp.down_proj.weight.data.copy_(hf_layer.mlp.down_proj.weight.data)
        
        # Layer Norms
        clean_layer.input_layernorm.weight.data.copy_(hf_layer.input_layernorm.weight.data)
        clean_layer.post_attention_layernorm.weight.data.copy_(hf_layer.post_attention_layernorm.weight.data)
        
    # 3. Final Norm & Head
    clean_model.model.norm.weight.data.copy_(hf_model.model.norm.weight.data)
    clean_model.lm_head.weight.data.copy_(hf_model.lm_head.weight.data)
    
    print("Weights loaded successfully.")
    del hf_model
    torch.cuda.empty_cache()
    
    return clean_model
