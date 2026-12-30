import torch
from transformers import AutoModelForCausalLM
from clean_model import CleanQwen3ForCausalLM

def load_hf_weights(clean_model, hf_model_path):
    print(f"Loading HF model from {hf_model_path} to extract weights...")
    # 将 HF 模型权重加载到 GPU，方便直接拷贝
    target_device = clean_model.model.embed_tokens.weight.device
    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_model_path,
        device_map={"": str(target_device)},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    
    print("Copying weights to CleanQwen3...")
    
    # 1. 词嵌入层
    clean_model.model.embed_tokens.weight.data.copy_(hf_model.model.embed_tokens.weight.data)
    
    # 2. Transformer 层
    for i, clean_layer in enumerate(clean_model.model.layers):
        hf_layer = hf_model.model.layers[i]
        
        # 注意力部分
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
        # o_proj 通常没有偏置
        
        # Q/K 规范化参数
        clean_layer.self_attn.q_norm.weight.data.copy_(hf_layer.self_attn.q_norm.weight.data)
        clean_layer.self_attn.k_norm.weight.data.copy_(hf_layer.self_attn.k_norm.weight.data)
        
        # MLP 中间层
        clean_layer.mlp.gate_proj.weight.data.copy_(hf_layer.mlp.gate_proj.weight.data)
        clean_layer.mlp.up_proj.weight.data.copy_(hf_layer.mlp.up_proj.weight.data)
        clean_layer.mlp.down_proj.weight.data.copy_(hf_layer.mlp.down_proj.weight.data)
        
        # 层归一化参数
        clean_layer.input_layernorm.weight.data.copy_(hf_layer.input_layernorm.weight.data)
        clean_layer.post_attention_layernorm.weight.data.copy_(hf_layer.post_attention_layernorm.weight.data)
        
    # 3. 最终 Norm 与 LM 头
    clean_model.model.norm.weight.data.copy_(hf_model.model.norm.weight.data)
    clean_model.lm_head.weight.data.copy_(hf_model.lm_head.weight.data)
    
    print("Weights loaded successfully.")
    del hf_model
    torch.cuda.empty_cache()
    
    return clean_model
