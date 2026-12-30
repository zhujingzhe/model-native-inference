import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print(f"Loading tokenizer from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    print(f"Loading model from {MODEL_PATH}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    # 存储每一层的输出
    activations = {}

    def get_activation(name):
        def hook(model, input, output):
            # output 通常是 tuple (hidden_states, ...)，我们需要 hidden_states
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            
            # 存到 CPU 以免显存爆炸
            activations[name] = hidden_states.detach().cpu()
        return hook

    print("Registering hooks...")
    # 1. 注册每一层 Transformer Block 的 hook
    # Qwen2/3 的结构通常是 model.model.layers
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(get_activation(f'layer_{i}'))
    
    # 2. 注册最终 LayerNorm 的 hook (这是进入 lm_head 之前的一步)
    # Qwen2/3 的结构通常是 model.model.norm
    if hasattr(model.model, 'norm'):
        model.model.norm.register_forward_hook(get_activation('final_norm'))
    else:
        print("Warning: model.model.norm not found!")

    # 准备输入
    prompt = """你好，欢迎使用 Qwen-3 模型。请简要介绍一下你自己。"""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    print(f"\nRunning inference with prompt: '{prompt}'")
    with torch.no_grad():
        outputs = model(**inputs)

    # 分析
    print("\n" + "="*40)
    print("Layer-wise Prediction Analysis")
    print("="*40)

    # 获取 LM Head (用于将 hidden state 映射回词表)
    lm_head = model.lm_head
    
    # 获取最后一层的 LayerNorm (Qwen2/3 通常在 lm_head 之前有一个 RMSNorm)
    # 我们需要用它来归一化每一层的输出，以便更公平地通过 lm_head 预测
    # 虽然中间层直接过 final_norm + lm_head 并不完全符合训练时的路径（中间层没经过后续层的变换），
    # 但这是 Logit Lens 技术中的标准做法，用于探测中间层包含的语义信息。
    final_norm = model.model.norm

    num_layers = len(model.model.layers)
    
    # 存储每一层的预测结果
    layer_predictions = []

    print(f"\nAnalyzing predictions for the last token position...")
    print(f"{'Layer':<10} | {'Top-1 Token':<20} | {'Prob':<10} | {'Entropy':<10} | {'Rank of Final Token':<20}")
    print("-" * 85)

    # 获取最终层的预测结果作为基准
    final_logits = outputs.logits[0, -1, :]
    final_probs = torch.softmax(final_logits, dim=-1)
    final_top1_id = torch.argmax(final_logits).item()
    final_top1_token = tokenizer.decode([final_top1_id])
    
    for i in range(num_layers):
        layer_key = f'layer_{i}'
        if layer_key in activations:
            # 获取该层最后一个 token 的 hidden state
            # Shape: (1, seq_len, hidden_size) -> (hidden_size,)
            hidden_state = activations[layer_key][0, -1, :].to(DEVICE)
            
            # Logit Lens 核心操作: 
            # 1. Apply Final Norm (尝试模拟进入 lm_head 前的状态)
            # 2. Apply LM Head
            normalized_hidden = final_norm(hidden_state)
            logits = lm_head(normalized_hidden)
            
            probs = torch.softmax(logits, dim=-1)
            
            # 1. Top-1 预测
            top1_id = torch.argmax(logits).item()
            top1_token = tokenizer.decode([top1_id])
            top1_prob = probs[top1_id].item()
            
            # 2. 信息熵 (衡量预测的不确定性)
            entropy = -torch.sum(probs * torch.log(probs + 1e-9)).item()
            
            # 3. 最终层预测 token 在当前层的排名
            # (看看当前层是否已经给最终结果分配了高概率)
            # argsort 是升序，所以反转后找索引
            sorted_indices = torch.argsort(logits, descending=True)
            rank_of_final = (sorted_indices == final_top1_id).nonzero(as_tuple=True)[0].item()
            
            print(f"{i:<10} | {repr(top1_token):<20} | {top1_prob:.4f}     | {entropy:.4f}     | {rank_of_final:<20}")
            
            layer_predictions.append({
                "layer": i,
                "top1_token": top1_token,
                "top1_prob": top1_prob,
                "entropy": entropy,
                "rank_of_final": rank_of_final
            })

    print("-" * 85)
    print(f"Final Model Prediction: {repr(final_top1_token)}")

if __name__ == "__main__":
    main()
