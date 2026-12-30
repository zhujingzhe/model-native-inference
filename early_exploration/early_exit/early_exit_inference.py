import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# 配置
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EXIT_THRESHOLD = 0.999  # 置信度阈值，超过这个值就提前退出
MAX_NEW_TOKENS = 512    # 调大限制，允许模型自然生成直到结束

def main():
    print(f"Loading model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    try:
        # 使用低内存加载选项，必要时将部分张量 offload 到磁盘（./offload）
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            offload_folder="./offload"
        )
    except RuntimeError as e:
        # 捕获 CUDA OOM 或其它加载错误，给出可操作建议
        print("Error loading model:", e)
        print("建议：\n 1) 使用 `nvidia-smi` 检查并释放占用 GPU 的进程（kill PID）。\n 2) 临时设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 或 `max_split_size_mb` 以减少碎片化。\n 3) 如无法释放显存，可禁用 CUDA 让模型在 CPU 上加载：`CUDA_VISIBLE_DEVICES='' python ./early_exit_inference.py`。\n 4) 或者将 `low_cpu_mem_usage=True` 保持并增加 `offload_folder` 可用磁盘空间。\n")
        raise
    model.eval()

    # 准备组件
    final_norm = model.model.norm
    lm_head = model.lm_head
    
    # Prompt
    prompt = """计算以下表达式 $F$ 的值，要求步骤完整且不使用高深数学工具（如Gamma函数、威尔逊定理等）：
$$
F = \frac{ \left( \int_{0}^{2} (x + 1) dx \right) \times \det\left( \begin{bmatrix} 3 & 1 \\ 1 & 1 \end{bmatrix} \right) - \text{mod}(13, 6) }{ \binom{4}{2} + \log_2 4 - \lim_{n \to \infty} \left( 1 + \frac{3}{n} \right) }
$$"""
    # 自动检测模型输入设备 (通常是 embedding 层的设备)
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        input_device = model.model.embed_tokens.weight.device
    else:
        input_device = model.device
        
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(input_device)
    
    print(f"\nPrompt: {prompt}")
    print(f"Exit Threshold: {EXIT_THRESHOLD}")
    print(f"{'='*60}")
    print(f"{'Step':<5} | {'Exit Layer':<12} | {'Prob':<10} | {'Token':<20}")
    print(f"{'-'*60}")

    generated_tokens = []
    past_key_values = None # 初始化 KV Cache

    # 自回归生成循环
    for step in range(MAX_NEW_TOKENS):
        # 1. 准备输入
        # 如果是第一步 (step=0)，我们需要输入完整的 prompt (input_ids)
        # 如果是后续步骤，我们只需要输入上一步生成的最后一个 token，并配合 past_key_values 使用
        if past_key_values is None:
            model_inputs = input_ids
        else:
            # 只取最后一个 token 作为输入，避免重复计算
            model_inputs = input_ids[:, -1:]

        # 2. 前向传播
        # use_cache=True: 启用 KV Cache，加速推理
        # output_hidden_states=True: 我们需要每一层的 hidden states 来做 Early Exit 分析
        with torch.no_grad():
            outputs = model(
                model_inputs, 
                past_key_values=past_key_values,
                output_hidden_states=True, 
                use_cache=True
            )
        
        # 更新 KV Cache 用于下一步
        past_key_values = outputs.past_key_values

        # outputs.hidden_states 是一个 tuple
        # index 0 是 Embedding 层的输出
        # index 1 是 Layer 0 的输出
        # ...
        # index N 是 Layer N-1 的输出
        # index N+1 是 Final Norm 后的输出 (某些模型包含，某些不包含，Qwen/Llama 通常 hidden_states 包含 N+1 个元素)
        
        # 我们只关心 Transformer Layers 的输出 (index 1 到 N)
        # Qwen2/3 hidden_states 长度通常是 num_layers + 1 (embedding output + layer outputs)
        all_hidden_states = outputs.hidden_states[1:] 
        
        chosen_token_id = None
        exit_layer = -1
        exit_prob = 0.0
        
        # 2. 逐层扫描 (Early Exit Logic)
        for layer_idx, hidden_state in enumerate(all_hidden_states):
            # 获取最后一个 token 的向量
            last_token_hidden = hidden_state[0, -1, :]
            
            # Logit Lens: Norm -> Head
            # 注意：这里我们对每一层都应用 Final Norm，这是 Logit Lens 的标准做法
            # 确保 tensor 在正确的设备上 (因为 device_map 可能把不同层分到不同设备)
            last_token_hidden = last_token_hidden.to(final_norm.weight.device)
            normed_hidden = final_norm(last_token_hidden)
            
            normed_hidden = normed_hidden.to(lm_head.weight.device)
            logits = lm_head(normed_hidden)
            probs = torch.softmax(logits, dim=-1)
            
            # 获取 Top-1
            top1_prob, top1_id = torch.max(probs, dim=-1)
            top1_prob = top1_prob.item()
            top1_id = top1_id.item()
            
            # 检查阈值
            if top1_prob > EXIT_THRESHOLD:
                chosen_token_id = top1_id
                exit_layer = layer_idx
                exit_prob = top1_prob
                break # 提前退出！
        
        # 获取最后一层的真实输出（用于验证和修正）
        final_logits = outputs.logits[0, -1, :]
        final_probs = torch.softmax(final_logits, dim=-1)
        final_top1_prob, final_top1_id = torch.max(final_probs, dim=-1)
        final_token_id = final_top1_id.item()

        # 3. 如果所有层都没达到阈值，使用最后一层的输出
        if chosen_token_id is None:
            # 正常流程的输出
            chosen_token_id = final_token_id
            exit_layer = len(all_hidden_states) - 1 # 标记为最后一层
            exit_prob = final_top1_prob.item()
        else:
            # 策略2：验证与修正
            # 如果 Early Exit 选出的 token 和最后一层不一样，强制修正为最后一层的 token
            # 这样可以保证上下文不崩坏，同时统计 Early Exit 的错误率
            if chosen_token_id != final_token_id:
                early_token_str = tokenizer.decode([chosen_token_id])
                final_token_str = tokenizer.decode([final_token_id])
                print(f"  [Correction] Layer {exit_layer} chose {repr(early_token_str)} ({exit_prob:.4f}), but Final Layer chose {repr(final_token_str)} ({final_top1_prob.item():.4f}). Reverting.")
                
                chosen_token_id = final_token_id
                # 注意：这里我们保留 exit_layer 的显示，以便知道这一步原本是想提前退出的
                # 但为了逻辑正确，我们使用修正后的 token 进行下一步生成

        # 4. 记录和更新
        token_str = tokenizer.decode([chosen_token_id])
        generated_tokens.append(token_str)
        
        print(f"{step:<5} | {exit_layer:<12} | {exit_prob:.4f}     | {repr(token_str):<20}")
        
        # 将新 token 加入 input_ids 用于下一步
        next_token_tensor = torch.tensor([[chosen_token_id]], device=input_ids.device)
        input_ids = torch.cat([input_ids, next_token_tensor], dim=1)
        
        # 简单的停止条件
        if chosen_token_id == tokenizer.eos_token_id:
            print("EOS reached.")
            break

    print(f"{'='*60}")
    full_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    print(f"Final Output:\n{full_text}")

if __name__ == "__main__":
    main()
