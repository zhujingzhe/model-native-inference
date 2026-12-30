import torch
import time
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer

# 配置
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
EXIT_THRESHOLD = 0.6  # 降低阈值以鼓励早退 (Drafting 阶段需要更激进)
GAMMA = 4             # 每次 Draft 生成多少个 token 后再验证
MAX_NEW_TOKENS = 100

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
    
    # 准备组件
    final_norm = model.model.norm
    lm_head = model.lm_head
    
    prompt = "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    
    print(f"\nPrompt: {prompt}")
    print(f"Speculative Params: Gamma={GAMMA}, Threshold={EXIT_THRESHOLD}")
    print("="*60)
    
    # 统计
    total_steps = 0
    accepted_tokens = 0
    draft_tokens_count = 0
    
    start_time = time.time()
    
    # 初始 KV Cache (Verified)
    past_key_values = None
    
    while input_ids.shape[1] < 2048 and accepted_tokens < MAX_NEW_TOKENS:
        # =================================================================
        # Phase 1: Drafting (使用 Early Exit 生成 GAMMA 个 token)
        # =================================================================
        draft_input_ids = input_ids.clone()
        draft_new_tokens = []
        
        # 我们需要一个临时的 KV Cache 用于 Draft 阶段
        # 注意：这里为了简化，我们每次 Draft 都可能需要重新计算一部分，
        # 或者我们需要深拷贝 past_key_values (这很慢)。
        # 在高效实现中，通常只维护一份 KV Cache，验证失败时回滚 (Truncate)。
        
        # 为了演示逻辑，我们这里简单处理：
        # 假设我们有一个机制可以快速回滚。在 PyTorch 简单脚本中，我们直接追加。
        
        curr_draft_kv = past_key_values # 引用当前的 verified KV
        
        for _ in range(GAMMA):
            # 准备输入 (只取最后一个 token)
            if curr_draft_kv is None:
                model_inputs = draft_input_ids
            else:
                model_inputs = draft_input_ids[:, -1:]
                
            with torch.no_grad():
                # 运行模型
                outputs = model(
                    model_inputs, 
                    past_key_values=curr_draft_kv,
                    output_hidden_states=True, 
                    use_cache=True
                )
            
            # 更新 Draft KV
            curr_draft_kv = outputs.past_key_values
            all_hidden_states = outputs.hidden_states[1:]
            
            # Early Exit 逻辑
            chosen_token_id = None
            
            # 扫描层
            for layer_idx, hidden_state in enumerate(all_hidden_states):
                # Logit Lens
                last_token_hidden = hidden_state[0, -1, :].to(final_norm.weight.device)
                normed_hidden = final_norm(last_token_hidden)
                normed_hidden = normed_hidden.to(lm_head.weight.device)
                logits = lm_head(normed_hidden)
                probs = torch.softmax(logits, dim=-1)
                top1_prob, top1_id = torch.max(probs, dim=-1)
                
                if top1_prob.item() > EXIT_THRESHOLD:
                    chosen_token_id = top1_id.item()
                    # print(f"  [Draft] Exit at layer {layer_idx} with prob {top1_prob.item():.2f}")
                    break
            
            # 如果没早退，就用最后一层
            if chosen_token_id is None:
                final_logits = outputs.logits[0, -1, :]
                chosen_token_id = torch.argmax(final_logits).item()
            
            draft_new_tokens.append(chosen_token_id)
            
            # 准备下一步
            next_token_tensor = torch.tensor([[chosen_token_id]], device=model.device)
            draft_input_ids = torch.cat([draft_input_ids, next_token_tensor], dim=1)
            
            if chosen_token_id == tokenizer.eos_token_id:
                break
        
        draft_tokens_count += len(draft_new_tokens)
        
        # =================================================================
        # Phase 2: Verification (使用完整模型验证 Draft 的 token)
        # =================================================================
        # 我们需要验证 draft_new_tokens 中的每一个。
        # 验证方法：运行 Full Model，输入是 [Original_Input + Draft_Tokens[:-1]]
        # 目标输出是 Draft_Tokens
        
        # 构造验证输入：包含所有已确认的 + Draft 的 (除了最后一个，因为最后一个还没预测下一个)
        # 实际上，我们需要计算 input_ids 后面接 draft_new_tokens 的 logits
        
        # 为了利用 KV Cache 加速验证，我们应该基于 past_key_values (Verified) 跑一次 forward
        # 输入是 draft_new_tokens (作为序列输入)
        
        if len(draft_new_tokens) == 0:
            break
            
        verify_inputs = torch.tensor([draft_new_tokens], device=model.device)
        
        with torch.no_grad():
            outputs = model(
                verify_inputs,
                past_key_values=past_key_values, # 使用 Verified KV
                use_cache=True
            )
        
        # outputs.logits 的形状是 [1, len(draft_new_tokens), vocab_size]
        # 第 i 个 logit 预测的是 draft_new_tokens[i] 之后的那个 token (即 draft_new_tokens[i+1])
        # 等等，Speculative Decoding 的验证逻辑是：
        # Model(Prefix) -> Pred_0. 比较 Pred_0 和 Draft_0?
        # 不，Draft_0 是由 Model(Prefix) 的 Early Exit 产生的。
        # 我们现在要用 Model(Prefix) 的 Full Layers 产生 True_0。
        # 然后 Model(Prefix + Draft_0) -> True_1。
        
        # 所以我们需要验证的输入其实是：
        # 1. 原始 Input 的最后一个 token (如果 past_key_values 已经包含了前面的) -> 产生 True_0
        # 2. Draft_0 -> 产生 True_1
        # 3. Draft_1 -> 产生 True_2
        
        # 但我们的 past_key_values 已经停在 Input 结束处。
        # 所以我们输入 draft_new_tokens，会得到对应位置的 Full Output。
        # Logits[0] 是基于 (Input + Draft_0) 预测 Draft_1 的吗？
        # 不，Logits[0] 是基于 (Input + Draft_0) 的输出。它应该用来预测 Draft_1 是否正确？
        # 不对。
        
        # 正确逻辑：
        # 我们已经有了 Input。
        # Draft 过程产生了 D0, D1, D2.
        # 我们需要检查 D0 是否等于 Full(Input) 的输出。
        # 我们需要检查 D1 是否等于 Full(Input + D0) 的输出。
        # 我们需要检查 D2 是否等于 Full(Input + D0 + D1) 的输出。
        
        # 所以我们需要运行 Full Model on: [Input_Last_Token (if needed), D0, D1, D2...]
        # 但 Input_Last_Token 的计算已经在上一轮 Loop 结束时完成了 (或者在初始时)。
        # 实际上，我们需要拿到 "Input 对应的 Next Token Logits"。
        # 在标准的 Speculative Decoding 中，Target Model 会并行计算 [Input + D0 + D1 + ... + D_{k-1}]
        # 输出 Logits 对应 [D0_pred, D1_pred, ..., D_k_pred]
        # 然后我们比较 D0 vs D0_pred, D1 vs D1_pred...
        
        # 这里的难点是：第一个 Draft Token D0 的验证需要 Input 的 Full Output。
        # 如果我们在上一轮循环结束时保留了 Input 的 Full Logits，就可以直接比较。
        
        # 让我们重新组织一下循环：
        # 1. 初始：运行 Full Model on Prompt，得到 Logits 和 KV。
        # 2. Loop:
        #    a. 基于当前 Logits 采样/Greedy 得到 Token T (这是 Ground Truth)。
        #       (但在 Speculative 中，我们希望 Draft 跑在前面)
        
        # 修正后的 Self-Speculative 流程：
        # 1. 拥有 Verified KV Cache 和 Last Token。
        # 2. Draft: 跑 GAMMA 步 Early Exit。得到 D0, D1, D2, D3.
        # 3. Verify: 跑 Full Model on [D0, D1, D2, D3].
        #    这会产生 4 个 Logits。
        #    Logit[-1] (对应 D3) 是预测 D4 的。
        #    Logit[0] (对应 D0) 是预测 D1 的。
        #    那 D0 谁来验证？
        #    D0 必须由 "Prompt 的 Full Output" 来验证。
        #    所以我们需要维护 "Last Full Logits"。
        
        # 让我们简化：
        # 每次 Verify 结束，我们都保留最后一个 Token 的 Full Logits。
        
        pass
    
    # 由于逻辑比较复杂，我先写一个简单的非 Speculative 的 Baseline，
    # 然后在上面改，或者直接写一个 "伪" Speculative 来验证速度。
    # 真正的 Speculative 需要精细的 KV Cache 操作。
    
    print("Implementation complexity is high for a single script. Switching to a simplified logic demonstration.")

if __name__ == "__main__":
    main()
