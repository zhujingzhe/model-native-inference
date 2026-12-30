import torch
import time
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

# 配置
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
EXIT_THRESHOLD = 0.99
GAMMA = 4
MAX_NEW_TOKENS = 100

def fork_dynamic_cache(cache):
    """
    创建一个 DynamicCache 的浅拷贝。
    新的 Cache 共享已有的 Key/Value Tensors，但拥有独立的 List 容器。
    这样后续的 Append 操作不会影响原始 Cache。
    """
    if cache is None:
        return None
    
    # 检查是否是 DynamicCache (Qwen3 通常使用)
    if hasattr(cache, 'key_cache') and hasattr(cache, 'value_cache'):
        new_cache = DynamicCache()
        # 浅拷贝 List
        new_cache.key_cache = list(cache.key_cache)
        new_cache.value_cache = list(cache.value_cache)
        # 复制其他可能需要的属性 (如 _seen_tokens)
        if hasattr(cache, '_seen_tokens'):
            new_cache._seen_tokens = cache._seen_tokens
        return new_cache
    
    # 如果是 Tuple (Legacy)，Tuple 本身不可变，直接返回即可
    # 因为 model forward 会返回新的 tuple
    return cache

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
    
    final_norm = model.model.norm
    lm_head = model.lm_head
    
    prompt = "请解释一下量子纠缠的基本原理，并给出一个通俗易懂的例子。"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    
    print(f"\nPrompt: {prompt}")
    print(f"Speculative Params: Gamma={GAMMA}, Threshold={EXIT_THRESHOLD}")
    print("="*60)
    
    # Warmup & Initial KV
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)
    
    past_key_values = outputs.past_key_values
    next_token_logits = outputs.logits[:, -1, :]
    
    total_accepted = 0
    total_drafted = 0
    start_time = time.time()
    
    generated_ids = []
    
    while len(generated_ids) < MAX_NEW_TOKENS:
        curr_input_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        
        # =================================================================
        # Phase 1: Drafting (Speculative Generation)
        # =================================================================
        # 关键点：我们使用一个临时的 KV Cache (draft_kv) 进行 Draft。
        # 原始的 past_key_values (verified_kv) 保持不变，直到验证通过。
        
        # Fork KV Cache
        # 注意：DynamicCache 的 append 是 in-place 的，所以我们需要浅拷贝容器。
        draft_kv = fork_dynamic_cache(past_key_values)
        
        draft_input = curr_input_ids
        early_tokens = []
        full_logits_list = []
        
        for _ in range(GAMMA):
            with torch.no_grad():
                outputs = model(
                    draft_input, 
                    past_key_values=draft_kv, 
                    output_hidden_states=True, 
                    use_cache=True
                )
            
            # 更新 draft_kv (如果是 tuple 模式，outputs.past_key_values 是新的；如果是 DynamicCache，它是引用)
            # 由于我们 fork 了 DynamicCache，这里的 in-place update 只会影响 draft_kv 的 list，
            # 而不会影响 past_key_values 的 list。
            # (前提是 DynamicCache.update 是 append 到 list，而不是修改 list 中的 tensor)
            # DynamicCache.update 确实是 append。
            
            draft_kv = outputs.past_key_values
            
            # Store Full Model Logits for Verification
            full_logits_list.append(outputs.logits[:, -1, :])
            
            # Early Exit Logic
            all_hidden_states = outputs.hidden_states[1:]
            chosen_token_id = None
            
            for layer_idx, hidden_state in enumerate(all_hidden_states):
                last_token_hidden = hidden_state[0, -1, :].to(final_norm.weight.device)
                normed_hidden = final_norm(last_token_hidden)
                normed_hidden = normed_hidden.to(lm_head.weight.device)
                logits = lm_head(normed_hidden)
                probs = torch.softmax(logits, dim=-1)
                
                if torch.max(probs).item() > EXIT_THRESHOLD:
                    chosen_token_id = torch.argmax(probs).item()
                    break
            
            # Fallback to Full Model if no early exit
            if chosen_token_id is None:
                chosen_token_id = torch.argmax(outputs.logits[0, -1, :]).item()
            
            early_tokens.append(chosen_token_id)
            draft_input = torch.tensor([[chosen_token_id]], device=model.device)
            
            if chosen_token_id == tokenizer.eos_token_id:
                break
        
        total_drafted += len(early_tokens)
        
        # =================================================================
        # Phase 2: Verification
        # =================================================================
        n_matches = 0
        for i in range(len(early_tokens)):
            full_token_id = torch.argmax(full_logits_list[i]).item()
            early_token_id = early_tokens[i]
            
            if full_token_id == early_token_id:
                n_matches += 1
            else:
                break
        
        # =================================================================
        # Phase 3: Update State (Accept/Reject)
        # =================================================================
        
        # 1. Accept curr_input_ids (这是上一步验证过的)
        generated_ids.append(curr_input_ids.item())
        
        # 2. Accept matched drafts
        generated_ids.extend(early_tokens[:n_matches])
        
        total_accepted += (n_matches + 1)
        print(f"Step: Drafted {len(early_tokens)}, Accepted {n_matches}. Text: {tokenizer.decode(generated_ids[-10:])}")
        
        if generated_ids[-1] == tokenizer.eos_token_id:
            break
            
        # 3. Update KV Cache and Next Logits
        if n_matches == len(early_tokens):
            # Case A: All Drafts Accepted (Perfect Match)
            # 我们直接使用 draft_kv 作为新的 verified kv
            # 因为 draft_kv 包含了 [curr, draft_1, ..., draft_k] 的所有计算结果
            past_key_values = draft_kv
            next_token_logits = full_logits_list[-1]
            
        else:
            # Case B: Mismatch at index `n_matches`
            # 我们需要接受 [curr, draft_0, ..., draft_{n_matches-1}]
            # 并且我们需要计算正确的 token (correction)
            
            # 正确的 token 是 full_logits_list[n_matches] 的 argmax
            correct_token_id = torch.argmax(full_logits_list[n_matches]).item()
            generated_ids.append(correct_token_id)
            
            # 关键点：我们如何更新 KV Cache？
            # 我们不能直接用 draft_kv，因为它包含了错误的 token (draft_{n_matches} 及之后)
            # 我们也不能用原始的 past_key_values，因为它只包含 curr 之前的。
            
            # 我们需要一个 KV Cache，它包含 [curr, draft_0, ..., draft_{n_matches-1}]
            # 幸运的是，draft_kv 的结构是 List[Tensor]。
            # 我们可以通过切片 (Slicing) draft_kv 来得到正确的部分！
            
            # draft_kv 包含了 1 (curr) + GAMMA (drafts) 个新 token 的 KV。
            # 我们只需要前 1 + n_matches 个。
            
            # 获取原始长度 (verified length)
            # 假设 past_key_values 是 DynamicCache
            if hasattr(past_key_values, 'get_seq_length'):
                original_len = past_key_values.get_seq_length()
            else:
                # Fallback for tuple
                original_len = past_key_values[0][0].shape[2]
                
            # 计算目标长度
            target_len = original_len + 1 + n_matches # +1 for curr
            
            # 对 draft_kv 进行裁剪
            # 注意：draft_kv 已经是 DynamicCache 对象
            if hasattr(draft_kv, 'crop'):
                draft_kv.crop(target_len)
                past_key_values = draft_kv
            elif hasattr(draft_kv, 'key_cache'):
                # 手动裁剪
                for i in range(len(draft_kv.key_cache)):
                    draft_kv.key_cache[i] = draft_kv.key_cache[i][:, :, :target_len, :]
                    draft_kv.value_cache[i] = draft_kv.value_cache[i][:, :, :target_len, :]
                past_key_values = draft_kv
            else:
                # Tuple case
                new_past = []
                for layer_past in draft_kv:
                    k, v = layer_past
                    new_past.append((k[:, :, :target_len, :], v[:, :, :target_len, :]))
                past_key_values = tuple(new_past)
            
            # 现在 past_key_values 是最新的且正确的。
            # 我们还需要计算 correct_token_id 之后的 logits，以便下一轮使用。
            # 输入: correct_token_id
            
            with torch.no_grad():
                corr_input = torch.tensor([[correct_token_id]], device=model.device)
                outputs = model(corr_input, past_key_values=past_key_values, use_cache=True)
            
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]

    end_time = time.time()
    print("="*60)
    print(f"Generated: {tokenizer.decode(generated_ids)}")
    print(f"Time: {end_time - start_time:.2f}s")
    print(f"Tokens: {len(generated_ids)}")
    print(f"Speed: {len(generated_ids) / (end_time - start_time):.2f} tokens/s")
    print(f"Acceptance Rate: {total_accepted / (total_drafted + 1e-6):.2f}")

if __name__ == "__main__":
    main()
