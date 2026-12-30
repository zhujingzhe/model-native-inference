import torch
import json
import os
import time
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# 配置
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
DATA_DIR = "/data1/workspace/jingzhe/LLM/LLM-Inference/early_exploration/parallel_framework/data"
OUTPUT_DIR = "/data1/workspace/jingzhe/LLM/LLM-Inference/early_exploration/parallel_framework/results"
EXIT_THRESHOLD = 0.999
MAX_NEW_TOKENS = 100  # 限制生成长度，加快评测速度

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_data(difficulty):
    filepath = os.path.join(DATA_DIR, f"dataset_{difficulty}.json")
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def evaluate_model(model, tokenizer, dataset, difficulty):
    results = []
    
    # 准备组件
    final_norm = model.model.norm
    lm_head = model.lm_head
    
    print(f"Evaluating {difficulty} dataset ({len(dataset)} samples)...")
    
    for sample in tqdm(dataset):
        prompt = sample['prompt']
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        
        past_key_values = None
        generated_tokens = []
        
        # Token-level statistics for this sample
        sample_stats = {
            "id": sample['id'],
            "difficulty": difficulty,
            "total_tokens": 0,
            "early_exit_tokens": 0,
            "saved_layers_sum": 0,
            "total_layers_sum": 0,
            "correct_early_exits": 0, # Early exit matches final layer
            "tokens": []
        }
        
        for step in range(MAX_NEW_TOKENS):
            # 1. 准备输入
            if past_key_values is None:
                model_inputs = input_ids
            else:
                model_inputs = input_ids[:, -1:]

            # 2. 前向传播
            with torch.no_grad():
                outputs = model(
                    model_inputs, 
                    past_key_values=past_key_values,
                    output_hidden_states=True, 
                    use_cache=True
                )
            
            past_key_values = outputs.past_key_values
            all_hidden_states = outputs.hidden_states[1:] # Skip embedding layer
            total_layers = len(all_hidden_states)
            
            # 获取最后一层的真实输出（作为 Ground Truth）
            final_logits = outputs.logits[0, -1, :]
            final_probs = torch.softmax(final_logits, dim=-1)
            final_top1_prob, final_top1_id = torch.max(final_probs, dim=-1)
            final_token_id = final_top1_id.item()
            
            chosen_token_id = None
            exit_layer = -1
            exit_prob = 0.0
            
            # 3. 逐层扫描 (Early Exit Logic)
            for layer_idx, hidden_state in enumerate(all_hidden_states):
                last_token_hidden = hidden_state[0, -1, :]
                
                # Logit Lens
                last_token_hidden = last_token_hidden.to(final_norm.weight.device)
                normed_hidden = final_norm(last_token_hidden)
                normed_hidden = normed_hidden.to(lm_head.weight.device)
                logits = lm_head(normed_hidden)
                probs = torch.softmax(logits, dim=-1)
                
                top1_prob, top1_id = torch.max(probs, dim=-1)
                
                if top1_prob.item() > EXIT_THRESHOLD:
                    chosen_token_id = top1_id.item()
                    exit_layer = layer_idx
                    exit_prob = top1_prob.item()
                    break
            
            # 统计数据
            is_early_exit = (chosen_token_id is not None)
            if not is_early_exit:
                chosen_token_id = final_token_id
                exit_layer = total_layers - 1
                exit_prob = final_top1_prob.item()
            
            # 记录 Token 粒度信息
            token_str = tokenizer.decode([chosen_token_id])
            is_match = (chosen_token_id == final_token_id)
            
            # 修正逻辑：为了保证生成质量，我们始终使用 Final Token 进行下一步
            # 但我们在统计中记录 Early Exit 的表现
            next_token_id = final_token_id 
            
            sample_stats["total_tokens"] += 1
            sample_stats["total_layers_sum"] += total_layers
            sample_stats["saved_layers_sum"] += (total_layers - (exit_layer + 1))
            
            if is_early_exit:
                sample_stats["early_exit_tokens"] += 1
                if is_match:
                    sample_stats["correct_early_exits"] += 1
            
            sample_stats["tokens"].append({
                "step": step,
                "token": token_str,
                "exit_layer": exit_layer,
                "prob": exit_prob,
                "is_early_exit": is_early_exit,
                "is_match": is_match,
                "final_token": tokenizer.decode([final_token_id])
            })
            
            # 准备下一步输入
            next_token_tensor = torch.tensor([[next_token_id]], device=input_ids.device)
            input_ids = torch.cat([input_ids, next_token_tensor], dim=1)
            
            if next_token_id == tokenizer.eos_token_id:
                break
        
        results.append(sample_stats)
        
    return results

def main():
    ensure_dir(OUTPUT_DIR)
    
    print(f"Loading model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            offload_folder="./offload"
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.eval()
    
    # 自动检测输入设备
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        input_device = model.model.embed_tokens.weight.device
    else:
        input_device = model.device
    print(f"Model loaded on {input_device}")

    all_results = []
    
    for difficulty in ["easy", "medium", "hard"]:
        try:
            dataset = load_data(difficulty)
            results = evaluate_model(model, tokenizer, dataset, difficulty)
            all_results.extend(results)
        except Exception as e:
            print(f"Error evaluating {difficulty} dataset: {e}")

    # 汇总分析
    df_data = []
    for res in all_results:
        avg_exit_layer = sum(t['exit_layer'] for t in res['tokens']) / res['total_tokens'] if res['total_tokens'] > 0 else 0
        save_ratio = res['saved_layers_sum'] / res['total_layers_sum'] if res['total_layers_sum'] > 0 else 0
        early_exit_rate = res['early_exit_tokens'] / res['total_tokens'] if res['total_tokens'] > 0 else 0
        accuracy = res['correct_early_exits'] / res['early_exit_tokens'] if res['early_exit_tokens'] > 0 else 0
        
        df_data.append({
            "id": res['id'],
            "difficulty": res['difficulty'],
            "total_tokens": res['total_tokens'],
            "avg_exit_layer": avg_exit_layer,
            "save_ratio": save_ratio,
            "early_exit_rate": early_exit_rate,
            "early_exit_accuracy": accuracy
        })
    
    df = pd.DataFrame(df_data)
    
    # 保存详细结果
    csv_path = os.path.join(OUTPUT_DIR, "evaluation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nDetailed results saved to {csv_path}")
    
    # 打印汇总报告
    print("\n" + "="*50)
    print("Evaluation Summary")
    print("="*50)
    
    summary = df.groupby("difficulty").agg({
        "avg_exit_layer": "mean",
        "save_ratio": "mean",
        "early_exit_rate": "mean",
        "early_exit_accuracy": "mean",
        "total_tokens": "sum"
    })
    
    print(summary)
    print("="*50)
    
    # 保存汇总报告
    summary_path = os.path.join(OUTPUT_DIR, "summary_report.csv")
    summary.to_csv(summary_path)
    print(f"Summary report saved to {summary_path}")

if __name__ == "__main__":
    main()
