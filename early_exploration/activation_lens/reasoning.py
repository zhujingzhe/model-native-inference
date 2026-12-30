import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# ================= 配置区域 =================
# 必须与 train.py 保持一致
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
CUTOFF_RATIO = 0.8  # 修改为 0.8 以匹配 layer 18
PROBE_WEIGHT_PATH = "probe_layer_28_step_20000.pth" # 指定具体的权重文件
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ===========================================

class TruncatedModelWithProbe(nn.Module):
    def __init__(self, base_model, cutoff_layer_idx):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        
        # --- 物理截断模型 ---
        total_layers = len(base_model.model.layers)
        print(f"Original layers: {total_layers}. Cutting off at layer: {cutoff_layer_idx}")
        base_model.model.layers = base_model.model.layers[:cutoff_layer_idx]
        
        # --- 新建线性探针 (Probe) ---
        # 必须与 train.py 中的结构保持一致 (MLP)
        self.probe = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False),
            nn.ReLU(),
            nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        )
        # 确保 probe 的数据类型与 base_model 一致
        self.probe.to(base_model.dtype)

    def forward(self, input_ids):
        # 1. 跑截断后的 Base Model
        outputs = self.base_model.model(input_ids, output_hidden_states=False)
        last_hidden_state = outputs.last_hidden_state
        
        # 2. 跑线性探针
        logits = self.probe(last_hidden_state)
        return logits

def load_model_and_tokenizer():
    print(f"Loading tokenizer from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model from {MODEL_PATH}...")
    # 同样先加载到 CPU，避免自动分配问题
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True,
    )

    # 计算截断层数
    total_layers = base_model.config.num_hidden_layers
    cutoff_idx = int(total_layers * CUTOFF_RATIO)
    
    # 构建模型
    model = TruncatedModelWithProbe(base_model, cutoff_idx)
    
    # 加载 Probe 权重
    # 优先使用配置的路径，如果不存在则回退到默认命名
    if os.path.exists(PROBE_WEIGHT_PATH):
        probe_path = PROBE_WEIGHT_PATH
    else:
        probe_path = f"probe_layer_{cutoff_idx}.pth"

    if os.path.exists(probe_path):
        print(f"Loading probe weights from {probe_path}...")
        model.probe.load_state_dict(torch.load(probe_path, map_location="cpu"))
    else:
        print(f"Warning: Probe weights not found at {probe_path}! Using random weights.")

    # 移动到 GPU
    print(f"Moving model to {DEVICE}...")
    model.to(DEVICE)
    model.eval() # 切换到评估模式
    
    return model, tokenizer

def generate(model, tokenizer, prompt, max_new_tokens=50):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_ids = inputs["input_ids"]
    
    print(f"Generating...", end="", flush=True)
    
    # 简单的贪婪搜索
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(input_ids)
            # 取最后一个 token 的 logits
            next_token_logits = logits[:, -1, :]
            # 贪婪采样
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(0)
            
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            # 遇到结束符停止
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    print("Done.")
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)

def main():
    model, tokenizer = load_model_and_tokenizer()
    
    print("\n" + "="*30)
    print("Model loaded. Enter your text to generate (Ctrl+C to exit).")
    print("="*30 + "\n")
    
    while True:
        try:
            prompt = input("Input: ")
            if not prompt:
                continue
                
            response = generate(model, tokenizer, prompt)
            print(f"\nOutput:\n{response}\n")
            print("-" * 20)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
