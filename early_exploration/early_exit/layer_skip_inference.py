import torch
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer

# 配置路径
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print(f"Loading model from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    # 使用 bfloat16 以节省显存，device_map="auto" 自动分配设备
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, 
        device_map="auto", 
        trust_remote_code=True, 
        torch_dtype=torch.bfloat16
    )
    
    # 备份完整的层列表
    # model.model.layers 是一个 ModuleList
    original_layers = model.model.layers
    total_layers = len(original_layers)
    print(f"Model loaded. Total layers: {total_layers}")

    # 测试用的 Prompt
    prompt = "1+1="
    print(f"\nPrompt: {prompt}")
    
    # 定义要测试的起始层
    # 0: 完整模型
    # 4: 跳过前4层 (0-3)，从第4层开始
    # 8: 跳过前8层
    # ...
    start_layers_to_test = [0, 2, 4, 8, 12, 16, 20, 24] 

    for start_layer in start_layers_to_test:
        print(f"\n{'='*60}")
        print(f"Testing Inference starting from Layer {start_layer}")
        print(f"(Skipping layers 0 to {start_layer-1}, using {total_layers - start_layer} layers)")
        print(f"{'='*60}")
        
        # 【核心操作】截断模型层
        # 我们直接修改 model.model.layers，使其只包含从 start_layer 开始的层
        # 这样 Embedding 的输出会直接喂给原来的第 start_layer 层
        model.model.layers = original_layers[start_layer:]
        
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        
        try:
            # 生成
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=50,       # 生成长度
                    do_sample=False,         # 使用贪婪搜索，减少随机性干扰观察
                    temperature=0.0,
                    repetition_penalty=1.1   # 稍微加点重复惩罚
                )
            
            output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            print(f"Output:\n{output_text}")
            
        except Exception as e:
            print(f"Error during generation: {e}")
        
        finally:
            # 【重要】恢复模型结构，以便下一次循环使用完整或不同的层
            model.model.layers = original_layers

    print("\nDone.")

if __name__ == "__main__":
    main()
