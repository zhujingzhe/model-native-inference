import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import defaultdict
import numpy as np

# ----------------------------
# 1. 加载模型和 tokenizer
# ----------------------------
model_name = "/data1/hf_models/Qwen3-14B"  # 替换为实际路径或 HF 名称
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
model.eval()

num_layers = model.config.num_hidden_layers  # 应该是 40
intermediate_size = model.config.intermediate_size  # 应该是 17408

# 存储 hook 得到的激活
activations = defaultdict(list)  # key: layer_idx, value: list of [batch_size, seq_len, intermediate_size]

# ----------------------------
# 2. 注册 forward hook
# ----------------------------
def get_activation_hook(layer_idx):
    def hook(module, input, output):
        # output shape: (batch_size, seq_len, intermediate_size)
        # 我们取 gate_proj 的输出（即 SiLU 前的激活）
        # 注意：Qwen3MLP 的 forward 是: self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        # 所以 input[0] 就是 x，但我们无法直接拿到 gate_proj(x)
        # 更可靠的方式：hook gate_proj 的输出
        pass
    return hook

# 更好的方式：直接 hook gate_proj 的输出
hooks = []
for layer_idx in range(num_layers):
    def make_hook(l):
        def hook(module, input, output):
            # output: (batch_size, seq_len, intermediate_size)
            activations[l].append(output.detach().cpu())  # 移到 CPU 节省内存
        return hook
    hook_handle = model.model.layers[l].mlp.gate_proj.register_forward_hook(make_hook(layer_idx))
    hooks.append(hook_handle)

# ----------------------------
# 3. 准备输入样本
# ----------------------------
prompts = [
    "Explain quantum computing in simple terms.",
    "Write a Python function to compute Fibonacci numbers.",
    "What is the capital of France?",
    # ... 添加更多样本，共 M 个
]
M = len(prompts)

# Tokenize（不加特殊 token，不截断）
inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False, add_special_tokens=False)
input_ids = inputs.input_ids.to(model.device)
attention_mask = inputs.attention_mask.to(model.device)

# ----------------------------
# 4. 前向传播（触发 hook）
# ----------------------------
with torch.no_grad():
    _ = model(input_ids=input_ids, attention_mask=attention_mask)

# 清理 hooks
for h in hooks:
    h.remove()

# ----------------------------
# 5. 构建激活矩阵 A (N x M)
# ----------------------------
N = num_layers * intermediate_size  # 总神经元数
A = np.zeros((N, M), dtype=np.float32)

print(f"Total neurons N = {N}, Samples M = {M}")

# 遍历每个样本
for sample_idx in range(M):
    seq_len = attention_mask[sample_idx].sum().item()  # 实际 token 数（不含 padding）
    
    neuron_offset = 0
    for layer in range(num_layers):
        # 获取该样本、该层的激活: [seq_len, intermediate_size]
        act = activations[layer][sample_idx][:seq_len, :]  # shape: (seq_len, intermediate_size)
        
        # 计算该样本上，每个神经元的平均绝对激活
        mean_abs_act = torch.mean(torch.abs(act.float()), dim=0).numpy()  # shape: (intermediate_size,)
        
        # 填入大矩阵 A
        start = neuron_offset
        end = neuron_offset + intermediate_size
        A[start:end, sample_idx] = mean_abs_act
        
        neuron_offset = end

# ----------------------------
# 6. 对每个神经元做 z-score 归一化（按行）
# ----------------------------
print("Applying z-score normalization per neuron...")
A_mean = np.mean(A, axis=1, keepdims=True)   # (N, 1)
A_std = np.std(A, axis=1, keepdims=True)     # (N, 1)
# 避免除零
A_std[A_std == 0] = 1.0
A = (A - A_mean) / A_std

# 现在 A 就是论文中定义的激活矩阵！
print("Activation matrix A shape:", A.shape)  # (696320, M)

# 可选：保存
# np.save("activation_matrix.npy", A)