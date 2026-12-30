import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, load_from_disk
from torch.utils.data import DataLoader
from tqdm import tqdm

# ================= 配置区域 =================
MODEL_PATH = "/data1/workspace/jingzhe/models/Qwen3-8B"  # 保持原模型位置，避免目录迁移改变相对路径
CUTOFF_RATIO = 0.9                    # 只保留前 50% 的层
BATCH_SIZE = 4                        # 根据显存调整
SEQ_LEN = 128                         # 简单文本不需要太长
LEARNING_RATE = 1e-3                  # 提高学习率，MLP 需要更大的步长
MAX_STEPS = 20000                     # 使用流式训练，设置最大步数（例如 2万步）
SAVE_STEPS = 2000                     # 每 2000 步保存一次
DATASET_DIR = "./dataset/fineweb-edu-sample"  # 本地数据集保存路径
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ===========================================

class TruncatedModelWithProbe(nn.Module):
    def __init__(self, base_model, cutoff_layer_idx):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        
        # --- 核心操作：物理截断模型 ---
        # Qwen 的层通常存储在 base_model.model.layers 中
        # 我们直接切片，丢弃后面的层，释放显存
        total_layers = len(base_model.model.layers)
        print(f"Original layers: {total_layers}. Cutting off at layer: {cutoff_layer_idx}")
        
        base_model.model.layers = base_model.model.layers[:cutoff_layer_idx]
        
        # 冻结 Base Model 所有参数
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        # --- 新建探针 (Probe) ---
        # 升级为 MLP: Linear -> ReLU -> Linear
        # 简单的线性层可能无法完全解码中间层的抽象特征，MLP 效果通常更好
        self.probe = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False),
            nn.ReLU(),
            nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        )
        # 确保 probe 的数据类型与 base_model 一致 (bfloat16)
        self.probe.to(base_model.dtype)
        
        # --- 初始化 ---
        # 对于 MLP，最后一层可以用 lm_head 初始化，第一层保持随机或用 Identity 初始化
        if hasattr(base_model, "lm_head"):
            print("Initializing probe output layer with original lm_head weights...")
            with torch.no_grad():
                # self.probe[2] 是 MLP 的最后一层
                self.probe[2].weight.copy_(base_model.lm_head.weight)
        else:
            print("Warning: lm_head not found, using random initialization.")
        # torch.nn.init.normal_(self.probe.weight, std=0.02)

    def forward(self, input_ids):
        # 1. 跑截断后的 Base Model
        # 我们直接调用内部的 transformer (base_model.model)，跳过原来的 lm_head
        # 这样返回的就是 BaseModelOutputWithPast，包含 last_hidden_state
        outputs = self.base_model.model(input_ids, output_hidden_states=False)
        
        # base_model.model 的输出通常是 (batch, seq, hidden)
        last_hidden_state = outputs.last_hidden_state
        
        # 2. 跑线性探针
        logits = self.probe(last_hidden_state)
        return logits

def get_simple_dataset(tokenizer, seq_len):
    """
    加载 FineWeb-Edu 数据集 (sample-10BT)，使用流式加载 (Streaming)。
    这样可以立即开始训练，无需等待漫长的预处理，也不占用大量磁盘空间。
    """
    # 检查是否有手动下载的 parquet 文件
    local_parquet_dir = "./dataset/fineweb-edu-download/sample/10BT"
    if os.path.exists(local_parquet_dir):
        print(f"Loading dataset from local parquet files: {local_parquet_dir} (Streaming)...")
        data_files = os.path.join(local_parquet_dir, "*.parquet")
        # streaming=True 返回 IterableDataset
        dataset = load_dataset("parquet", data_files=data_files, split="train", streaming=True)
    else:
        print("Loading FineWeb-Edu dataset (sample-10BT) from Hugging Face (Streaming)...")
        dataset = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    
    # 打乱数据 (buffer_size 越大越随机，但占用内存越多)
    dataset = dataset.shuffle(buffer_size=10000, seed=42)

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=seq_len, padding="max_length")

    # 流式处理：使用 map 处理每个样本
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text", "id", "dump", "url", "date", "file_path", "language", "language_score", "token_count", "score", "int_score"])
    
    # IterableDataset 需要手动设置格式（通常不需要 set_format("torch")，DataLoader 会处理）
    # 但为了保险，我们让它返回 torch tensor
    tokenized_datasets = tokenized_datasets.with_format("torch")
    
    return tokenized_datasets

def main():
    # 1. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 加载模型 (先加载完整的，为了方便，用 bfloat16)
    # 注意：为了避免多卡自动分配(device_map="auto")导致手动截断后出现设备不一致错误，
    # 我们先加载到 CPU，截断后再统一移动到 GPU。
    print(f"Loading base model from {MODEL_PATH}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True,
        # device_map="auto" # 移除自动分配，避免 accelerate 钩子干扰
    )

    # 计算截断层数
    total_layers = base_model.config.num_hidden_layers
    cutoff_idx = int(total_layers * CUTOFF_RATIO)
    
    # 3. 构建截断模型 + 探针
    model = TruncatedModelWithProbe(base_model, cutoff_idx).to(DEVICE)
    
    # 4. 准备数据 (Streaming)
    train_dataset = get_simple_dataset(tokenizer, SEQ_LEN)
    # IterableDataset 不能 shuffle (已经在 dataset 层面 shuffle 了)，也不能设置 num_workers > 0 (除非处理好分片)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE)

    # 5. 优化器 (只训练 probe)
    optimizer = torch.optim.AdamW(model.probe.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    # 6. 训练循环
    print(f"Start training Probe on top of Layer {cutoff_idx}...")
    print(f"Total steps: {MAX_STEPS}")
    model.train() 
    
    step_count = 0
    progress_bar = tqdm(total=MAX_STEPS, desc="Training")
    
    # 无限循环迭代器，直到达到 MAX_STEPS
    for batch in train_loader:
        input_ids = batch["input_ids"].to(DEVICE)
        
        # Forward
        logits = model(input_ids) # (Batch, Seq, Vocab)
        
        # Shift logits and labels for Next Token Prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        
        loss = loss_fn(shift_logits.view(-1, model.config.vocab_size), shift_labels.view(-1))
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        step_count += 1
        progress_bar.update(1)
        progress_bar.set_description(f"Step {step_count} Loss: {loss.item():.4f}")

        # 定期保存
        if step_count % SAVE_STEPS == 0:
            save_path = f"probe_layer_{cutoff_idx}_step_{step_count}.pth"
            torch.save(model.probe.state_dict(), save_path)
            print(f"\nStep {step_count} saved to {save_path}")

        if step_count >= MAX_STEPS:
            break

    # 7. 保存最终权重
    final_save_path = f"probe_layer_{cutoff_idx}_final.pth"
    torch.save(model.probe.state_dict(), final_save_path)
    print(f"Training done. Final probe saved to {final_save_path}")

if __name__ == "__main__":
    main()
