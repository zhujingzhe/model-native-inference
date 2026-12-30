# CUDA Graph Demo

这个目录下是一个最小可运行的 PyTorch CUDA Graph 示例，方便你在干净环境下理解和调试 CUDA Graph 行为。

## 文件说明

- `mlp_graph_demo.py`：
  - 定义了一个简单的 `MLPBlock`（两层全连接 + SiLU），输入 shape 固定为 `[batch, hidden_size]`。
  - 对比两种运行方式：
    - 直接 eager 执行 (`run_eager`)；
    - 使用 CUDA Graph 捕获 + replay (`run_with_graph`)。
  - 输出每步耗时，直观对比 launch overhead 的差异。

## 运行方式

确保已经激活了你当前的 Conda 环境（例如 `LLM_MEM`），并且有一块可用的 GPU：

```bash
cd /data1/workspace/jingzhe/LLM/LLM-Inference/early_exploration/cuda_graph/demo
python mlp_graph_demo.py
```

如果一切正常，你会看到类似输出：

```text
Eager: 0.80s for 1000 steps, 0.800 ms/step
Graph: 0.45s for 1000 steps, 0.450 ms/step
```

具体数值取决于你的 GPU 和驱动环境，但通常 Graph 版本会明显降低每步的 Python/launch 开销。

## 关键点（与主工程关联）

1. **固定形状**：
   - `static_x` 的 shape 永远是 `[batch_size, hidden_size]`，decode 中每一步只用 `copy_` 写入新数据，shape 不变。
2. **预热 (warmup)**：
   - 在 `torch.cuda.graph` 之前先跑几次，避免第一次 cudnn/cublas 初始化发生在 capture 内部。
3. **graph 内不做 `.to()` / dtype cast**：
   - 模型在 capture 前就已经在正确的 device 和 dtype 上，不在 graph 里做 `.to("cuda")` 或 `.to(torch.float32)` 等操作。
4. **与你的并行推理代码的关系**：
   - 你可以把 `MLPBlock` 看成“0→start_check_layer 子网络”的简化版本。
   - 等你在这个 demo 上完全理解和跑通 CUDA Graph 后，再考虑把 Qwen3 的前几层抽出来做成类似 `MLPBlock` 的子模块，然后复用这里的 capture+replay 模式。
