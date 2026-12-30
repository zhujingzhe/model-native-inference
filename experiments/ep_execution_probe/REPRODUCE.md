# EP 探索复现

工作目录：`/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/ep_execution_probe`。

环境沿用 `../dual_gpu_pipeline/.venv-vllm030/bin/python`。实测 Python 3.11.15、torch 2.13.0、vLLM 0.30.0、Triton 3.7.1、Transformers 5.17.0、safetensors 0.8.0、NumPy 2.3.5。未升级环境。

输入：`/data1/hf_models/Qwen3-30B-A3B-Instruct-2507` 的 safetensors；路由来自 `../moe_neuron_modules/results/pilot_v1/features.npz`。本轮不修改这两份输入。

## CPU 检查

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 ../dual_gpu_pipeline/.venv-vllm030/bin/python -B -m unittest -v test_probe
```

## 单层 EP 重放

GPU 编号只是运行示例，不是预留。守护程序确认所选两卡无计算进程并检查显存/利用率；只终止自身进程组。输出目录和日志均拒绝覆盖。

```bash
../dual_gpu_pipeline/.venv-vllm030/bin/python -u guard.py --gpus 6,7 --seconds 1200 --out results/run_next
../dual_gpu_pipeline/.venv-vllm030/bin/python -B analyze.py results/run_next
```

已完成数据为 `run_002`，其首次执行时 `probe.py` 尚未加入图外计时与 `--unmarked-graph` 选项。当前 marked 模式仍保留相同图内事件；图外计时属于补测准备的新增辅助事件，不要求复现绝对数值。

## 无内部事件的确认

下列路径因空卡不足未运行 GPU 验证。它保留同一模型、路由批次与对照，去掉图内计时事件，通过图外事件计算 20 次 replay 的平均总时间。不能与旧阶段占比拼成一张无插桩时间线。

```bash
../dual_gpu_pipeline/.venv-vllm030/bin/python -u guard.py --gpus 6,7 --seconds 1100 --unmarked-graph --out results/confirmation
../dual_gpu_pipeline/.venv-vllm030/bin/python -B analyze.py results/confirmation
```

## 边界

`count_packed` 的打包和权重换位不计时，输入 hidden 为合成随机数。后端是 all-gather/reduce-scatter，不是 DeepEP；机器缺少该形状的 A800 专用配置。只比较本地机制，不据此宣称在线 EPLB 或完整服务收益。历史代码阅读与下一步验证设计见 [LITERATURE.md](LITERATURE.md)。
