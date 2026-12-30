# 实验环境

2026-10-24 检查，未升级环境。解释器为 `../dual_gpu_pipeline/.venv-vllm030/bin/python`。

| 组件 | 版本 |
|---|---|
| Python | 3.11.15 |
| PyTorch | 2.13.0+cu130 |
| PyTorch CUDA runtime | 13.0 |
| Transformers | 5.17.0 |
| vLLM | 0.30.0 |
| Triton | 3.7.1 |
| NumPy | 2.3.5 |
| safetensors | 0.8.0 |
| NVIDIA driver | 580.105.08 |
| GPU | NVIDIA A800 SXM4 80GB |

H1 正式与 H2 图版正式使用物理3/7，拓扑查询为 NV8。节点其他卡有外部作业，本项目最多占两卡；并非独占整个节点。物理 UUID 与每次守护状态在 `results/*_status.json`。

模型位于 `/data1/hf_models/Qwen3-30B-A3B-Instruct-2507/`。上游 EasyInfra 固定 `6327f7bf24086547de8f622f2a00fd763024b3e9`，检查工作树干净。H1 正式源码副本在 `results/h1_source_001/`，H2 正式源码副本在 `results/h2_source_001/`。

使用既有 Triton 专家算子；日志警告 A800 的 E64/E8 N768 专用调优配置缺失，使用默认 tile。H1 没有跨层虚拟 bank，保持逐 chunk 相同输入形状；本轮不将默认算子弱点当作官方方法缺陷。H1 smoke profiler 记录的 Attention 是 efficient SDPA 的 CUTLASS 内核，不是 vLLM paged attention。
