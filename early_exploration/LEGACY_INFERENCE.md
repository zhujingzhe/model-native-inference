# 推理原型与历史实验目录

统一入口：[LLM 工作区](../../README.md) · [实验台账](../docs/EXPERIMENT_INDEX.md)。当前研究暂停。

| 路径 | 定位 |
|---|---|
| [work/inference1](../experiments/dual_gpu_pipeline/README.md) | 双卡早层预测、分段取消、预测器搜索；随后迁移 vLLM |
| [vLLM 迁移终报](../experiments/dual_gpu_pipeline/results/vllm_migration_20260926/FINAL_REPORT.md) | 双卡方向的框架比较入口，优先于原型早期数字 |
| [inferworkframe/vllm](../references/vllm/) | 本地框架源码副本，不与正式实验报告混为一类 |
| [cuda_graph/demo](cuda_graph/demo/README.md) | CUDA Graph 示例 |
| [work/rate](parallel_framework/) | 早期并行设计与数据脚本 |
| [work/baseline](baseline/) / [infer](parallel_decoder/) / [inference](clean_decoder/) | 早期基线和原型，未在本次整理中认定为正式终测 |
| [test0](activation_lens/) / [test1](early_exit/) | 早期测试与数据；其中 test0 占较大磁盘空间，保留不清理 |
| [earning](unused_placeholder/) | 当前为空的历史目录 |

已有环境已迁至 `../experiments/dual_gpu_pipeline/.venv-vllm030`，Python、pip 和激活脚本的路径随迁移修复。本文标签用于对应旧目录，当前分类入口见[早期探索](README.md)，完整旧新位置见[迁移说明](../docs/migration/README.md)。
