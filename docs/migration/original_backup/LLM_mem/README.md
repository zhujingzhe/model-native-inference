# 推理原型与历史实验目录

统一入口：[LLM 工作区](../README.md) · [实验台账](../docs/EXPERIMENT_INDEX.md)。当前研究暂停。

| 路径 | 定位 |
|---|---|
| [work/inference1](work/inference1/README.md) | 双卡早层预测、分段取消、预测器搜索；随后迁移 vLLM |
| [vLLM 迁移终报](work/inference1/results/vllm_migration_20260926/FINAL_REPORT.md) | 双卡方向的框架比较入口，优先于原型早期数字 |
| [inferworkframe/vllm](inferworkframe/vllm/) | 本地框架源码副本，不与正式实验报告混为一类 |
| [cuda_graph/demo](cuda_graph/demo/README.md) | CUDA Graph 示例 |
| [work/rate](work/rate/) | 早期并行设计与数据脚本 |
| [work/baseline](work/baseline/) / [infer](work/infer/) / [inference](work/inference/) | 早期基线和原型，未在本次整理中认定为正式终测 |
| [test0](test0/) / [test1](test1/) | 早期测试与数据；其中 test0 占较大磁盘空间，保留不清理 |
| [earning](earning/) | 当前为空的历史目录 |

`work/inference1/.venv-vllm030` 是已有运行环境，不是研究源代码，不移动或升级。早期命令可能还引用旧根路径，见[路径说明](../docs/WORKSPACE_GUIDE.md#已知旧路径问题)。
