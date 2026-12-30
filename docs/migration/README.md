# 目录迁移说明

## Current English-path update / 当前英文路径更新

The original migration record below describes the consolidation of the research
projects. On 2026-12-30, the active Chinese directory names were renamed to the
English paths now used by the repository. The full old-to-new table is in
[`docs/experiment_path_mapping.md`](../experiment_path_mapping.md). Raw results
and frozen backup snapshots were retained.

下面的迁移记录描述研究项目的初次合并。2026-12-30，当前使用的中文目录名已改为仓库现在采用的英文路径。完整映射见[`docs/experiment_path_mapping.md`](../experiment_path_mapping.md)。原始结果与冻结备份均保留。

已有产物已实际迁入 `LLM-Inference/`。正式实验按问题命名，日期留在协议和运行记录中。返回[项目首页](../../README.md)或查看[实验列表](../../experiments/README.md)。

## 主要位置对应

以下旧路径相对于 `/data1/workspace/jingzhe/LLM/`，新位置相对于 `LLM-Inference/`：

| 旧位置 | 新位置 |
|---|---|
| `LLM_mem/work/inference1` | [experiments/dual_gpu_pipeline](../../experiments/dual_gpu_pipeline/) |
| `LLM-view/神经元干预` | [experiments/neuron_intervention](../../experiments/neuron_intervention/) |
| `LLM-view/sparse_draft_probe` | [experiments/sparse_self_draft](../../experiments/sparse_self_draft/) |
| `LLM-view/task_neuron_specialization_20261001` | [experiments/category_neuron_selection](../../experiments/category_neuron_selection/) |
| `LLM-view/task_neuron_recovery_20261001` | [experiments/speculative_correctness](../../experiments/speculative_correctness/) |
| `LLM-view/verification_efficiency_20261002` | [experiments/verifier_optimization](../../experiments/verifier_optimization/) |
| `LLM-view/task_neuron_recovery_pilot_20261003` | [experiments/category_draft_recovery](../../experiments/category_draft_recovery/) |
| `LLM-view/moe_module_probe_20261012` | [experiments/moe_neuron_modules](../../experiments/moe_neuron_modules/) |
| `LLM-view/MoE顺序变量绑定_probe_20261012` | [experiments/moe_order_binding](../../experiments/moe_order_binding/) |
| `LLM-view/llm-modules` 与 `LLM_mem/inferworkframe/vllm` | [参考代码](../../references/README.md) |
| `LLM_mem` 其余原型及 `LLM-view/simple`、`prompt` | [早期探索](../../early_exploration/README.md) |
| `AGENT` | [docs/roadmaps](../roadmaps/README.md) |
| `LLM_fo_os` 与框架启动脚本 | [部署](../../deployment/) |

完整的 31 项移动记录见 [MAPPING.json](MAPPING.json)，包含辅助文件、空目录和旧配置的去向。旧根目录已经移走，没有用同名软链接继续占据原来的目录结构。

## 迁移包含哪些修正

- 合并旧两个研究根目录，九个正式实验放到同一层级，去除实验目录的日期后缀。
- 修正跨实验 Python 导入、数据来源定位和框架脚本中的环境路径。
- 将文档链接、复现命令、台账、结论、维护规则及编辑器入口同步到新位置。
- 搬迁现有 vLLM 虚拟环境，修正其 Python 包入口 shebang、激活脚本与环境配置中的旧前缀。
- 保留原始 JSON / JSONL、模型与数据二进制内容，历史路径仍可作为溯源字段，通过本映射定位实际文件。

两个独立 Git 仓库连同 `.git` 和已有本地修改整体搬迁，未提交或回退。参考源码目录的内容保持不变；当前实验源码仅作迁移相关的路径修正。

后续检查还修复了早期 baseline 对 `inference1` 的相对导入，以及五个早期脚本依赖旧层级的模型路径。它们使用既有模型位置，修改前原文另存于 `additional_backup/`。

## 核对与备份

[RESULT.json](RESULT.json) 保存移动结果、机械修改清单及迁移前 Git 状态。对 2743 个原始结果、数据和模型文件检查了迁移前后 inode 与大小，均保持一致；两个参考源码目录的文件数量与总大小也保持一致。这些是文件身份与规模检查，不声称重新计算了全量内容校验和。

[原文备份](original_backup/) 保存机械修改前的文本，按旧位置组织。历史 `code_snapshot` 中三份被机械路径更新触及的文档已经恢复原字节，冻结快照继续保留旧路径；它们的原有相对链接不作为当前导航。历史 GPU 结果未重跑，原始结论未因迁移更改。

迁移工具 [reorganize_workspace.py](reorganize_workspace.py) 是本次操作记录，目标目录已经存在时拒绝重放。后续结构以[管理说明](../WORKSPACE_GUIDE.md)为准，当前仍暂停研究。

最终验证记录为 `VERIFICATION.json`：70 项相关 CPU 回归全部通过，482 个 Python 源文件可解析，109 份当前文档中的 582 个本地链接及标题定位有效。迁移后虚拟环境的 Python 和 pip 入口正常；既存 Git 修改状态均保留。历史冻结快照、上游源码及原文备份不作为当前导航文档扫描。没有重跑 GPU 实验。
