# 工作区目录与记录管理

更新：2026-10-19。返回[总入口](../README.md)。

## 三类记录各管什么

| 记录 | 职责 | 不应放什么 |
|---|---|---|
| [实验台账](EXPERIMENT_INDEX.md) | 找到每轮目标、状态、主报告、原始结果、复现入口 | 复制整篇报告或全部日志 |
| [当前结论](CONCLUSIONS.md) | 回答目前支持什么、限制是什么、哪些旧判断已修订 | 尚未执行的方案当成果 |
| 各实验自己的协议与报告 | 冻结设计、完整方法、逐项结果、停止依据、原始证据 | 覆盖旧运行或隐去失败 |

台账是导航，原报告和原始结果是证据。若摘要与原始证据冲突，先记录差异，不直接改写历史数据。多个代理协作时，指定一个负责合并台账与结论，避免各自生成互相矛盾的“最终报告”。

## 已有目录定位

| 路径 | 用途 | 处理方式 |
|---|---|---|
| [LLM-view](../LLM-view/README.md) | 模块观察、干预、草稿、恢复和 MoE 的历轮项目 | 保留代码与产物相邻，按台账查找 |
| [LLM_mem/work/inference1](../LLM_mem/work/inference1/) | 双卡原型和 vLLM 迁移 | 读迁移终报，不以原型 oracle 作为最终收益 |
| [LLM_mem/inferworkframe/vllm](../LLM_mem/inferworkframe/vllm/) | 本地 vLLM 源码副本 | 不并入实验结果，不在整理时升级 |
| [LLM-view/llm-modules](../LLM-view/llm-modules/) | 模块发现论文实现及本地数据、修改 | 独立 Git 仓库，保留现状 |
| [LLM-view/moe_module_probe_20261012/upstream](../LLM-view/moe_module_probe_20261012/upstream/) | 下载的 CMoE、MoE_analysis 与稀疏执行附录 | [代码阅读来源说明](../LLM-view/moe_module_probe_20261012/SOURCE_REVIEW.md)，不是本项目新实验 |
| [AGENT](../AGENT/README.md) | 9 月历史路线图与阶段汇报 | 保留原文，不作为当前待执行任务 |
| [LLM_fo_os](../LLM_fo_os/) | 旧部署脚本及日志 | 不是研究结论入口 |
| [LLM-view/simple](../LLM-view/simple/) / [prompt](../LLM-view/prompt/) | 早期脚本与占位文件 | 归为历史探索，不从文件存在推断实验成功 |
| [LLM_mem](../LLM_mem/README.md) 下 test0、test1、work 其他目录 | 早期数据、练习、推理原型 | 未核定为正式结果；保留，不删除 |

## 为什么没有直接移动全部旧目录

项目之间存在真实的路径依赖。例如 MoE 顺序实验从同级 `moe_module_probe_20261012` 导入采集实现；恢复实验也复用此前验证器和草稿实现。`llm-modules` 与 `sparse_draft_probe` 的独立 Git 工作区有既存修改与未跟踪文件。环境、模型导出和教师数据也与代码混放。

本轮采用分类入口与多文件夹工作区，把“如何浏览”与“数据存在哪里”分开。打开 [LLM.code-workspace](../LLM.code-workspace) 后，文件夹名称按主题与阶段排列，指向原目录，没有额外复制权重或结果。该文件不修改现有 `.vscode/settings.json`。

如以后确需物理迁移，应另开一次迁移任务：先确认依赖与入口，再移动一个项目并验证导入、数据和环境路径；不要全树替换历史记录。此次整理不声称所有旧实验现在都可直接运行。

## 已知旧路径问题

截至整理时，以下旧根目录不存在：

| 历史路径 | 当前对应位置 |
|---|---|
| `/data1/workspace/jingzhe/LLM-view/` | `/data1/workspace/jingzhe/LLM/LLM-view/` |
| `/data1/workspace/jingzhe/LLM_mem/` | `/data1/workspace/jingzhe/LLM/LLM_mem/` |

已看到的例子包括 `LLM_mem/cuda_graph/demo/README.md`、`LLM-view/neuron_intervention/README.md` 中的旧 `cd` 命令，以及 `LLM_mem/work/rate/prepare_dataset.py`、`cul.py` 的旧绝对路径。这是整理前已有问题，本轮仅登记，不批量修改脚本或实验记录。

新文档使用相对链接；执行命令在对应实验的 `REPRODUCE.md` 中明确工作目录。运行旧命令前检查路径，不能只修改一条 `cd` 就假定所有内部路径已经修复。

## 新实验与新运行

新研究主题统一放到 [experiments](../experiments/README.md)。目录日期表示启动日期，不代表完成日期；报告分别记录启动、冻结、运行和完成时间。

一个实验可以有多个运行，建议结构如下。已有项目无需为满足样式而重排：

```text
experiments/YYYYMMDD_topic/
├── README.md            问题、状态、主报告与复现入口
├── PROTOCOL.md          数据、对照、验收、预算，运行前冻结
├── REPORT.md            当前完整报告，保留历史结论修订说明
├── REPRODUCE.md         环境、工作目录、命令、输入输出
├── src/                 本轮新增代码；共享实现注明来源
├── data/                划分、样本 ID、排重与评分规则
└── results/
    ├── run_001/         配置、原始输出、计时、统计、日志
    └── run_002/         下一次运行，不覆盖 run_001
```

训练任务额外保留检查点、训练曲线、导出/装载检查；不训练时不用创建空目录。现有 `COMPLETION.json`、`budget.json`、`AUDIT.json` 等文件继续使用，但文件名存在本身不表示验收通过。

## 状态与结论分开记录

| 字段 | 可用表达 |
|---|---|
| 执行状态 | 计划未启动、运行中、已完成、按门槛停止、中断待恢复 |
| 证据判断 | 达到预定门槛、受控负结果、证据不足、仅探索性信号 |
| 当前动作 | 暂停、待用户决定、允许继续的具体阶段 |

“已完成实验”不等于“方法有效”。历史实验即使已完成，当前研究仍可统一暂停。对不显著的结果同时说明效应量、区间与样本范围，不能直接写成“永远无效”。

## 一轮结束时的最小维护

1. 保存原始输出、计时、实际配置和失败原因；评分修订保留前后版本与依据。
2. 更新本轮 `REPORT.md` 与 `REPRODUCE.md`，写清实际做了哪些、哪些没做。
3. 在[台账](EXPERIMENT_INDEX.md)增加或更新一条，链接证据，不复制完整报告。
4. 只有跨轮判断改变时，更新[结论总表](CONCLUSIONS.md)，指出旧结论的适用条件或替代关系。
5. 若计划暂停，注明停止点与恢复所需条件；不要把计划自动交给下一个代理执行。
