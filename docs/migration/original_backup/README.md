# LLM 研究工作区

最后整理：2026-10-19。当前研究暂停；本次仅整理目录入口、实验记录和结论，不运行新实验。

## 从哪里开始

| 你想做什么 | 入口 |
|---|---|
| 看目前真正支持哪些结论 | [当前结论与修订关系](docs/CONCLUSIONS.md) |
| 找某一轮的报告、原始数据和复现说明 | [实验台账](docs/EXPERIMENT_INDEX.md) |
| 了解目录用途、旧路径问题和记录规范 | [工作区管理说明](docs/WORKSPACE_GUIDE.md) |
| 按主题浏览代码，而不是按历史目录名找 | 用 VS Code 打开 [LLM.code-workspace](LLM.code-workspace) |
| 以后启动一轮新实验 | [新实验目录规则](experiments/README.md) · [记录模板](docs/templates/EXPERIMENT.md) |
| 核对本次整理改动 | [整理记录](docs/ORGANIZATION_20261019.md) |

## 研究内容

| 主题 | 内容与入口 |
|---|---|
| 双卡流水线与早层预测 | [实验台账](docs/EXPERIMENT_INDEX.md#双卡流水线) · [原型](LLM_mem/work/inference1/) |
| 神经元观察与干预 | [实验台账](docs/EXPERIMENT_INDEX.md#神经元观察与干预) · [原始模块发现项目](LLM-view/llm-modules/) |
| 稀疏 self-draft 与框架实验 | [实验台账](docs/EXPERIMENT_INDEX.md#稀疏草稿与框架实验) · [代码与历史报告](LLM-view/sparse_draft_probe/) |
| 类别草稿与一致性修复 | [实验台账](docs/EXPERIMENT_INDEX.md#类别草稿与一致性修复) · [最新恢复训练报告](LLM-view/task_neuron_recovery_pilot_20261003/REPORT.md) |
| MoE 专家内模块观察 | [实验台账](docs/EXPERIMENT_INDEX.md#moe-专家内模块) · [词汇控制实验报告](LLM-view/moe_order_binding_probe_20261012/REPORT.md) |

## 目录怎么划分

```text
LLM/
├── README.md                  总入口
├── LLM.code-workspace         按主题命名的编辑器入口，不移动代码
├── docs/                      实验台账、当前结论、管理说明和模板
├── experiments/               后续新实验的统一落点，目前仅有规则
├── LLM-view/                  已有模块分析、草稿和 MoE 实验，保留原位
├── LLM_mem/                   已有双卡原型、框架源码、早期练习，保留原位
├── AGENT/                     2026-09 的历史路线图和阶段摘要
└── LLM_fo_os/                 旧模型部署脚本与日志
```

`LLM-view`、`LLM_mem` 是历史存储边界，不再作为新实验的主题分类。现有项目之间有相对导入，且包含独立 Git 仓库、环境和大体积产物，本轮不移动它们。新的工作区文件提供分类视图；直接修改其中的文件，就是修改原目录里的文件，不是副本。

## 阅读结论时的约定

- 原报告保存当时事实；跨阶段的当前判断以[结论总表](docs/CONCLUSIONS.md)为入口，并回链原报告。旧文档里的“最新”“下一步”只代表写作当时。
- 相对自建 AR、原生 vLLM TP1、原生 TP2、全宽 W8 草稿、DFlash 的收益分别记录，不能互换基线。
- 固定长度测速、自然 EOS 请求、探针分类、答案质量、输出一致性是不同指标。
- 计划写了什么不等于实际完成了什么；未执行的第二种子、独立留出和框架适配不能计入成果。
