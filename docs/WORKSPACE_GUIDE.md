# 项目与实验管理

项目根目录：[LLM-Inference](../README.md)。当前恢复 EP 探索，其他旧研究线暂停。返回[总入口](../../README.md)，旧新路径见[迁移说明](migration/README.md)。

## 目录按用途划分

| 目录 | 保存什么 |
|---|---|
| [实验](../experiments/README.md) | 正式实验代码、数据、检查点、原始结果、报告和复现说明 |
| [文档](.) | 跨实验的台账、当前结论、模板和历史路线图 |
| [参考代码](../references/README.md) | 模块发现项目和 vLLM 源码副本，保留独立仓库与本地修改 |
| [早期探索](../early_exploration/README.md) | 早期探针、早退、并行原型、教学代码及对应数据 |
| [部署](../deployment/) | 服务启动脚本和部署日志 |
| [工具](../tools/) | GPU 探测等辅助脚本 |

正式实验都在同一个层级，通过稳定的问题名称查找。`推测验证正确性` 表示一致性验证问题，`类别草稿恢复` 表示类别草稿恢复训练；目录名不包含日期或“最新”“最终”等会过期的词。

原 `LLM-view`、`LLM_mem`、`AGENT`、`LLM_fo_os` 已实际迁入本项目。打开 [LLM.code-workspace](../../LLM.code-workspace) 就能看到同一套物理目录。旧根目录及带日期的实验别名不再创建。

## 代码和产物放在所属实验里

同一个问题的后续实验保留在同一个目录下。已有实验沿用其内部布局；新实验建议如下：

```text
experiments/category_draft_recovery/
├── README.md              问题、状态、报告与复现入口
├── PROTOCOL.md            运行前冻结设计和停止条件
├── REPORT.md              完整结果、限制与结论修订
├── REPRODUCE.md           环境、命令、输入输出
├── src/                   实验代码，或沿用已有根目录代码
├── data/                  数据划分、样本 ID 与排重记录
├── training/              检查点、曲线和导出权重，若有训练
└── results/
    ├── run_001/           配置、输出、计时、统计和日志
    └── run_002/           下一次运行，不覆盖旧结果
```

日期分别记录为启动日期、协议冻结日期、实际运行时间与完成日期。运行编号负责区分执行批次，种子和配置保存到运行元数据。历史原始运行目录和文件名中的日期保留为溯源信息，不再用于新实验分类。

检查点、教师轨迹、量化导出属于对应实验，报告应链接实际使用的文件。smoke、未使用的数据候选和正式训练分别记录。现有 `COMPLETION.json`、`budget.json`、`AUDIT.json` 等文件继续使用，但文件名存在本身不表示验收通过。

## 三类记录各管什么

| 记录 | 职责 |
|---|---|
| [实验台账](EXPERIMENT_INDEX.md) | 每轮目标、执行状态、报告、证据与复现入口 |
| [当前结论](CONCLUSIONS.md) | 当前支持什么、限制是什么、哪些旧判断已被后续修订 |
| 实验自己的协议与报告 | 完整设计、方法、逐项结果、停止原因和原始证据 |

台账提供导航，报告和原始结果提供证据。报告里的“最新”“下一步”只代表写作当时。多个阶段复用测试题时明确标注，不能当成独立证据相加。

## 状态与研究判断

| 字段 | 可用表达 |
|---|---|
| 执行状态 | 计划未启动、运行中、已完成、按门槛停止、中断待恢复 |
| 证据判断 | 达到门槛、受控负结果、证据不足、探索性信号 |
| 当前动作 | 暂停、待用户决定、允许继续的具体阶段 |

执行完成与方法有效分别记录。输出一致性、答案正确率、探针分类准确率和性能各有自己的验收。speedup 说明具体基线、P/D/P+D、长度/EOS、硬件、并发、样本和重复次数。

## 旧路径和历史记录

跨实验依赖使用同级实验的明确路径。历史日志、机器可读结果和序列化检查点中的旧路径保留为当时的溯源字段，定位实际文件时查[映射表](migration/MAPPING.json)。

执行代码和复现说明使用迁移后的路径。文档链接优先采用相对路径。此次修复了搬迁相关的路径，不将目录整理视为重新验证所有历史 GPU 实验。

## 一轮结束时维护什么

1. 保存实际配置、数据、原始输出、计时和失败原因。
2. 更新实验报告与复现说明，写明实际做了哪些、哪些未做。
3. 更新[台账](EXPERIMENT_INDEX.md)中的对应条目。
4. 跨轮判断变化时更新[结论总表](CONCLUSIONS.md)，链接支持修订的报告。
5. 暂停时写明停止点，不自动执行旧报告里的计划。

模板见 [EXPERIMENT.md](templates/EXPERIMENT.md)。历史路径、迁移工具、修改前备份和验证记录统一保存在[目录迁移](migration/README.md)，不混入实验结果。

## English summary

Use the English directory names for all new links and commands. Formal
experiments live under `experiments/`, cross-experiment records under `docs/`,
reference code under `references/`, prototypes under `early_exploration/`,
service entry points under `deployment/`, and small utilities under `tools/`.
Historical backups may retain old path text for provenance.
