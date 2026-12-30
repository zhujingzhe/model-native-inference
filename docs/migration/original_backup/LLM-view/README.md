# 神经元观察与草稿实验目录

这里保存多个不同阶段的项目，不是一个可统一运行的工程。当前研究暂停，统一入口为 [LLM 工作区](../README.md)。

| 主题 | 项目 |
|---|---|
| 原始模块发现实现 | [llm-modules](llm-modules/README.md)；有独立 Git 仓库及本地修改 |
| 神经元重要性与因果干预 | [neuron_intervention](neuron_intervention/README.md) |
| 稀疏 self-draft、多轮优化和框架对照 | [sparse_draft_probe](sparse_draft_probe/)；多版报告的先后见[台账](../docs/EXPERIMENT_INDEX.md#稀疏草稿与框架实验) |
| 类别掩码初测 | [task_neuron_specialization_20261001](task_neuron_specialization_20261001/REPORT.md) |
| 验证正确性与成本停止 | [task_neuron_recovery_20261001](task_neuron_recovery_20261001/REPORT.md) |
| 解除验证器成本瓶颈 | [verification_efficiency_20261002](verification_efficiency_20261002/REPORT.md) |
| 同预算恢复训练的最新结果 | [task_neuron_recovery_pilot_20261003](task_neuron_recovery_pilot_20261003/REPORT.md) |
| MoE 条件化专家内模块 | [moe_module_probe_20261012](moe_module_probe_20261012/REPORT.md) |
| MoE 词频控制与变量绑定 | [moe_order_binding_probe_20261012](moe_order_binding_probe_20261012/REPORT.md) |
| 早期探索 | [simple](simple/) 与 [prompt](prompt/)，不列为已验收结果 |

各报告的“下一步”属于当时建议，不代表当前授权。[当前结论](../docs/CONCLUSIONS.md)统一说明跨轮修订关系；[实验台账](../docs/EXPERIMENT_INDEX.md)链接各轮原始证据和复现入口。后续新独立实验放入 [experiments](../experiments/README.md)，不再增加这里的平级日期目录。
