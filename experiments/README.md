# 正式实验目录 / Formal Experiments

这里按研究问题保存已经执行过的实验。当前没有活跃实验，所有主题都处于已归档、暂停或等待用户重新开启的状态。

## 自推测解码与验证

| 目录 | 测试的 idea | 当前结论 |
|---|---|---|
| [推测验证正确性](speculative_correctness/) | 修复多 token 验证的数值分歧 | 正确性路径通过，逐行验证成本过高，停止后续训练 |
| [验证器优化](verifier_optimization/) | 保持 q1 数值路径并恢复批量验证效率 | 验证器工程收益成立，未证明类别神经元独立贡献 |
| [类别神经元选择](category_neuron_selection/) | 按任务类别选择激活神经元 | 类别信号可读出，但子网慢于全宽强对照且有质量边界 |
| [类别草稿恢复](category_draft_recovery/) | 用同预算训练恢复类别草稿 | 正确性通过，类别增量和净加速未成立 |
| [推测轨迹审计](speculative_trace_audit/) | 从旧轨迹估计剩余推测解码空间 | 可利用空间有限，建议先做低成本验证 |
| [草稿修复价值](draft_repair_value/) | 按整段耗时挑选值得修复的首次拒绝 | 理论上限和真实重放都低于 2%，暂停这条训练方向 |
| [稀疏自推测](sparse_self_draft/) | 稀疏 self-draft、量化和关键计算组恢复 | 没有得到可部署的净推理加速 |

## 神经元和 MoE 表征

| 目录 | 测试的 idea | 当前结论 |
|---|---|---|
| [神经元干预](neuron_intervention/) | 从激活模式聚类神经元并做因果干预 | 没有稳定超过简单激活大小对照，也没有速度证据 |
| [MoE专家内部模块](moe_neuron_modules/) | 观察专家内部任务模块并做局部干预 | 有可读出的任务信息，没有建立因果增量或加速 |
| [MoE顺序变量绑定](moe_order_binding/) | 排除词频捷径后检测顺序和变量绑定 | 有表征信号，但聚类增量和正确计算证据不足 |

## 多卡和专家并行

| 目录 | 测试的 idea | 当前结论 |
|---|---|---|
| [双卡推理流水线](dual_gpu_pipeline/) | 双卡早层预测、流水线和分段执行 | 原型结果不能超过强原生 TP 对照，未形成可部署方案 |
| [EP执行探针](ep_execution_probe/) | EP 专家分片和 token 均衡是否减少层耗时 | 单层重放没有稳定的整层收益 |
| [EP调度验证](ep_scheduling_validation/) | 跨层调度和迁移窗口预算 | 观察到已有的完成时间与尾延迟权衡，没有新增加速 |
| [EP服务负载观测](ep_serving_workload_observation/) | 真实负载下的 EP 服务行为 | 建立了观测入口，但没有确认新的研究空白或净加速 |

## 结果文件约定

每个主题目录中的 `IDEA.md` 是该 idea 的短说明。详细证据以 `REPORT.md` 为准，冻结条件以 `PROTOCOL.md` 为准，复现命令以 `REPRODUCE.md` 为准。大型 `results/`、`runs/`、数据、权重和检查点遵循根目录 `.gitignore`，默认不上传。

## English summary

This directory contains completed experiments organized by research question.
No experiment is currently active. Each folder has an `IDEA.md` that states the
hypothesis, test scope, result, and decision. Detailed evidence belongs to
`REPORT.md`, validity conditions belong to `PROTOCOL.md`, and commands belong to
`REPRODUCE.md`.

The main finding is that task-conditioned neuron selection and sparse
self-drafting did not produce a deployable net inference speedup in the tested
configurations. Engineering improvements to verification or serving remain
documented as separate results and do not establish the central neuron-sparsity
hypothesis.

