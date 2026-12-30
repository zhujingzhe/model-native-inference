# Idea 索引 / Idea Index

这里列出本项目已经测试过的 idea。每个主题的详细说明放在对应实验目录的 `IDEA.md`。

正式实验目录已经统一使用英文名称，完整的新旧目录对应关系见[实验目录路径映射](experiment_path_mapping.md)。

## 主线结论

任务划分、激活神经元收集、类别子网和 self-draft 组合，在当前实现上没有达到推理加速门槛。该方向已暂停。

| 状态 | 含义 |
|---|---|
| 已归档 | 实验完成，当前不继续投入 |
| 通过工程检查 | 某个工程组件有效，但没有证明主研究假设 |
| 负结果 | 已完成受控测试，主要门槛未通过 |
| 探索性 | 有观察结果，但证据不足以支持加速结论 |

## 实验入口

- [自推测解码错误修复价值](../experiments/draft_repair_value/IDEA.md)
- [自推测解码轨迹审计](../experiments/speculative_trace_audit/IDEA.md)
- [类别草稿恢复训练](../experiments/category_draft_recovery/IDEA.md)
- [类别神经元选择](../experiments/category_neuron_selection/IDEA.md)
- [验证器数值一致性](../experiments/speculative_correctness/IDEA.md)
- [验证器效率优化](../experiments/verifier_optimization/IDEA.md)
- [稀疏 self-draft](../experiments/sparse_self_draft/IDEA.md)
- [神经元因果干预](../experiments/neuron_intervention/IDEA.md)
- [MoE 专家内部模块](../experiments/moe_neuron_modules/IDEA.md)
- [MoE 顺序和变量绑定](../experiments/moe_order_binding/IDEA.md)
- [双卡流水线](../experiments/dual_gpu_pipeline/IDEA.md)
- [EP 单层重放](../experiments/ep_execution_probe/IDEA.md)
- [EP 调度与迁移窗口](../experiments/ep_scheduling_validation/IDEA.md)
- [真实负载 EP 服务观测](../experiments/ep_serving_workload_observation/IDEA.md)

## 上传边界

GitHub 版本应优先包含源码、协议、报告、复现实验说明和小型元数据。模型权重、训练检查点、数据集、日志、缓存和大型运行目录保持在本地或单独的对象存储中。

## English summary

This index links every tested idea to its `IDEA.md` file. The central research
line combining task partitioning, activation-neuron collection, category
subnets, and self-draft decoding is paused because the tested configuration did
not meet the net inference-speedup threshold.

The experiment folders now use English names. Reports remain the source of
record for measurements, protocols define the validity conditions, and
`REPRODUCE.md` files provide the runnable entry points.

