# 验证结果应怎样与已有工作比较

核对日期：2026-10-24。本轮不是全面综述；已有[EP 文献台账](../ep_execution_probe/LITERATURE.md)保留。

| 最近的工作 | 本轮必须避免重复的结论 |
|---|---|
| [EasyBalance](https://arxiv.org/html/2608.07964v1) · [固定源码](https://github.com/yize-wu/EasyInfra/tree/6327f7bf24086547de8f622f2a00fd763024b3e9) | 跨层组合与推迟部分 chunk 是已有方法。正 defer cap 也是官方已有选项；仅加 aging 不算新增机制。 |
| [FreeBalance §3.3](https://arxiv.org/html/2608.14205v1#S3.SS3) | 预算已有安全余量、同 Attention 类型 profile 和逐 link/rank 约束。固定输入 shape 是原文前提；跨 shape 错误复用不能当作论文已验证范围内失败。 |
| [Gimbal / Multi-Layer Scheduling](https://arxiv.org/html/2602.21626) | 请求级 SJF、priority aging、KV/前缀感知调度已有工作。观察“短工作先完成可降低平均延迟”不构成新颖性。这里的 multi-layer 指多个调度层级，不等同于 EasyBalance 的 Transformer 层间 RunSet。 |
| [Expert Streaming](https://arxiv.org/html/2603.27624) | 已有按 QoS 压力推迟 token/request 的设计，硬件场景是 multi-chiplet；不能泛称首次用请求 slack 控制专家等待。 |
| [Afore](https://arxiv.org/html/2610.03203) | AFD 窗口中提前迁移专家并按暴露成本决策已有工作。不能把 Attention/FFN 分离或“只在收益大于暴露迁移成本时搬运”本身包装为新方法。 |

因此，本轮即使出现正结果，也只先支持一个具体执行条件下的现象。需要进一步证明：它不是既有保护参数、正确 profile、内核配置、主机提交开销或普通 SJF 已能解决的问题，并且在真实服务关键路径占比足够大，才值得进入机制设计。未证实这些条件时不宣称“明确研究空白”。
