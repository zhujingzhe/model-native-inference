# Idea 说明：恢复验证器批量效率

## 想法

在不改变 q1 AR 数值路径的前提下，只对容易产生分歧的投影使用精确算法或分流，恢复多 token 验证的批量效率。

## 实际测试

- q1、q5、q9 的投影数值比较
- 本地 cuBLASLt 算法筛选
- K/V 分流、FFN 投影和 CUDA Graph
- 输出一致性回归与性能测量

## 结果

选择性验证器恢复了原型的批量效率，并保持了规定范围内的 AR 一致性。这个收益属于验证器工程优化，没有证明类别神经元或任务划分带来独立贡献。

## 结论

该组件可以作为历史工程结果保留。它不构成继续任务相关神经元训练的理由。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Restoring batched verifier efficiency.

**Test**  Keep the q1 autoregressive numerical path while routing only risky projections through a precise or selective algorithm.

**Result**  The selective verifier restored prototype batch efficiency and retained the tested autoregressive agreement. This is an engineering verifier result, not evidence for a category-neuron contribution.

**Decision**  Archive the component and do not use it to justify more task-conditioned neuron training. See [REPORT.md](REPORT.md) for the full evidence.
