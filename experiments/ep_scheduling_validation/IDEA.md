# Idea 说明：EP 调度与迁移窗口

## 想法

跨层推进策略和迁移窗口预算可能减少等待，改善专家并行的完成时间或尾延迟。

## 实际测试

- Qwen3-30B-A3B，双卡 EP2
- 跨层调度策略
- 迁移窗口和跨形状预算
- 受控多层 block、NCCL dispatch/combine 和迁移重放

## 结果

观察到平均完成时间与尾部公平性的已有权衡。跨形状预算确实可能过量准入，但同形状 guard 已处理大部分风险。更复杂的并发校准没有稳定增量。

## 结论

当前配置没有新增调度加速点。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  EP scheduling and migration windows.

**Test**  Test cross-layer scheduling and migration-window budgets for completion time and tail latency.

**Result**  The measurements reproduced an existing completion-time versus fairness trade-off. Extra calibration did not add a stable gain.

**Decision**  No new scheduling acceleration point was established for the tested configuration. See [REPORT.md](REPORT.md) for the full evidence.
