# Idea 说明：审计自推测解码的剩余空间

## 想法

从旧的自然生成轨迹恢复逐轮交付长度，估计不同草稿动作和错误修复的理论收益，先判断方向是否值得新训练。

## 实际测试

- 复用 Qwen3-8B C04 历史开发数据
- 检查草稿成本、验证数值路径、EOS 截断和状态能否合并
- 对 8 道旧题建立逐轮成本图
- 使用 CPU 复算和离线最短路径分析，没有重新启动 GPU

## 结果

旧轨迹中全知选择的空间很小，估计完美错误修复相对无修路径最多约 1.68%。这项审计促成了后续 [首次拒绝修复实验](../draft_repair_value/IDEA.md)。

## 结论

审计结果不支持直接开始训练，应该先做小规模反事实验证。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Auditing the remaining speculative-decoding headroom.

**Test**  Recover per-round delivery lengths from prior traces and estimate the theoretical value of draft actions and error repair before starting new training.

**Result**  The hindsight choice space was small. The audit estimated at most about 1.68 percent improvement for perfect repair in the tested configuration.

**Decision**  Run a small counterfactual check before considering training. The follow-up repair experiment is now negative. See [REPORT.md](REPORT.md) for the full evidence.
