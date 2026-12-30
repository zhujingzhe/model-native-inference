# Idea 说明：按整段耗时挑选首次拒绝

## 想法

任务相关草稿出现首次拒绝时，不只看本轮接受 token 数，而是估计修复这个错误后直到 EOS 能节省的总时间，再决定哪些位置值得训练。

## 实际测试

- Qwen3-8B BF16 目标模型和 W8 self-draft
- 数学、代码各 8 道旧开发题
- 单张 H100，batch 1，自然 EOS
- 480 个首次拒绝事件，700 次修复后重新验证
- 35 个修复名额
- 额外在另一张 H100 上真实重放 4 种路径，每种 3 遍

## 结果

按剩余时间挑选比按新增交付数少用约 0.049% 的估计 D，真实重放差异为 0.030%。全知联合最优的真实差异为 0.451%，低于预设的 2% 筛选线。

## 结论

当前串行 W8 路线不值得继续训练这个评分器或修复器。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Value-based repair of the first rejected token.

**Test**  Rank first-rejection events by estimated remaining decode time and repair only the most valuable events.

**Result**  The measured replay gain was 0.030 percent over a simple rule. The hindsight upper bound was 0.451 percent, below the 2 percent investment threshold.

**Decision**  Do not train a repair scorer or repair model for the current serial W8 path. See [REPORT.md](REPORT.md) for the full evidence.
