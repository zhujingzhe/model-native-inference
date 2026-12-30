# Idea 说明：EP 单层重放与专家负载

## 想法

专家 token 数量和分片方式可能造成整层负载不均。通过按批次计数重新装箱，期待减少专家执行时间。

## 实际测试

- Qwen3-30B-A3B
- 真实 FFN 权重的单层重放
- 多种 token 数、真实路由和集中或分散的人工路由
- 静态分片与按批次计数装箱对照

## 结果

小 token 数时观察到局部改善，但更大批次没有稳定墙钟收益。单层 token 均衡没有转化为可靠的整层加速。

## 结论

该 idea 没有形成新的 EP 加速点。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  EP single-layer replay and expert load balance.

**Test**  Repack routed tokens by batch and compare static partitioning with load-balanced replay using real FFN weights.

**Result**  Small-token cases showed local changes, but larger batches had no stable wall-clock gain.

**Decision**  No new EP acceleration point was established. See [REPORT.md](REPORT.md) for the full evidence.
