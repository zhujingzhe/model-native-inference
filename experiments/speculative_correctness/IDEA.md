# Idea 说明：修复推测验证的数值一致性

## 想法

自推测解码的多 token 验证可能因为批量线性层算术路径不同而产生 token 分歧。保持 q1 的数值路径，检查能否恢复与原 AR 的一致性。

## 实际测试

- Qwen3-8B BF16
- 多 token 验证的 q1、q5、q9 路径
- 固定前缀、logits、KV、EOS 和输出 token 检查
- 比较逐行验证的正确性和成本

## 结果

逐行保持 q1 形状可以修复规定范围内的输出分歧，但验证成本显著升高。理想接受率也不足以覆盖当前执行成本。

## 结论

正确性修复成立，当前实现的净加速门槛没有成立，因此停止后续恢复训练。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Numerical consistency for speculative verification.

**Test**  Keep the q1 numerical path during multi-token verification and test whether it restores agreement with autoregressive decoding.

**Result**  The conservative q1-shaped path repaired the tested output divergences, but verification became substantially more expensive.

**Decision**  The correctness fix is valid within scope, while the current net-speedup gate remains unmet. See [REPORT.md](REPORT.md) for the full evidence.
