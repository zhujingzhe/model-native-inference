# Idea 说明：稀疏 self-draft

## 想法

让目标模型用稀疏 FFN、量化权重或恢复的关键计算组生成草稿，再由完整模型验证，以减少每轮草稿成本。

## 实际测试

- Qwen3-8B Dense 和 Qwen3-30B-A3B MoE
- 稀疏 FFN、量化、关键计算组恢复、专家选择和框架对照
- 训练、验证、测试按提示划分
- 接受率、输出质量、窗口成本和端到端时间分别记录

## 结果

离线恢复可以改善部分草稿接受情况，但学习式选择没有稳定超过简单对照。草稿和完整验证的实际成本没有回本，DFlash 等强对照仍更快。

## 结论

没有形成可部署的净推理加速。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Sparse self-drafting.

**Test**  Use sparse FFN, quantized weights, or recovered computation groups to draft tokens and let the full model verify them.

**Result**  Offline recovery improved some acceptance measures, but learned selection did not stably beat simple baselines and the end-to-end cost did not pay back.

**Decision**  No deployable net inference speedup was established. See [REPORT.md](REPORT.md) for the full evidence.
