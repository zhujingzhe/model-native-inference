# Idea 说明：激活模式聚类与因果干预

## 想法

从跨样本激活中聚类候选神经元，再做轻量抑制或增强，期待改善答案质量，并为后续稀疏执行找到功能模块。

## 实际测试

- Qwen3-8B Dense
- Qwen3-30B-A3B 原生 MoE
- 激活聚类、模块门控、干预和简单激活大小对照
- 受控单 token 质量任务

## 结果

观察到可控的纠错和破坏，但聚类模块没有稳定超过简单激活大小选择。该实验没有测出推理加速。

## 结论

保留为神经元表征和干预的负结果，不继续把它作为推理加速入口。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Activation clustering and causal neuron intervention.

**Test**  Cluster neurons across samples, then suppress or enhance candidate groups to test causal effects and compare with simple activation-size baselines.

**Result**  Controlled repairs and failures were observable, but clustered modules did not stably beat simple activation-size selection and no speedup was measured.

**Decision**  Retain the negative result and do not use it as the entry point for sparse inference. See [REPORT.md](REPORT.md) for the full evidence.
