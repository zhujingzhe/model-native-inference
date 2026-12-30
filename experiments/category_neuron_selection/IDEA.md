# Idea 说明：按任务类别选择激活神经元

## 想法

不同任务类别可能依赖不同的 MLP 神经元。根据类别激活统计构造子网，期待在相同宽度下优于通用子网，并减少推理计算。

## 实际测试

- Qwen3-8B 单卡 BF16 目标模型
- 数学、代码和其他文本任务
- 激活收集、通用掩码、类别掩码、质量评估和速度对照
- 开发集与独立留出分开
- 类别草稿与全宽 W8 K8 对照

## 结果

类别掩码在相同宽度下优于通用掩码，但仍慢于全宽强对照，并出现质量边界。开发集上的类别优势没有在独立留出稳定复现。

## 结论

类别激活信号可以被读出，但没有形成可部署的类别子网加速方案。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Task-category neuron selection.

**Test**  Build category masks from activation statistics and compare them with generic masks and a full-width control on quality and speed.

**Result**  Category masks were readable and sometimes better than generic masks at the same width, but they were slower than the strong full-width control and did not reproduce a deployable gain on held-out data.

**Decision**  Keep the result as evidence of readable category signal, not as an acceleration method. See [REPORT.md](REPORT.md) for the full evidence.
