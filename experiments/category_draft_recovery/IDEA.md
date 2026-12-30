# Idea 说明：任务类别草稿恢复训练

## 想法

先用任务类别选择较窄的神经元子网，再用同预算 LoRA 恢复训练，期待类别草稿同时保持较低单轮成本和较高接受率。

## 实际测试

- Qwen3-8B，数学和代码类别
- 前 30 层保留 75% FFN 宽度，末 6 层保持全宽
- 通用掩码和类别掩码配对
- 每组训练 128 步，导出并重新装载 W8
- 固定长度、自然 EOS、输出一致性和单轮成本均有检查

## 结果

类别恢复训练没有超过全宽 W8 K8 强对照。K4 基本持平，K8 的有效交付量不足以抵消单轮成本和验证开销。正确性范围内通过，但类别增量和净加速门槛未通过。

## 结论

本轮不继续第二种子或同方向训练。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Category-conditioned draft recovery training.

**Test**  Train a narrow task-conditioned neuron subnet with the same budget and test whether recovery training improves acceptance without losing the per-round cost advantage.

**Result**  The recovered category draft did not beat the full-width W8 K8 control. Correctness passed, but category gain and net speedup did not.

**Decision**  Pause further seeds and training for this direction. See [REPORT.md](REPORT.md) for the full evidence.
