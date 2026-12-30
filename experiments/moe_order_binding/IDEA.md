# Idea 说明：MoE 中的顺序和变量绑定

## 想法

排除 token 词频和答案数字频率捷径后，检查专家内部是否编码了被查询变量的运算顺序和绑定关系。

## 实际测试

- Qwen3-30B-A3B
- 相同词汇、不同计算程序
- 中英文模板和未见变量结构
- 原始神经元读出、聚类模块和随机分组对照

## 结果

原始神经元能读出部分顺序信号，但聚类相对随机分组的增量区间跨零。主测试的实际计算质量不足以支持功能模块或加速结论。

## 结论

保留为表征诊断结果，不继续把它作为推理加速方案。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Order and variable binding inside MoE.

**Test**  Remove token-frequency shortcuts and test whether expert activations encode operation order and variable binding.

**Result**  Some order signal was readable, but the cluster increment crossed zero and the main task quality was too low to support a functional-module claim.

**Decision**  Keep the diagnostic result and stop treating it as an inference-acceleration route. See [REPORT.md](REPORT.md) for the full evidence.
