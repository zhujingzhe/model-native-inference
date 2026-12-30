# Idea 说明：MoE 专家内部任务模块

## 想法

专家内部可能包含跨题目和模板稳定的任务模块。识别这些模块后，期待建立更细粒度的专家解释或裁剪路径。

## 实际测试

- Qwen3-30B-A3B
- 专家内部激活读出
- 跨题目、跨模板的任务分类
- 局部干预和代码复核

## 结果

可以读出部分任务信息，但没有建立聚类模块的可靠因果重要性，也没有测得推理加速。

## 结论

该方向停留在表征观察层面，暂不进入稀疏执行或训练扩展。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  Task modules inside MoE experts.

**Test**  Read expert-internal activations across tasks and test whether local modules have causal importance or can support pruning.

**Result**  Task information was readable, but causal importance and inference speedup were not established.

**Decision**  Keep this as a representation study and do not extend it into sparse execution. See [REPORT.md](REPORT.md) for the full evidence.
