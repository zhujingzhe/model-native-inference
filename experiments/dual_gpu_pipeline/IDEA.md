# Idea 说明：双卡早层预测与流水线

## 想法

用一张卡提前计算浅层结果，另一张卡继续完整模型，期待通过流水线重叠减少单请求延迟。

## 实际测试

- Qwen3-8B BF16 目标模型
- 早层预测、分段执行、CUDA Graph 和 vLLM 迁移
- 固定长度请求、greedy 解码和双卡对照
- 同时记录原型引擎与原生 TP 基线

## 结果

部分原型相对单卡有收益，但同样双卡资源下原生 TP 对照更快。早期 CleanQwen3 原型与官方模型存在实现边界，不能把早期数字当成通用服务加速。

## 结论

保留为系统原型记录，不继续扩展当前流水线。完整报告见 [README.md](README.md) 和相关报告文件。

## English summary

**Idea**  Two-GPU early prediction and pipelining.

**Test**  Use one GPU for shallow prediction while the other continues the full model, then compare against native tensor parallelism.

**Result**  Some prototypes beat single-GPU baselines, but native TP on the same two GPUs was faster. The early CleanQwen3 prototype also has implementation differences from the official model.

**Decision**  Keep the system prototype as historical evidence and stop extending this pipeline. See [README.md](README.md) and its linked reports for the full evidence.
