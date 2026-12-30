# Idea 说明：真实负载下的 EP 服务观测

## 想法

把受控单层和多层重放推进到真实请求形状，观察 EP 服务中的排队、流式 decode 和负载均衡现象，寻找可证伪的系统问题。

## 实际测试

- Qwen3-30B 原生 DP2 加 EP2 服务
- 真实请求形状与真实文本分别回放
- 静态分片、同步 EPLB、独立路由和 profile
- 正式请求成功率、队列、流式时间和路由分布

## 结果

建立了可追溯的真实负载观测入口，观察到准入排队和执行中 decode 变慢。同步 EPLB 没有稳定改善尾延迟，也没有确认新的研究空白或净加速。

## 结论

作为服务观测记录归档，不继续凭全局专家计数设计均衡器。完整报告见 [REPORT.md](REPORT.md)。

## English summary

**Idea**  EP serving under realistic workloads.

**Test**  Replay realistic request shapes and text to observe admission, streaming decode, routing, and load balance in an EP service.

**Result**  The service observation path is reproducible, but synchronous EPLB did not stably improve tail latency and no new research gap or net speedup was confirmed.

**Decision**  Archive the observation and do not design a new balancer from global expert counts. See [REPORT.md](REPORT.md) for the full evidence.
