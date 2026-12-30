# H1 正式运行独立核查

核查日期：2026-10-24。对象为 [h1_run_002](results/h1_run_002/)，未修改原始结果、runner 或分析程序；核查只使用 CPU，CUDA 未初始化。

结论：这次受控真实 GPU block 实验执行完整、调度与数值不变量通过。进度优先确实改变完成时间分布，作用不完全来自 CPU 决策成本；但其代价是更差的部分尾部/总完成时间和更长等待，符合已知的短任务优先取舍。本轮尚未确立超出现有调度思想的增量，更没有完整服务或 EasyBalance 论文性能结论。

## 实际范围与来源

- [design.json](results/h1_run_002/design.json)：Qwen3-30B-A3B-Instruct-2507，真实 BF16 权重，物理层 30–35（零起点），EP2，A800 卡 3/7。输入 hidden 和 past KV 为合成值，路由来自实际执行的原生 router。
- 八种形状：Q=16/64，KV 全 512 或混合 64/512/4096/16384，剩余层数全 6 或混合 2/4/6/6。
- 每种形状三个输入 draws，每方法五次重复；五种方法分别执行 online 与合法 warmup 轨迹的 replay。
- [completion.json](results/h1_run_002/completion.json) 为 completed=true；[资源守护记录](results/h1_run_002_status.json) 为 exit_code=0、无停止原因，预留双卡用量 0.412567488 GPU 小时。被外部进程打断的 [h1_run_001](results/h1_run_001/) 保留，不混入本次正式统计。
- [analyze_h1.py](analyze_h1.py) 先合并两 rank，再按同一输入/方法取五次中位数。以下描述性比值对 24 个 case-draw 等权取几何平均，定义为 MaxUtil 耗时 / 候选耗时；不是完整服务 speedup，置信区间以最终总报告为准。

## 完整性与因果链检查

直接读取两份 rank 原始记录并重建每轮 ready、当前层、age 与已完成集合，调用固定官方选择器或对应简单策略重新选择。实际检查通过：

| 检查项 | 结果 |
|---|---|
| 两 rank 记录 | 每 rank 1200，共 2400；合并为 1200 个配对 trial |
| 汇总单元 | 240 个，每个五次重复；时间线诊断每单元一次 |
| block 执行记录 | 50400，无缺失、重复层或额外 Attention/FFN |
| 调度决策 | 19540，选择、ready 顺序、age 与逐层推进全部匹配 |
| 有阶段事件的 block | 10080，Attention→routing→dispatch→FFN→combine→residual 顺序均有效 |
| 完成时间 | 与各 chunk 最后一层 residual_end 对应，不是 CPU 提交时间 |
| 路由计数 | 每 block 等于 2×Q×8；同一输入跨方法/重复/rank 的全局 counts 不变 |
| 数值和路由 | 1200 配对 trial 全部 all_exact=true、route_equal=true；这是当前 block 范围验证 |
| 核查错误 | 上述重建检查零错误 |

CPU 决策未使用未来路由。Replay 的轨迹来自对应 online warmup；它移除了在线 count readback 和重新决策，因此仅用于隔离调度顺序影响，不能作为可部署主结果。

前置 [smoke trace](results/h1_smoke/profile_rank0.json) 另核实了真实后端：每 rank 24 次 PyTorch memory-efficient Attention、24 次 vLLM fused_experts（48 个 fused_moe_kernel）、72 次 NCCL AllGather 和 24 次 BF16 ReduceScatter。正式运行没有重新启用 profiler；其后端沿用相同 runner 和配置。

## 官方 defer 控制实际起了多少作用

24 个 case-draw 中：

- defer4 的选中轨迹全部与无界 MaxUtil 相同。无界 MaxUtil 观测最大 age 为 3，尚未触发 cap=4。
- defer2 只有 `q16_kv_mixed_depth_uniform`、draw0 的轨迹改变，其最大 age 从 3 降到 2；其余 23 个 case-draw 轨迹相同。
- 该唯一改变中，defer2 在第六轮强制将一个等待 chunk 加入，使该轮执行四个 chunk，总轮数从 10 减到 9。原始 [rank_0.json](results/h1_run_002/rank_0.json) 的对应 online/replay 决策均保留。

因此“在有正值 defer 对照后，进度优先的平均完成时间仍改善”是当前实验事实；它说明步数上限与平均完成时间目标不同。由于上限几乎未激活，不能据此宣称已有等待上限普遍失效，也不能把同轨迹方法间的计时波动归因于 cap。

## 观察到的取舍

| 方法 | online 总 wall 比值 | replay 总 wall 比值 | online 平均 chunk 完成比值 | replay 平均 chunk 完成比值 | 最大 age |
|---|---:|---:|---:|---:|---:|
| 官方 defer2 | 0.9991 | 1.0028 | 0.9969 | 1.0017 | 2 |
| 官方 defer4 | 0.9989 | 1.0007 | 0.9985 | 1.0014 | 3 |
| 轮转 | 1.0375 | 0.9996 | 1.0427 | 1.0056 | 1 |
| 进度优先 | 1.0158 | 0.9650 | 1.1546 | 1.0915 | 6 |

轮转的 online wall 在 24 个 case-draw 中 23 个较快；replay 只有 11 个较快且几何平均基本持平。每个完整 block 工作负载的累计 CPU 选集时间（非单轮决策）跨输入平均为 MaxUtil 约 1.099 ms、轮转约 0.044 ms；两者 replay 累计决策均约 0.057–0.058 ms。这支持该 wall 改善主要与当前实现的在线选集成本有关，不支持宣称轮转提高了 GPU 执行效率。

进度优先的平均完成时间 online 在 24/24 个 case-draw 改善，replay 在 23/24 改善，说明完成顺序本身具有可重复影响。相对官方 defer2/defer4，online 平均完成时间也在所有 24 个 case-draw 改善；replay 分别为 23/24 和 24/24。唯一相对 MaxUtil 没改善的 replay 为 `q16_kv_uniform_depth_mixed`、draw1。

但进度优先 replay 总 wall 在 19/24 个 case-draw 更慢；总体比值 0.9650，且最大等待 age=6，高于无界 MaxUtil 的 3、defer2 的 2 和轮转的 1。等剩余层数时，进度策略会先连续完成部分 chunk，让另一个等待，属于已知的短剩余工作优先取舍。不能只展示平均完成时间而省略 makespan/等待退化。

## 统计与解释边界

`analyze_h1.py` 已把仅 repeat0 具有的等待事件单列为 `timeline_diagnostics`，n=1；没有把该诊断当五次无插桩中位数。正式性能中仍保留执行必需的 stream 依赖和完成事件，不能称“完全没有内部事件”。

`routing_count_wait_and_readback_cpu_ms` 包含等待已提交 GPU Attention/dispatch 的时间，不能与 GPU 时间相加，也不能全部称为额外 CPU 开销。`dispatch_to_ffn_ms` 包含跨轮 defer、CPU 选集以及同一 RunSet 内前序 FFN 排队；不能全部解释为延期。Online/replay 的差还涉及同步和重叠机会，不可直接相减为精确组件成本。

Token 利用率代理的跨输入平均值为 MaxUtil 约 0.9621、轮转 0.9375、进度优先 0.9413。这是 token count 指标，不能冒充实际 GPU 利用率；指标更高与完成时间目标不一致已有先作，本次不将这一点当新发现。

本次四组 global chunk 各包含两 rank 的本地计算，完成时间按两 rank 的较大值合并；这些不是在线真实请求的 TTFT/SLO。没有动态到达、完整 48 层、真实 prompt 前缀或成熟服务调度器。因此，本轮可以验收“受控真实执行中存在均值完成时间、总完成时间、等待之间的取舍”，不能验收“发现新的服务性能缺陷或确认研究空白”。

已与另一代理的 [H1_FINDINGS.md](H1_FINDINGS.md) 交叉核对，完整性、选集轨迹、defer 触发和完成时间取舍结论一致。其主表按每个形状先求三个 draw 耗时均值再取比值，本文件采用跨 case-draw 几何平均；数值口径不同，不能直接相减为额外收益。
