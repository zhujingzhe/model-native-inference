# EP 研究现状与选题边界

核对日期：2026-10-23。范围为 MoE 推理的专家并行，不包含训练负载均衡。结论是：多条宽泛想法已有直接先作，下一步应检验具体执行条件，尚不能宣布找到了明确文献空白。

## 已有工作覆盖到哪里

| 方向 | 代表工作与日期 | 已有机制及阅读边界 |
|---|---|---|
| 复制与放置 | [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB)，2025；[vLLM 集成](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) | 热专家复制、按估计负载打包；框架已支持周期重排与异步搬运。原 EPLB 仓库不负责预测负载。不能把动态迁移本身当新方法。 |
| 访存区间负载 | [METRO](https://arxiv.org/html/2512.09277v1)，2025-12-10 | memory-bound decode 下均衡激活专家数，而非只均衡 token；实机部分为 vLLM、8 A100。其他模型/硬件的一部分评估是模拟，不能混作实机。 |
| 混合区间成本 | [TEMPO](https://arxiv.org/html/2608.13057v2)，2026-08-14 v2 | 已考虑激活副本固定成本、GEMM tile 填充、通信与实际 makespan；收益取决于所处成本区间。不能把“多加一个成本特征”泛称空白。 |
| 跨层均衡 | [EasyBalance](https://arxiv.org/html/2608.07964v1)，2026-08-08 arXiv v1；[官方实现](https://github.com/yize-wu/EasyInfra) | 不迁移专家，联合调度不同层的 micro-batch 工作，利用热点互补；需要 micro-batching。公开实现是算法演示，范围应与完整在线服务区分。 |
| 预路由迁移 | [FreeBalance](https://arxiv.org/html/2608.14205v1)，2026-08-14；[Libra 代码](https://github.com/SNU-ARC/Libra)，ICLR 2026 | 提前预测专家工作，并利用前置计算窗口安排复制/迁移；FreeBalance 已有启动、带宽、拓扑及干扰余量。不能称其完全忽略迁移成本。 |
| 大 scale-up 在线均衡 | [UltraEP](https://arxiv.org/html/2606.04101v3)，2026-06-18 v3 | 设备端规划和 tile streaming 等机制，依赖大规模 rack 互连；不直接外推到两张 A800。前两版撤回状态与当前 v3 应分清。 |
| 细粒度重叠 | [COMET](https://arxiv.org/html/2502.19811v1)，2025-02-27；[tile-level signaling](https://arxiv.org/html/2607.19539v1)，2026-07-21 | 已研究通信/计算依赖、远程结果优先和 owner 对齐的 tile/segment；A100 相关实现更接近本机。 |
| 动态执行资源 | [Analytical Resource Management](https://arxiv.org/html/2609.07536v1)，2026-09-07；[Weave](https://arxiv.org/html/2609.21483v1)，2026-09-18 | 已研究 CTA 驻留、wave、ready 依赖和动态 SM 分配；主要覆盖 prefill，不能把论文局部时间相加的结果当完整在线 decode 实测。 |
| 到达不同步 | [CascadeEP](https://arxiv.org/html/2609.33252v1)，2026-09-27 | 面对 Attention 副本 ready 时间不同，异步启动专家并批处理已到 token；不是所有专家工作都必须等完整同步屏障这一点已有研究。 |
| P/D 与专家服务 | [ExpertPlex](https://arxiv.org/html/2607.18002v1)，2026-07-20；[AFORE](https://arxiv.org/html/2610.03203v1)，2026-10-02 | 已处理跨阶段阻塞、细粒度抢占、AFD 提前暴露路由及隐藏迁移；不能把泛泛“联合调度”视作增量。 |
| 专家与 KV 显存 | [CRAFT](https://arxiv.org/abs/2603.28768)、[WiSP](https://arxiv.org/html/2606.21868v1)、[VAMP](https://arxiv.org/html/2609.13537v1) | 已涉及专家副本与 KV 预算、在线调整、显存压力下的专家 offload / KV 驱逐选择；“副本多会挤 KV”不是新发现。 |
| 请求优先级与推进 | [QLLM](https://marchiesa.bitbucket.io/docs/chiesa/papers/2025-qllm-euromlsys.pdf)，EuroMLSys 2025；[Gimbal](https://arxiv.org/abs/2602.21626)，2026-03-02 v2 | 已有专家级抢占、优先级/aging 以及跨请求、引擎、专家层调度。只加 deadline 或年龄不能自动形成贡献。 |

上表日期区分 arXiv 版本与会议年份，不由检索引擎的抓取时间代替发表时间。公开 artifact 不充分的工作应对照其方法与适用范围，不能因为无法直接运行就忽略。

## EasyBalance 官方代码的关键边界

核对提交：`6327f7bf24086547de8f622f2a00fd763024b3e9`。以下只描述这个公开版本，不评价作者可能存在的内部实现。

- [cross_layer_balancer.py](https://github.com/yize-wu/EasyInfra/blob/6327f7bf24086547de8f622f2a00fd763024b3e9/easyinfra/schedule/cross_layer_balancer.py)：最大化聚合负载的利用率代理；已维护 `num_deferred_steps`，可用 `num_max_deferred_steps` 强制推进等待较久的 chunk。简单增加等待步数上限已有实现。
- [request.py](https://github.com/yize-wu/EasyInfra/blob/6327f7bf24086547de8f622f2a00fd763024b3e9/easyinfra/schedule/request.py)：存在请求追加接口，但公开 decode 分支尚未实现，请求调度位置仍有待办。
- [run_easybalance.py](https://github.com/yize-wu/EasyInfra/blob/6327f7bf24086547de8f622f2a00fd763024b3e9/run_easybalance.py)：公开演示每批生成一个新 token，默认关闭正数 defer 上限。
- [chunk.py](https://github.com/yize-wu/EasyInfra/blob/6327f7bf24086547de8f622f2a00fd763024b3e9/easyinfra/schedule/chunk.py)：划块阶段已有请求长度排序，Attention 也持有实际长度信息。因此不能说整个系统完全不考虑长度。

可进一步核查的区别，是上述 RunSet 打分没有直接使用墙钟等待、预计下一次 Attention ready 时间和请求剩余工作。**这是公开实现的适用范围线索，不是已经观察到的性能缺陷，也不是新颖性证明。**

## 优先验证的两个问题

### 跨层均衡是否改善了工作量，却损害请求推进

固定模型、路由、总工作量与专家映射，改变 micro-batch 的上下文长度和剩余层数。比较原 MaxUtil、官方已有正数 defer 上限、简单轮转，以及使用当前已知推进成本的选择。记录每个请求/批次的 ready、执行、defer、完成时间，保留完整 Attention→route→dispatch→expert→combine 链。

待证伪假设：逐步 FFN 利用率更优的 RunSet，可能让即将结束或能产生后续 ready 工作的批次等得更久，导致整轮完成时间或 SLO goodput 更差。潜在贡献必须来自可重复的失效条件与有效控制信号，而非把通用 aging 改名。

如果官方等待上限或简单轮转已解决，或者差异只存在于人工极端输入，就停止扩展。必须继续与 QLLM、Gimbal、ExpertPlex 排重。

### 提前搬专家的重叠窗口是否会随执行形状失准

在保持实际路由与迁移量相同的配对条件下，改变 KV 长度分布、prefill chunk 大小及连续批处理的形状。比较静态测时预算、FreeBalance 既有安全余量、按当前形状更新窗口的预算；记录迁移暴露在关键路径上的时间、Attention 自身是否被拖慢及端到端净收益。

如果现有余量已足够，或更新预算没有可靠净收益，就停止。FreeBalance 与 AFORE 已处理多种成本和重叠，此处仅是待验证的具体动态条件，不能称普遍空白。

## 备选机制诊断

低 batch 下细粒度 owner 对齐 / signaling 的额外 padding 与同步，可能抵消 overlap。但 owner 边界与 padding 已有先作，且本机没有相应通信库。本轮先使用已有后端，不把实现缺失当创新。只有在成熟兼容实现上出现稳定的选择边界，才值得研究何时切换执行粒度。

本轮实际数据见[单层报告](REPORT.md)，没有测量上述跨层或迁移假设。
