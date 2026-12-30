# 真实负载下的 EP 服务观测

日期：2026-10-24（Asia/Shanghai）。静态EP、EPLB、独立路由和profile均已结束；本轮GPU工作结束，其他旧研究线未恢复。

结论：已经建立可追溯的真实负载观测入口，正式请求全部成功；目前看到准入排队、执行中流式变慢和同步EPLB周期成本，**尚未确认新研究空白或净加速**。下一步优先降低测量扰动、定位无队列时的decode增长，不继续凭全局专家计数设计均衡器。

## 回答的是什么

这轮从受控单层/六层重放，推进到**完整原生模型的在线服务**。目标是定位值得解释的性能现象，不修改调度算法，不预设一定发现EP研究空白，也不宣布新加速。

找到的工具并非同一层次：

| 工具或研究 | 适合回答 | 本轮如何使用 |
|---|---|---|
| [MoE-CAP](https://github.com/Auto-CAP/MoE-CAP) | MoE成本、质量、性能与专家分布 | 专项benchmark参考；未安装其patch或冒称官方分数 |
| [MLPerf](https://github.com/mlcommons/inference/blob/master/language/deepseek-r1/README.md) | 指定模型、数据、LoadGen和质量约束下的标准结果 | 本机换Qwen模型不能称正式MLPerf |
| [vLLM bench serve](https://docs.vllm.ai/en/latest/benchmarking/cli/) / [AIPerf trace replay](https://github.com/ai-dynamo/aiperf/blob/main/docs/benchmark-modes/trace-replay.md) | 在线请求、流式指标、到达回放 | 保留原生vLLM服务；小客户端只适配冻结trace/token IDs及逐事件证据，不自造模型执行器 |
| [DODOCO v2](https://arxiv.org/abs/2605.20982v2) | 真实文本与mock路由、架构及EP扫描的差异 | 提醒合成形状与语义路由必须分开；该差异已有研究，官方完整harness下载尚未核实 |

更完整的来源、版本、许可、其他候选及不采用原因见[选型核对](TRACE_REVIEW.md)。本轮实际跑的是“原生服务＋冻结负载客户端”，不是运行上述每个benchmark。

## 两条真实数据线，不能拼成一个生产复现

1. [Qwen-Bailian](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912)：To-C/To-B真实到达、输入/输出长度和匿名16-token块关系。没有原文；本地确定性普通token重建保留输入间前缀，但不是原生产token或专家路由。原速与4倍时间压缩分列。图像/file请求只回放token形状，不执行原多模态操作；也不重现原集群模型、容量和完整缓存历史。
2. [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M)：128条公开真实多轮输入，保留实际历史和语言。其时间字段不能可靠作为用户到达，因此外部控制1/4 QPS，明确不称原生产trace。自然EOS、512输出上限，截断单列，不作任务质量成绩。

各自固定源前256记录并依预定规则选择，不按性能重选。实际生产形状线用前128条保留请求；To-C准备时排除的源166/186行不在正式前128内。WildChat有8条重复输入，按原选择规则保留；128条不等于128个独立语义样本。准备v1的token计数错误已作废，正式用v2；来源和hash见[真实内容记录](WORKLOAD_SOURCES.md)。

## 实际配置与计量

Qwen3-30B-A3B-Instruct-2507 BF16，vLLM0.30.0，A800-SXM4-80GB两卡；Attention DP2、TP1、专家EP2。日志确认linear placement、每rank64/128专家；不是TP2冒充EP。原生FlashAttention2、Triton MoE、compile/CUDA Graph、prefix cache、chunked prefill保留；通信为allgather/reduce-scatter，未安装DeepEP/NIXL或升级环境。

该后端聚合/广播token再合并结果，不等价按稀疏路由只发送到目标rank；专家分配计数不能直接当网络流量失衡。本轮也没有EP关闭或TP2的同资源对照，不给出EP相对TP的加速结论，更不代表多节点Wide-EP。

每rank maxseq32、batch token2048、model length32768、显存比例0.75。静态服务权重约29.93GiB/rank、KV约28.11GiB/306,992 token/rank。本A800/专家形状缺专用MoE调优表，框架使用默认配置；这不是所有backend/硬件的最优性能。

正式条件每种128请求×2重复，第二遍轮换阶段顺序。每阶段drain、清prefix cache；EPLB映射/窗口不重置。开放环，不用隐藏客户端并发限流；计实际发送漂移。失败、usage/token计数、EOS/length保留。指标每2秒原生抓取，起止另取快照；engine异步刷新及采样遗漏短峰值的边界保留。路由/profile独立运行，不混入正式耗时。

TTFT是首个生成token事件；SSE间隔只称事件停顿，不默认每事件1token或GPU逐tokenITL。表中先按同一source取两次测量中位，再对128source取分位；都是描述性观测，不作独立样本显著性检验。两卡供本项目使用，但整机CPU、NFS和其他GPU未独占。

## 静态 EP 已完成的现象

[run_003分析](results/run_003_static/analysis.json)，1,536正式请求＋4warmup，12阶段完整，无传输失败、缺记录、shape/usage不一致。每种条件仍是同128source重复，不是1,536个新输入。

| 负载 | TTFT p50 / p95（秒） | 请求总耗时p50 / p95（秒） |
|---|---:|---:|
| To-C 原速 | 0.092 / 0.845 | 6.323 / 14.728 |
| To-C 4倍压缩 | 1.515 / 9.191 | 14.996 / 25.850 |
| To-B 原速 | 0.217 / 1.158 | 2.834 / 7.085 |
| To-B 4倍压缩 | 0.655 / 4.013 | 4.542 / 7.598 |
| WildChat 1 QPS | 0.076 / 0.109 | 6.431 / 7.252 |
| WildChat 4 QPS | 0.080 / 0.140 | 11.529 / 14.061 |

### 现象一：突发时排队，并不等于KV耗尽或专家失衡

To-C/To-B 4倍压缩的原生queue均值约2.872/1.174秒，两engine running采样峰达到32/32；waiting采样峰分别21/21、25/24。对应KV峰约28.6%/27.1%与8.7%/10.9%，无preemption。

这支持先检查固定maxseq/token准入限制及prefill/decode执行成本；**尚不证明提高maxseq一定更快**，增加并发可能进一步拖慢D。两engine的queue/decode均值接近，目前没有单rank持续严重拖尾的证据。专家内部负载与通信时间尚需独立诊断，不能从请求数或KV使用率直接推断。

### 现象二：几乎不排队，也可能流式变慢

WildChat 4QPS的原生queue均值约13微秒，服务decode均值仍由约4.908秒增至9.425秒，SSE事件间隔p95由14.18ms增至44.39ms。这是进入执行后的延迟增长，不能只用排队解释。

但两个重复中，同一source的输出长度分别有20/128（1QPS）、27/128（4QPS）不同；自然EOS策略中159/256及157/256触512上限。因此这不是严格相同生成工作量的因果消融，更不是完整答案质量确认。后续应分开批形状、算子/通信、生成长度变化，而非把增长全归给EP。

### 现象三：需要定位共享停顿，而非把每个受影响请求当独立异常

To-C原速有27个超过250ms的SSE事件间隔，**全部在第一遍，第二遍为0**。其中25条流在phase22.627–22.629秒近乎同时恢复，各停顿约0.807秒；另外2条在phase1.572秒左右恢复，最大约1.082秒。这是共享停顿，不是27个独立异常；尚未完成GPU关键路径归因。

原生日志也确实报告warmup/首正式阶段附近的`fused_moe_kernel`、`_gumbel_sample_kernel`推理期JIT，说明启动warmup没有覆盖所有后续形状；**未证实22.6秒的簇就是JIT**，不能用猜测解释。跨服务按静态后EPLB固定顺序、共享JIT缓存，不能将小差异直接当因果收益。正式阶段的发送漂移p95均不超过约1.93ms，但少量最大值达231.5ms，客户端CPU/写盘异常也必须保留，不能归给EP。

## EPLB 与独立诊断

EPLB正式测量已完成，[run_004分析与配对检查](results/run_004_eplb/analysis.json)，也是1,536正式请求、零传输失败/缺失/shape及usage违例。固定window32、interval64、16额外专家、同步torch_nccl，不代表默认或最优参数；同步更新、额外显存和kernel形状变化均计入。实际EPLB权重约33.31GiB/rank，KV容量243,984 token/rank（静态306,992），固定显存预算下可用KV确实减少；不能把容量变化全部归因于某一种buffer。

正式阶段清缓存之后，原生`Rearranging experts sync mode`→`Rearranged experts`持续出现，典型0.24–0.27秒。排除初始化`(profile)`和ready前dummy记录后，能证明真实负载中执行了重排并提交映射；没有现成map差异/字节计数，**不把每周期等同非零跨卡搬运，也不把整个耗时称搬运时间**。

| 负载 | TTFT p95：静态 / EPLB（秒） | 总耗时p95：静态 / EPLB（秒） |
|---|---:|---:|
| To-C 原速 | 0.845 / 1.033 | 14.728 / 21.628 |
| To-C 4倍压缩 | 9.191 / 10.321 | 25.850 / 30.587 |
| To-B 原速 | 1.158 / 1.674 | 7.085 / 8.462 |
| To-B 4倍压缩 | 4.013 / 4.700 | 7.598 / 9.729 |
| WildChat 1 QPS | 0.109 / 0.220 | 7.252 / 10.834 |
| WildChat 4 QPS | 0.140 / 0.227 | 14.061 / 17.634 |

**该同步配置未改善这轮尾延迟。** 不能把它推广为所有EPLB无效，或直接称为新的调度空白。[NVIDIA指南](https://nvidia.github.io/TensorRT-LLM/latest/developer-guide/moe-perf-guide.html)已经提醒小batch的在线均衡成本与端到端收益需要一起评估。本轮不含默认异步EPLB、其他间隔/窗口、不同冗余预算、TP2或其他通信backend的对照。

还有正确性/工作量边界：1536个逐次配对中579个完整token序列不同；四种固定长度形状线的输出长度仍全部匹配，序列一致约85.2%–90.6%。WildChat的1/4QPS序列一致仅36/256、29/256，长度不同62/256、72/256。**未诊断分歧成因，也不把它自动解释为浮点误差或质量下降。** 这是既有服务的观测，不是输出一致/质量保证；同输出子集统计也有选择偏差，不用于宣布全体speedup。

静态自身两遍WildChat完整序列也仅28/128、21/128一致，跨配置差异不直接证明EPLB搬错权重；EPLB的WildChat截断为157/256、155/256。EPLB To-B4x发送漂移p95为63.7ms（静态约1.36ms），实际到达存在额外混杂；其TTFT差异不能全归EPLB。

EPLB的WildChat1/4QPS分别出现1531/1526个>250ms SSE事件间隔，静态对应均为0；这些事件影响228/229个逐次请求（各256），不是独立样本。原生同步周期及流式停顿是清晰成本线索，但本轮未逐事件重建完整因果关键路径。EPLB还有多token SSE事件，不将间隔直接称逐tokenITL。

GPU session总时长静态约797.6秒、EPLB约789.1秒，但启动分别约190.2/118.5秒。后者启动复用了编译缓存，不能用797.6/789.1声称服务加速；正式请求指标才是本轮对照。

### 独立真实内容路由：整体接近均衡，不代表每层均衡

[路由分析](results/run_005_routes/routes_analysis.json)，16条预先固定的WildChat输入全部成功；独立重读npy复核一致。6,498个forward位置（6,263 prefill＋235 decode），311,904个token×layer路由行全部有效，无sentinel/重复/越界；16/16满足prompt＋generated−1的精确位置检查。

- 所有token×layer加权：静态rank0/rank1需求为48.97%/51.03%；等请求加权的rank0均值为49.88%，两种口径分开。
- 第16层（从0计）为33.79%/66.21%；prefill与decode分别约33.67%/66.33%、36.92%/63.08%。

这仅证实局部偏斜可被跨层汇总掩盖，不是新发现，不是运行时间或可获得speedup的估计。每题仅13–16个生成token，不能外推长decode、全部WildChat或真实生产路由。不同层的同一expert ID并非同一专家，不能将跨层累积的ID热度解释为单个功能专家。

### 独立 profile：确有混合执行，但插桩明显失真

[run_006](results/run_006_profile/)回放To-B前64请求、原速、trace输出长度，全部成功，原生配置max_iterations=20。捕获两个GPU trace，真实execute注释中可见同一次context＋generation，例如一个forward含1,333个context token和2个generation token；这是混合prefill/decode实际存在的结构证据。

但64请求插桩阶段总计约81.93秒，不能作正式性能。两个rank的profiler停止/导出明显不对称：GPU0捕获kernel跨度约37.18秒，GPU1约3.09秒。**不能据此宣称GPU0正常利用率只有4.5%，也不能把其NCCL比例当正常服务瓶颈。** 区间并集、累计kernel时间和真正可移除关键路径不是同一个量。

同名execute注释有CPU/GPU两份，原v1的40个事件不等于40个iteration；[v2分析](results/run_006_profile/profile_analysis_v2.json)保留raw事件并分别计CPU/GPU：每rank实际20个CPU scope＋20个GPU镜像，混合CPU scope分别14/12个。本次没有产出预期的`Iteration(...)`原生日志，因此不伪造日志级step计时；混合执行依据实际trace注释。路由来自16条WildChat，而profile来自匿名To-B形状，不能把两条诊断拼成同一执行的因果证据。

## 下一步建议收束在哪里

**先定位“无队列但decode变慢”的执行原因，不立即设计新均衡器。** 这是当前比“全局专家计数是否均衡”更具体的入口，但不是已确认的研究空白。

下一轮最小对照应固定真实文本、输出长度口径和warmup，使用低干扰采样/时间线分别确认小batch、较大batch及混合prefill的算子、通信和host等待；先解决本轮profiler扰动。再比较同资源TP2/EP2、可用的更强通信/默认异步EPLB配置。只有在正确warmup、准入预算和已有异步保护后仍反复出现明显尾部代价，才讨论新的机制。

扩展真实服务结论还需更长连续生产窗口、多个窗口/独立复测、输出上限更充分的自然EOS、稳态SLO goodput与突发恢复；本轮128请求小窗口不估计最大可持续QPS，也不证明跨节点Wide-EP。未自动追加这些GPU实验。

## 证据、失败与复现

run_001缺子进程ninja路径，run_002使用了全局cuda软链的12.4编译器而不支持FlashInfer选项，均在正式请求前失败。只给本项目子进程选择机器已有CUDA13及venv/bin；不改全局软链、不升级、不切eager。失败占用也计入2 GPU小时上限。

[冻结协议](PROTOCOL.md) · [复现命令](REPRODUCE.md) · [原生接口边界](SERVING_NOTES.md) · [预算/环境/源码归档](results/final_archive/manifest.json)。实际保守占用**1.174955 GPU小时**，含两次失败、装载、编译、请求、诊断和清理；上限2。只使用GPU3/7，均已释放，未停止其他用户任务。不以旧block结果替代本轮内容；没有模型训练、框架kernel改造、新算法或净加速成果。

数据准备、GPU进程组保护、SSE假服务集成及统计/路由/profile解析共**68项CPU单测通过**。实际运行覆盖、失败和未覆盖范围见[覆盖表](COVERAGE.md)。
