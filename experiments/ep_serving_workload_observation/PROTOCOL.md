# 真实负载下的 EP 服务观测协议

2026-10-24，首次 GPU 启动前冻结。研究现有服务在真实负载形状和真实内容下的瓶颈，不训练模型，不修改推理 kernel，不预设新的研究空白或必须加速。

## Benchmark 与数据的选择

MoE-CAP 是 MoE 专项 benchmark，MLPerf 有标准化 MoE 模型任务，vLLM bench/AIPerf 是服务压测工具；它们不自动提供真实生产到达。本轮沿用原生 vLLM 在线服务与标准流式指标，轻量客户端仅适配时间戳和 token-ID prompt，不把自制模型执行器作为基线。

两条数据线独立解释：

- Qwen-Bailian To-C/To-B 固定首256源行的小窗口。真实到达时间、输入输出长度、输入匿名块前缀；无真实文本。确定性普通 token 重建只用于形状回放，不推断原生产专家语义。丢弃输入加输出超过32768、输出超过2048等不可行项，记录原行，不截断、不补取。实际采用各文件前128条保留记录。
- WildChat 前256会话中按固定规则取得128条真实多轮输入，最大16384输入 token。用户 timestamp 缺失，assistant 完成时间不能当到达。采用外部控制到达，明确不是原始生产 trace。自然 EOS、最多512输出 token，不用固定64 token取代真实请求。

源 revision、许可、选择账本与失效v1见 TRACE_REVIEW.md、WORKLOAD_SOURCES.md 和 data。不得把Bailian到达与WildChat内容拼接后称原始真实配对；图像/file类匿名请求仅作token形状，不声称多模态复现。保留输入间完整匿名块匹配，但不保证冷启动及生成输出对应的生产cache命中率。

## 服务和必要对照

本地 Qwen3-30B-A3B-Instruct-2507 BF16，已有 vLLM0.30环境，不升级。DP2、TP1、EP2、allgather_reducescatter、EP weight filtering，默认 compile/CUDA Graph、prefix caching、chunked prefill。max model length32768，batch token2048，每rank maxseq32，GPU memory utilization0.75。日志须证明真实EP初始化，不把普通TP2当EP。

静态EP与原生EPLB分服务运行，同样两卡、相同请求/顺序/缓存重置规则。EPLB固定同步torch_nccl、window32、interval64、额外16个专家；参数用于有限窗口内确实触发，不宣称最优配置。额外显存/迁移成本全部保留，不把当前通信backend当作跨节点DeepEP最优结果。

性能模式默认无路由捕获、无profiler、无逐步balancedness同步日志。每个服务先做固定短warmup，正式阶段前等待前一阶段drain并清prefix cache。EPLB运行中映射/历史窗口不重置，因此它的跨阶段状态是结果的组成部分，不声称这是完美因果隔离或所有EPLB参数的结论。

接口核对补记（首次正式请求前）：显式设置 `VLLM_SERVER_DEV_MODE=1` 以注册清缓存端点，只监听localhost；验证HTTP200及返回success。每阶段另取起止metrics快照，周期采样继续保留；原生engine异步刷新仍可能造成边界滞后。已有环境没有本A800/专家形状的专用MoE调优表时使用框架默认选择，记录warning，不在本轮临时调kernel。

启动修正：run_001在采样warmup因PATH找不到已有venv的ninja失败，167.55秒/0.09308 GPU小时计入预算。后续为子进程显式前置已有venv/bin与CUDA/bin，环境不安装/升级；仍保留编译、CUDA Graph和原采样器。

run_002又因全局cuda软链指向12.4、不支持FlashInfer的compress-mode编译选项而失败，68.47秒/0.03804 GPU小时也计入。机器已有CUDA13.0，后续只在子进程设CUDA_HOME/CUDA_PATH与PATH到此版本，匹配torch的cu130；不改系统软链或禁用FlashInfer。

## 冻结观测矩阵

每服务、每条件128个请求、2次重复，阶段顺序在重复间轮换；主条件为To-C原速/4倍时间压缩、To-B原速/4倍压缩、WildChat外部1/4 QPS。时间压缩不是原生产速率。开放环发射，不用隐藏并发信号量改变到达；记录计划/实际发送漂移、实际在途数。单请求180秒超时；失败和客户端超时保留，不只报告成功者的尾部。若一阶段失败超过5%，停止更高负载扩展并标未覆盖，不临时改速率制造可用结果。

TTFT取首个含生成token的SSE事件，记录全部token IDs和事件时间；流事件可能包含多token，事件间隔不冒充精确逐token内部延迟。分列请求总耗时、首token后交付时间、token计数、finish_reason和自然EOS/截断。请求queue时间从服务端metrics取，不把客户端等待称服务端排队。每2秒抓原生metrics，保留running/waiting/KV/prefix/queue及P/D累积指标。主要报告逐条件p50/p95、失败、吞吐和发送漂移；128请求的p99只作描述，不作稳健尾部结论。

重复先按请求ID配对汇总，不将同题token或2次重复作独立样本；本轮为观测，不按小计时差宣布创新或可靠speedup。

## 独立诊断

路由：静态linear placement、16个预先等间隔选择的WildChat输入，非流式、16输出token，使用内置return_routed_experts。记录每层逻辑专家分布和静态rank需求。它是实际捕获的forward路由，不是执行时间；EPLB后不能用expert_id//64猜物理rank。独立诊断包含D2H，不能拿其耗时作主性能。

Profiler：原生服务短窗口，最多20个活跃iteration，记录真实Attention、MoE、NCCL、迭代context/decode形状。采用To-B首64个trace请求原速，输出仍保持trace目标长度。捕获上限可能只覆盖局部负载，按实际时间交集报告。诊断与无插桩性能分别保存，不从kernel累计时间直接推导请求关键路径，不把GPU等待间隙全部归因某一阶段。

## 预算和停止

最多同时两张闲卡，初始累计2 GPU小时，包括导入、装载、编译、失败和所有测量。静态和EPLB每session最多1500秒，路由/profile各最多300秒，先性能后诊断；启动前依剩余预算下调session上限，不增加累计总额。外部GPU任务进入时只停本项目进程组；端口只绑定127.0.0.1，不升级环境、不影响其他服务。

若默认配置无法启动，保留最小错误并只修复启动所需配置，不静默切eager作为强基线。若资源或不兼容使矩阵未完成，交付明确覆盖表和实际瓶颈证据，不以旧局部实验替代真实服务。

产物在本目录独立results/run_XXX，旧结果不覆盖。完成后更新实验台账和结论；语义路由、生产形状、profile推断分别标注。
