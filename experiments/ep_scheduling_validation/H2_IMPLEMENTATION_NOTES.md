# H2：真实 Attention 窗口与专家迁移的阶段回放

实现日期：2026-10-24。文件准备不等于完成 GPU 实验，实际结果由独立运行目录记录。

## 文献边界

[FreeBalance 原文 §3.3、Eq.9–10](https://arxiv.org/html/2608.14205v1) 的预算为 `C(s)=alpha_ab+[S(ea)+S(eb)]/beta_ab`、`B_l=max(0,T_attn_first_same_type-delta)`。它针对固定输入形状按 Attention 类型复用首层 profile，包含安全余量，并逐链路、逐 rank 约束预算。交换不能冲突、须有正收益，确定性排序让各 rank 重建同一计划；原始 router 始终决定最终计算。本文只检验窗口成本，固定冲突无关的交换顺序，不复现预测器或官方 planner。

跨形状冻结一个 profile 是额外压力诊断，不能称作官方 FreeBalance。`paper_same_shape_guard` 对每个形状重新 profile，并采用同样安全余量，是必须保留的对照。

## 实际计算和数据

- Qwen3-30B-A3B-Instruct-2507 第 16 层的实际 BF16 Attention 权重，使用 Transformers 的 Qwen3MoeAttention、RoPE 和 SDPA；两张卡各执行一个真实 Attention 模块。
- 合成 residual 输入。前缀 KV 由该模块的 K/V 投影、K norm 和 RoPE 得到；不是模型自然生成前缀。固定缓存仅覆盖当前 query 槽位，重复运行不增长 KV。
- 默认 Attention CUDA Graph；窗口默认 `--window-execution graph`，每卡单图从共同 start 分叉 Attention 与迁移 stream，再在本卡汇合，避免 Python 将搬运延迟到 Attention 之后。`--window-execution eager` 保留最初主机提交方式作诊断；prefill mask 使用右下对齐的因果位置，decode q=1 可以访问全部已有 KV。
- 每卡 8 个实际专家，逻辑 ID 为 0–7、64–71；迁移拷贝 gate/up 的合并矩阵和 down 矩阵。一个专家 9 MiB，双向交换一个专家对实际搬运 18 MiB。
- 固定 top-8 逻辑路由与路由权重；交换只改变逻辑专家到本地槽位的映射。专家计算使用现有 vLLM fused_experts。token gather 和结果求和由 GPU peer copy 实现，不能称为成熟 NCCL all-to-all 后端。
- 默认真实计算形状覆盖 q=1/16/128、batch=1/4、prefix KV=0/128/2048/8192；Attention 与专家权重搬运在不同 CUDA stream 上执行。

## 五个对照

| 方法 | 交换策略 |
|---|---|
| no_migration | 保持原专家放置 |
| serial_all | Attention 完成后串行交换全部候选 |
| frozen_reference_guard | 仅诊断：跨形状冻结参考窗口，使用同一安全余量 |
| paper_same_shape_guard | 每个当前形状 profile Attention，按孤立搬运累计成本和同一余量限制交换 |
| shape_overlap_guard | 额外启动校准：真实并发运行各候选交换数，限制暴露在窗口外的增量；正式测量使用独立重复 |

最后一组需要形状级校准，不是免费在线决策；所有校准纳入资源预算。它与论文相同形状预算若选择相同交换数，应报告没有观察到机制增量。跨形状冻结组变慢本身不足以证明改进优于 FreeBalance。

风险语义：论文 guard 把 δ 从 Attention 窗口中减去，额外并发 guard 则将 δ 作为联合窗口可接受增量。因此相同数值并不代表等风险；增加 δ 对两个规则的宽松程度作用相反，必须连同交换数和实际尾部解释。正式 runner 冻结后保留这个设计边界，不据观察结果改策略。

所有 rank 使用同一交换前缀；累计拷贝成本取两卡中的最大值，Attention 可用窗口取两卡中的最小值再减相同余量，因此共同 count 需同时满足两卡和同一条链路预算。这里使用真实累计搬运 cost profile，未拟合论文的 alpha/beta 参数。

Attention 的参考形状和当前形状都通过 count=0 的同款窗口图、图内 Attention events 测量，先预热三次，防止把外部 event 到主机 graph.replay 的提交间隔加入可用预算。各候选 count 的并发校准也先预热三次。

`serial_all` 给出完整交换的未隐藏代价，其候选数可能大于预算组；比较调度收益时须同时报告交换数、最终 rank 负载和专家阶段成本，不能仅凭迁移时长下结论。

## 计时和正确性

每条记录包含：Attention 单独时间、并发 Attention 时间及其比值、双向搬运时间、GPU0 等待两卡全部事件后的窗口时间、窗口加专家计算的阶段时间，以及包括主机提交/同步的实际墙钟时间。阶段墙钟不能命名为完整请求 E2E。

每卡另存从本地 start 到 copy start、copy end、Attention end、expert end 的偏移，以及 Attention/copy 时间区间交集。copy 实际发起已晚于 Attention 完成时，不把该形状的暴露搬运归因为 GPU 争用。rank 间的 host 提交偏移没有当成跨设备 elapsed_time 直接相减。

每轮在计时外重置 receiving bank，源 bank 保持只读；这是独立迁移事件回放。搬运后的所有权重与源 BF16 字节逐项精确比较，未迁移槽位亦核对。输出同时记录 bitwise_equal 和容差比较。专家重新分组会改变求和顺序，因此容差通过不等于逐 token 无损。

固定交换前缀不是收益优化器；随机固定逻辑路由的部分交换可能并不改善负载，原文的正收益候选筛选未在此重现。每条正式记录保存交换后的 rank 路由行数，便于剔除把无收益迁移当有效均衡的解释。任何搬运字节、有限值或容差验证失败均停止后续计时；精确比较失败单独保留，不能宣称无损。

当前单主机控制两卡，短 Attention 下 Python 提交时差可能消耗窗口；该成本在 wall 中体现。它限制对更强分布式实现的外推。若 CUDA Graph 或 backend 不支持某形状，应记录失败并停止该配置，不更换计算或偷偷退化为 sleep。

窗口图通过当前环境已有 libcudart 的 UVA `cudaMemcpyAsync(...,cudaMemcpyDeviceToDevice)` 捕获跨卡地址间真实 peer DMA；事先双向启用 peer access。两张卡各自单图 replay，仍保留卡间 host launch skew。孤立搬运成本同样由图内 CUDA event 计量，每个候选 count 预热三次后再测，避免把首次 peer 初始化和 Python 双卡提交时差拟合成 NVLink 带宽。零候选交换的 payload overlap 显式记为 0。

技术冒烟 `results/h2_smoke/` 是旧 eager-window 提交方式，20 条输出容差和搬运字节通过，但部分交换不逐位一致。其首次两次 copy 校准受到冷启动污染，导致累计成本单调包络错误地偏高；该运行仅保留为测量问题定位，不能用于判断同形状预算无效。修正只改变预热与执行提交方式，正式形状、种子、安全余量和策略须在新运行前冻结。

第一轮图版技术冒烟 `results/h2_graph_smoke/` 在 `cudaMemcpyPeerAsync` capture 时返回 CUDA 900（StreamCaptureUnsupported），未产生正式测量；该 API 不能在本环境里直接捕获，因此改用 CUDA 支持的 UVA D2D async copy。失败目录原样保留。

`results/h2_graph_smoke2/` 验证 UVA DMA 图可以校准，但窗口图用外部 timing event 直接 fork stream 触发 IllegalState；依赖关系已改用 `external=False` 的内部 event，时间戳仍用独立 `external=True` event。正式复测需验证这次修正，不能将失败图的结果补写为成功。

`--timing-components minimal` 复用同样图操作和交换选择，但移除图内外部计时节点，只保留 fork/join 依赖与外层总阶段 GPU event / wall。其记录没有 Attention/拷贝内部细分字段，不能补造这些数字。启动校准仍用诊断图并单独计预算；正式之前固定本选项。只有 minimal 与 diagnostic 方向一致时，才讨论小幅阶段时间收益。

最终计时确认实际使用独立 [h2_fixed_plan_confirmation.py](h2_fixed_plan_confirmation.py)，读取 `results/h2_run_8401/` 的 count 计划并原样执行，不重新校准；因此计划 count 的不同不是本轮 minimal 确认的混杂因素。结果见 [H2_FINDINGS.md](H2_FINDINGS.md)。

## 运行接口

CPU 检查（不占 GPU）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 ../dual_gpu_pipeline/.venv-vllm030/bin/python -B -m unittest -v test_h2_overlap
```

由根代理先保留两张空卡并检查 NVLink，再统一执行。以下物理卡号仅为命令占位，需要替换为已保留卡号：

```bash
CUDA_VISIBLE_DEVICES=6,7 ../dual_gpu_pipeline/.venv-vllm030/bin/python -B h2_overlap.py --out results/h2_run_001 --seconds 1100
```

单次脚本默认至多 1100 秒，两卡占用上限约 0.612 GPU 小时；模型装载和校准包含在脚本时限，根代理仍须加外层超时覆盖意外卡住。启动校准和单个 CUDA 操作不能硬中断，预算按外层守护进程实际占用核算。

快速 smoke：`--shapes 1:1:128 1:16:2048 --reference-shape 1:16:2048 --repeats 2 --calibration-repeats 2 --seconds 180`。完整 shape sweep 冻结后再增加重复，不凭结果改变参考形状或余量。

`--seed` 控制 Attention 输入、前缀和固定路由，同时控制方法顺序；默认 8401。若正式协议采用多个 draw，应在运行前冻结种子，例如 8401/8402/8403，并各写入新的结果目录。

Attention 每卡生成器使用 `seed*100+rank`，保证相邻 draw 不重复另一张卡的同一输入；同 draw、同形状的各策略始终使用完全相同的输入和路由。

## 向完整模型扩展的接口

`StageReplay.window()` 提供独立交换前缀、Attention runner、串行/并发选择和 `with_tail` 开关。完整模型应替换合成 prefix 和固定路由，以同一 residual 输入生成真实 router，并纳入预测、确定性计划、commit、dispatch/combine、后续层及请求延迟。在此之前，本脚本只能回答窗口是否存在、并发是否拖慢，以及阶段收益上界。
