# 当前研究结论

更新于 2026-12-30。EP 方向已有记录保留，本次补充自推测解码的有限干预验证，未重启训练。返回[首页](../../README.md) · [Idea 索引](IDEA_INDEX.md) · [逐轮实验与原始证据](EXPERIMENT_INDEX.md)。

## 总体判断

EP 已推进到完整Qwen3-30B原生DP2+EP2的公开负载服务观测：静态/EPLB共3,072正式请求全部成功；Bailian真实形状与WildChat真实文本分开，不能拼成原生产复现。突发时maxseq准入与排队、无队列时D交付变慢均可观察。同步EPLB配置未改善p95，16条真实内容路由显示整体约49/51但部分层约34/66；后者不是GPU时间。短profile确认混合P/D，却有显著插桩扰动，不能据其占比确定正常关键路径。尚未确认新研究空白或净加速，约1.175 GPU小时、GPU已释放。见[真实服务报告](../experiments/ep_serving_workload_observation/REPORT.md)、[benchmark与来源](../experiments/ep_serving_workload_observation/TRACE_REVIEW.md)。

此前双卡受控调度和迁移窗口验证仍保留：六层原生路由执行的1,200次配对测量中，优先推进能提早部分chunk，但整体通常变慢，属于已有完成时间与公平性取舍；官方正defer大多不改变轨迹。迁移的跨形状误预算真实存在，但同形状guard和安全余量已处理大部分风险；额外并发校准没有稳定超过该强对照，无内部时间戳确认方向一致。输入仍为合成hidden/KV，H2固定候选交换不等价完整planner。见[受控报告](../experiments/ep_scheduling_validation/REPORT.md)、[文献边界](../experiments/ep_scheduling_validation/LITERATURE_BOUNDARIES.md)。这些数据不与新服务数字混为同一消融。

此前真实权重/历史末位置路由的单层重放中，token 装箱改善负载比却未得到稳定局部收益；该结果仍保留，不能与本轮混成一轮端到端实验。[单层报告](../experiments/ep_execution_probe/REPORT.md)

已有部分真实原型/框架延迟收益，但还没有证明它们来自“更好的类别神经元定位”。最新受控恢复训练没有超过全宽强草稿的预定门槛；MoE 观察支持内部表征可读出任务信息，尚不支持直接据此裁剪得到加速。

以下分别保留系统收益、神经元研究增量和质量契约，避免用一个数字替代整个结论。

## 双卡方案有相对 TP1 的收益，但不是同双卡最优

最终 vLLM 迁移在 Qwen3-8B BF16、两张 A800、batch1、greedy、固定 128 输出 token 且忽略 EOS 下，相对原生单卡 TP1，D speedup 为短任务 **1.1868×**、长输入 **1.0830×**、56 提示混合 **1.1395×**。同样两卡的原生 TP2 在短任务为 **7.200 ms/token**，快于本法的 **9.171 ms/token**。因此不能写成“双卡资源下超过原生 vLLM”。[最终迁移报告](../experiments/dual_gpu_pipeline/results/vllm_migration_20260926/FINAL_REPORT.md)

早期原型的 oracle 约 1.73× 仅描述理想预测空间；共同启用 CUDA Graph 的收益也不是推测机制的独立收益。最终框架测试的有限输出一致性，不追认早期 CleanQwen3 原型与官方模型等价。[原型初测](../experiments/dual_gpu_pipeline/DUAL_GPU_RESULTS_20260923.md)

## 单卡 self-draft 的工程收益与神经元贡献分开

9 月长任务的冻结 128 题、每题三次、低并发固定 64 token 中，全宽 W8 K8 原型 D 相对 R02 延迟降低约 **9.25%**；框架总请求相对默认原生 vLLM 降低约 **20.27%**。同轮 DFlash 降低约 **60.83%（2.55×）**，仍是更强对照。该轮完整答案有新错，未证明严格输出一致或 2 个百分点质量界限。[长任务总报](../experiments/sparse_self_draft/LONG_ROADMAP_REPORT.md) · [质量报告](../experiments/sparse_self_draft/LONG_ROADMAP_QUALITY_REPORT.md)

之后的框架 attention W8 跟进在旧开发题上进一步降低总请求耗时，但不是新的独立终测，也没有消除与 Native 的全部分歧。不能用之后另一个原型配置的正确性修复，给这些旧框架数字补上“无损”标签。[框架跟进](../experiments/sparse_self_draft/FRAMEWORK_FOLLOWUP_REPORT.md)

早期 Dense / MoE 公共执行路径分别约 1.445× / 2.379× 的改善同时用于 AR 基线；它们不属于稀疏推测净收益。逐神经元复杂梯度选择也未优于简单激活大小对照。[工程报告](../experiments/sparse_self_draft/ENGINEERING_REPORT.md) · [选择器报告](../experiments/sparse_self_draft/NEURON_USE_REPORT.md)

## 一致性修复已经继续推进，旧成本停止不是最终结论

| 阶段 | 当时发现 | 现在应如何理解 |
|---|---|---|
| 初始类别草稿 | 24/96 序列与原 AR 不同 | 当时不能宣称无损，类别优势与验证数值问题应分开 |
| 全部目标投影逐行 | 历史回归零分歧，但验证变慢，触发停止训练 | 只对该保守实现成立，不是训练或稀疏草稿不可能加速的证明 |
| selective_lt 验证器 | 保持原 AR 不变，历史回归通过，同时恢复批量效率 | 原型全宽草稿 D 约 1.34–1.35×；旧成本阻碍解除，但不是类别贡献 |
| 首种子恢复训练 | 真正完成训练、合并、W8 打包和重载 | 当前类别研究结论看下一节，不再说“恢复训练尚未启动” |

来源：[首次修复](../experiments/speculative_correctness/REPORT.md) · [验证器优化](../experiments/verifier_optimization/REPORT.md) · [恢复训练](../experiments/category_draft_recovery/REPORT.md)。

selective_lt 的收益限定单 A800、Qwen3-8B、batch1、自建原型与当前算子配置；并未因此证明超过 vLLM / DFlash，也不是任意输入或采样解码的数学无损证明。

## 类别草稿最新判断是门槛未通过

最新一轮于 2026-10-08 收尾。前 30 层 75% 宽度、末 6 层全宽，数学/代码各做通用与类别掩码，首种子各 128 步，同领域数据、步数与可训练参数量配对。部署实际加载恢复后的 W8 文件，不是误用原始切片权重。[恢复训练报告](../experiments/category_draft_recovery/REPORT.md)

| 比较与口径 | D speedup 及 95% 区间 | 判断 |
|---|---|---|
| 恢复类别 / 恢复通用，固定 K4、256 token | 1.0045× [0.9995, 1.0095] | 未达 1.03× 且下界大于 1 的类别主门槛 |
| 恢复类别 K8 / 全宽 W8 K8，固定 256 token | 1.0101× [0.9959, 1.0228] | 未达 D 延迟降低 5% 门槛 |
| 恢复类别 K4 / 全宽 W8 K8，自然 EOS | 1.0012× [0.9906, 1.0118] | 基本持平 |
| 恢复类别 K8 / 全宽 W8 K8，自然 EOS | 0.9707× [0.9508, 0.9889] | D 约慢 3.02% |

固定长度为 64 道开发题、每题三次；自然 EOS 为相同 64 题、每方法一次，区间反映按题重采样，不含三次自然请求计时确认。自然 EOS 均正常结束、零截断、未观察到 token 分歧。固定 256 的代码输出有 **82.39% 位置位于首次 EOS 之后**，其测速不能外推为完整请求收益。[固定长度记录](../experiments/category_draft_recovery/results/performance_256/analysis.json) · [自然 EOS 记录](../experiments/category_draft_recovery/results/natural/analysis.json)

可保留的结论是：缩宽使单轮更便宜，但有效接受量减少抵消了节省；本轮恢复训练没有带来可靠额外收益。未训练类别优势和 K8 下的部分同宽收益不能代替固定 K4 主归因。第二种子、新独立最终留出、vLLM / DFlash 适配均未启动，不能普遍否定类别信息或其他训练预算。[完成与范围记录](../experiments/category_draft_recovery/COMPLETION.json)

## 自推测解码暂不为整段耗时评分追加训练

[T02](../experiments/draft_repair_value/REPORT.md) 将 [T01](../experiments/speculative_trace_audit/REPORT.md) 提出的首错估值从待验证问题更新为本配置下的负结果，保留 C04 的训练结论。单 H100、16 道复用开发题、贪心至 EOS。按实测轮价，所有选法都能预知未来并切换 AR、全宽 K8、类别 K4 和类别 K8。35 个修复名额下，整段耗时排序比简单的本轮新增交付排序仅少用 0.049% 的预计 D，联合最优也只少用 0.467%，低于 2% 的投入线。477 个局部估值为正的事件中，仅 85 个单独开放后能改善整道题的最优时间。

固定只用缩宽 K8 时纠错空间更大，但修一次后沿新路径继续找首错，已能从 324 轮降到 304 轮，同预算最优为 301 轮。这些比较假设能免费注入正确答案，一次只改一个起点的首错。没有测量新训练样本权重的泛化收益，不能推广到其他草稿结构或服务负载。[主结果](../experiments/draft_repair_value/results/run_007/analysis/summary.json) · [事后逐步对照](../experiments/draft_repair_value/results/run_007/analysis/fixed_path.json)

另一张 H100 上[三遍真实重放](../experiments/draft_repair_value/results/run_009/analysis.json)逐轮匹配。相对按新增交付挑错，剩余时间价值和联合最优的总 D 分别降低 0.030% 和 0.451%。重放使用预定路径和提前取得的正确 token，线上收益未测。

## 神经元干预与 MoE 表征尚未形成加速依据

Dense / MoE 的等预算因果定位实验没有找到梯度选择超过随机与激活大小的稳定净收益。它测的是单 token 任务的修复/破坏，不是实际稀疏执行速度。[受控干预报告](../experiments/neuron_intervention/CAUSAL_REPORT.md)

MoE 一步任务里，专家内部激活可以跨题/模板读出操作，聚类特征表现较好；但一些随机分组也满分，小幅等规模抑制未建立特异因果增量。不能据此宣布发现了可删除而不影响计算的模块。[MoE 初测](../experiments/moe_neuron_modules/REPORT.md)

后续排除 token 词频捷径的顺序/变量绑定实验，原始神经元主测试读出 **92.5%**、聚类均值 **80%**、随机分组均值 **73.75%**；聚类优势区间 **[-0.50, +11.75] 个百分点**包含零。原模型实际只答对 **8/80**，所以高读出率不能解释为正确执行程序的必要神经元，更没有 speedup。[词汇控制报告](../experiments/moe_order_binding/REPORT.md)

## 尚未成立的结论

- “类别神经元定位带来了超过全宽强草稿的可靠净加速”。
- “原型优化已在 vLLM 或 DFlash 强基线上得到同样收益”。
- “探针可分类，所以这些模块具有因果必要性或可以安全裁剪”。
- “规定范围零分歧等价于所有输入无损”，或“固定 64/256 token 的优势等价于自然服务优势”。
- “48 GPU 小时计划已全部完成”：该链路已报告累计 3.6970 GPU 小时，在部署收益不足处停止扩展。

这些是既有研究线的证据边界，不是自动开启下一轮研究的待办。EP 本轮探索已单独登记，其他旧方向仍按各自授权范围处理。

## English summary

The evidence currently supports pausing the line that combines task partitioning,
activation-neuron collection, category subnets, and self-draft decoding for
inference speedup. In the tested Qwen3 configurations, category signals were
readable, but the resulting subnet did not beat a strong full-width control after
acceptance, verification, quality, and end-to-end cost were considered.

The repository also contains independent engineering results for verification,
EP serving observation, and multi-GPU prototypes. Those results are preserved,
but they do not establish an independent causal contribution from task-specific
neurons. The scope is limited to the models, kernels, datasets, hardware, and
service paths recorded in the reports.
