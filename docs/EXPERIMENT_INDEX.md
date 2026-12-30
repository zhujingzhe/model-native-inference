# 实验台账

更新于 2026-12-30。新增自推测解码首次拒绝的 H100 干预检查，未追加训练。返回[首页](../../README.md) · [当前结论](CONCLUSIONS.md) · [管理规则](WORKSPACE_GUIDE.md)。

这里按研究问题登记阶段入口，不代表互相独立的测试集。补测、同一 campaign 的分报告、历史回归复用都在行内标明。编号仅用于导航，不改变原实验 ID 或结果文件名。

各目录的简短 idea 说明见 [Idea 索引](IDEA_INDEX.md)。

## EP 执行探索

| 编号与阶段 | 实际完成范围与判断 | 报告与复现 | 原始证据 |
|---|---|---|---|
| EP01 单层成本与选题核对 | 2026-10-23 完成文献/官方代码阅读及 EP2 单 MoE 层重放；token 数装箱未见稳定局部收益；无内部事件的独立复测因空卡不足未启动；尚未确认新空白 | [报告](../experiments/ep_execution_probe/REPORT.md) · [研究现状](../experiments/ep_execution_probe/LITERATURE.md) · [协议](../experiments/ep_execution_probe/PROTOCOL.md) · [复现](../experiments/ep_execution_probe/REPRODUCE.md) | [run_002](../experiments/ep_execution_probe/results/run_002/) · [统计](../experiments/ep_execution_probe/results/run_002/analysis.json) · [冲突中断](../experiments/ep_execution_probe/results/run_001_status.json) |
| EP02 跨层推进与迁移窗口 | 2026-10-24完成六层原生路由EP2的1,200配对测量；推进优先仅得到已有mean/tail取舍。H2主矩阵1,080条，另余量与固定计划无内部事件确认各360条；额外校准未超过正确同形状guard。无服务净加速/新空白结论，保守0.70312 GPU小时，本轮GPU作业结束 | [总报告](../experiments/ep_scheduling_validation/REPORT.md) · [协议](../experiments/ep_scheduling_validation/PROTOCOL.md) · [复现](../experiments/ep_scheduling_validation/REPRODUCE.md) · [文献边界](../experiments/ep_scheduling_validation/LITERATURE_BOUNDARIES.md) | [H1](../experiments/ep_scheduling_validation/results/h1_run_002/) · [H2](../experiments/ep_scheduling_validation/results/h2_run_8401/) · [固定计划确认](../experiments/ep_scheduling_validation/results/h2_minimal_fixed/) · [预算](../experiments/ep_scheduling_validation/BUDGET.json) |
| EP03 真实负载在线服务 | 2026-10-24完成Qwen3-30B原生DP2+EP2：静态/EPLB共3,072正式请求全部成功，另16真实内容路由＋64 profile诊断。突发触maxseq排队、无队列D变慢；同步EPLB未改善尾延迟，但非默认/最优参数。profile扰动明显，尚无新空白/净加速。含两次启动失败共1.174955 GPU小时，GPU已释放 | [总报告](../experiments/ep_serving_workload_observation/REPORT.md) · [benchmark选型](../experiments/ep_serving_workload_observation/TRACE_REVIEW.md) · [协议](../experiments/ep_serving_workload_observation/PROTOCOL.md) · [复现](../experiments/ep_serving_workload_observation/REPRODUCE.md) | [静态](../experiments/ep_serving_workload_observation/results/run_003_static/analysis.json) · [EPLB配对](../experiments/ep_serving_workload_observation/results/run_004_eplb/analysis.json) · [路由](../experiments/ep_serving_workload_observation/results/run_005_routes/routes_analysis.json) · [profile v2](../experiments/ep_serving_workload_observation/results/run_006_profile/profile_analysis_v2.json) · [归档](../experiments/ep_serving_workload_observation/results/final_archive/manifest.json) |

## 双卡流水线

共同源码与原型复现入口：[inference1/README.md](../experiments/dual_gpu_pipeline/README.md)。D01–D08 使用自定义 CleanQwen3，不能与官方模型或 vLLM 的数字直接混排。它与官方模型有已知 bias/RMSNorm 实现差异。

| 编号与阶段 | 执行状态及结果范围 | 主报告 | 原始证据 |
|---|---|---|---|
| D01 双卡初测 | 已完成；真实预测未超过单卡 Graph；oracle 1.730× 只是理想对照 | [初测报告](../experiments/dual_gpu_pipeline/DUAL_GPU_RESULTS_20260923.md) | [Graph 结果](../experiments/dual_gpu_pipeline/results/dual_gpu_graph_20260923.json) |
| D02 第 28 层分段取消 | 已完成小试；batch1 相对单卡 Graph 吞吐约 +3.01%，不是 kernel 抢占 | [分段报告](../experiments/dual_gpu_pipeline/DUAL_GPU_SEGMENTED_RESULTS_20260923.md) | [原始结果](../experiments/dual_gpu_pipeline/results/dual_gpu_segmented_20260923.json) |
| D03 融合与停止点 | 已完成；慢轮影响总计时，未确立稳定额外收益 | [融合报告](../experiments/dual_gpu_pipeline/DUAL_GPU_FUSED_RESULTS_20260923.md) | [原始结果](../experiments/dual_gpu_pipeline/results/dual_gpu_fused_20260923.json) |
| D04 早层预测头 | 已完成；层 18 / 停止点 16 在 8 条留出上吞吐约 +8.98% | [预测头报告](../experiments/dual_gpu_pipeline/DUAL_GPU_EARLY_PREDICTOR_RESULTS_20260923.md) | [训练与测速](../experiments/dual_gpu_pipeline/results/early_predictor_pilot_20260923/) |
| D05 多数据集搜索 | 已完成；短任务收益较大，跨语言长输入收益较小 | [多数据集报告](../experiments/dual_gpu_pipeline/results/multidata_predictor_20260923/run/REPORT.md) | [准确率与时序](../experiments/dual_gpu_pipeline/results/multidata_predictor_20260923/run/) |
| D06 固定 17 层混合训练 | 已完成；同轮短任务相对旧预测器约 +4.26%，不作跨轮相减 | [混合训练报告](../experiments/dual_gpu_pipeline/results/mixed_predictor_20260923/run/REPORT.md) | [同轮相对比较](../experiments/dual_gpu_pipeline/results/mixed_predictor_20260923/run/relative_to_old.json) |
| D07 层与停止点搜索 | 已完成；选择层 18，未证明全局最优；长输入额外收益不明确 | [搜索报告](../experiments/dual_gpu_pipeline/results/layer_checkpoint_search_20260923/REPORT.md) | [冻结清单](../experiments/dual_gpu_pipeline/results/layer_checkpoint_search_20260923/manifest.json) |
| D08 D 阶段计时补测 | 已完成；短任务 D 1.2408×，长输入 1.1106×；复用 D07 题目，不是新留出 | [D 阶段报告](../experiments/dual_gpu_pipeline/results/layer_checkpoint_search_20260923/DECODE_REPORT.md) | [原始计时](../experiments/dual_gpu_pipeline/results/layer_checkpoint_search_20260923/performance_decode.json) |
| D09 原生 vLLM 迁移 | 已完成有限正结果；相对 TP1 有收益，同双卡 TP2 更快 | [最终报告](../experiments/dual_gpu_pipeline/results/vllm_migration_20260926/FINAL_REPORT.md) | [结果目录](../experiments/dual_gpu_pipeline/results/vllm_migration_20260926/) · [复现入口](../experiments/dual_gpu_pipeline/vllm_migration/README.md) |

D09 的报告层级：[FINAL_REPORT](../experiments/dual_gpu_pipeline/results/vllm_migration_20260926/FINAL_REPORT.md) 汇总结论；[EXECUTION_REPORT](../experiments/dual_gpu_pipeline/results/vllm_migration_20260926/EXECUTION_REPORT.md) 记录重叠与 KV；[NATIVE_PREDICTOR_REPORT](../experiments/dual_gpu_pipeline/results/vllm_migration_20260926/NATIVE_PREDICTOR_REPORT.md) 保存原生预测头负结果。[VLLM_MIGRATION_PLAN](../experiments/dual_gpu_pipeline/VLLM_MIGRATION_PLAN.md) 是历史计划，不是执行状态。

## 神经元观察与干预

基础项目：[llm-modules](../references/llm-modules/README.md)，为模块发现论文实现与本地运行资产。它对整段文本的神经元激活作聚合，后续样本类别读出不是逐 token 输出预测。该项目与下表的干预实验分开管理。

| 编号与阶段 | 执行状态及结论 | 主报告与设计 | 原始证据与复现 |
|---|---|---|---|
| N01 Dense / MoE 缩放干预 | 已完成探索；观察到修复与破坏，没有确立模块门控优于简单对照；不测 speedup | [REPORT](../experiments/neuron_intervention/REPORT.md) | [dense_v2](../experiments/neuron_intervention/results/dense_v2/) · [moe_v2](../experiments/neuron_intervention/results/moe_v2/) · [运行说明](../experiments/neuron_intervention/README.md) |
| N02 等预算因果定位 | 已完成受控负结果；两模型各 512 题，梯度选择未超过随机 / 激活大小的主比较门槛 | [CAUSAL_REPORT](../experiments/neuron_intervention/CAUSAL_REPORT.md) · [协议](../experiments/neuron_intervention/CAUSAL_PROTOCOL.md) | [主比较](../experiments/neuron_intervention/results/v3_primary_comparisons.json) · [dense_v3](../experiments/neuron_intervention/results/dense_v3/) · [moe_v3](../experiments/neuron_intervention/results/moe_v3/) |

N02 控制更严格，但与 N01 的任务和预算并不完全相同，不能把前后正确率直接相减为定位器收益。

## 稀疏草稿与框架实验

共同代码目录：[稀疏自推测](../experiments/sparse_self_draft/)。该项目有独立 Git 仓库；其 README 中较早的“最新”不代表整个研究线现状。S08 是长任务总报，S09 是之后的框架开发跟进；再往后的正确性与恢复训练见 C01–C04。

| 编号与阶段 | 执行状态及结论 | 主报告与协议 | 原始证据与复现 |
|---|---|---|---|
| S01 稀疏窗口与层组恢复 | 已完成机制探索；接受长度改善未抵消成本，非闭环 D benchmark | [REPORT](../experiments/sparse_self_draft/REPORT.md) · [PROTOCOL](../experiments/sparse_self_draft/PROTOCOL.md) | [dense_main](../experiments/sparse_self_draft/results/dense_main/) · [moe_main](../experiments/sparse_self_draft/results/moe_main/) · [运行说明](../experiments/sparse_self_draft/README.md) |
| S02 Graph / KV / bonus 闭环 | 已完成负结果；优化 AR 下 Dense 0.913×、MoE 0.840× | [RUNTIME_REPORT](../experiments/sparse_self_draft/RUNTIME_REPORT.md) · [协议](../experiments/sparse_self_draft/RUNTIME_PROTOCOL.md) | [dense_runtime_main](../experiments/sparse_self_draft/results/dense_runtime_main/) · [moe_runtime_main](../experiments/sparse_self_draft/results/moe_runtime_main/) |
| S03 公共执行优化与 W8 草稿 | 已完成；推测相对优化后 AR 为 Dense 1.086×、MoE 0.946×；与公共优化收益分开 | [ENGINEERING_REPORT](../experiments/sparse_self_draft/ENGINEERING_REPORT.md) · [说明](../experiments/sparse_self_draft/ENGINEERING_NOTES.md) | [汇总](../experiments/sparse_self_draft/results/engineering_summary.json)；复现命令在报告 |
| S04 宽度与末层精度 | 已完成；Dense 32 新题 D 1.160×，MoE 缩宽未回本；不是严格 AR 一致结论 | [WIDTH_REPORT](../experiments/sparse_self_draft/WIDTH_REPORT.md) · [协议](../experiments/sparse_self_draft/WIDTH_PROTOCOL.md) | [width_holdout](../experiments/sparse_self_draft/results/width_holdout/)；复现命令在报告 |
| S05 神经元选择 | 已完成；复杂梯度未超过激活大小，最终仅 19/32 序列与 AR 一致 | [NEURON_USE_REPORT](../experiments/sparse_self_draft/NEURON_USE_REPORT.md) · [协议](../experiments/sparse_self_draft/NEURON_USE_PROTOCOL.md) | [neuron_holdout](../experiments/sparse_self_draft/results/neuron_holdout/) · [选择记录](../experiments/sparse_self_draft/results/neuron_mask_selection/) |
| S06 R00 / R02 | 已完成并按门槛停止；数值诊断、同预算分配，R02 未过扩展门槛；历史题不是全新留出 | [ROADMAP_EXPERIMENT_REPORT](../experiments/sparse_self_draft/ROADMAP_EXPERIMENT_REPORT.md) · [协议](../experiments/sparse_self_draft/ROADMAP_EXPERIMENT_PROTOCOL.md) | [r00_audit](../experiments/sparse_self_draft/results/r00_audit_20260930/) · [r02_budget](../experiments/sparse_self_draft/results/r02_budget_20260930/) |
| S07 R03 / R07 | 已完成并按门槛停止；均值补偿、块内宽度未可靠超过 R02 | [R03_R07_REPORT](../experiments/sparse_self_draft/R03_R07_REPORT.md) · [协议](../experiments/sparse_self_draft/R03_R07_PROTOCOL.md) | [首轮](../experiments/sparse_self_draft/results/r03_r07_20260930/) · [复测](../experiments/sparse_self_draft/results/r03_r07_repeat_20260930/) |
| S08 长任务与强基线 | 已完成；全宽 W8 K8 在限定低并发条件有收益，DFlash 更快；完整答案新错未消除 | [LONG_ROADMAP_REPORT](../experiments/sparse_self_draft/LONG_ROADMAP_REPORT.md) · [协议](../experiments/sparse_self_draft/LONG_ROADMAP_PROTOCOL.md) | [逐项证据矩阵](../experiments/sparse_self_draft/results/longrun_20260930/COVERAGE.md) · [原始目录](../experiments/sparse_self_draft/results/longrun_20260930/) · [复现](../experiments/sparse_self_draft/LONG_ROADMAP_REPRODUCE.md) |
| S09 框架 attention W8 | 已完成开发回归；旧 32 题总请求约降低 4.528%，不是新终测，未修复与 Native 的全部分歧 | [FRAMEWORK_FOLLOWUP_REPORT](../experiments/sparse_self_draft/FRAMEWORK_FOLLOWUP_REPORT.md) · [协议](../experiments/sparse_self_draft/FRAMEWORK_FOLLOWUP_PROTOCOL.md) | [结果](../experiments/sparse_self_draft/results/framework_followup_20260930/) · [复现](../experiments/sparse_self_draft/FRAMEWORK_FOLLOWUP_REPRODUCE.md) |

S08 的以下文件是同一次长任务的分报告，不额外计为新独立终测：

- [原型与机制](../experiments/sparse_self_draft/LONG_ROADMAP_BATCH_AB_REPORT.md)。
- [MoE 分支](../experiments/sparse_self_draft/LONG_ROADMAP_MOE_REPORT.md)。
- [框架、并发与多 GPU](../experiments/sparse_self_draft/LONG_ROADMAP_FRAMEWORK_REPORT.md)。
- [自然 EOS 与完整答案](../experiments/sparse_self_draft/LONG_ROADMAP_QUALITY_REPORT.md)。
- [执行过程记录](../experiments/sparse_self_draft/LONG_ROADMAP_PROGRESS.md)，状态以最终总报为准。

这些不同阶段的数据、配置和正确性契约不同，不应把各阶段 speedup 连起来当成同一消融曲线。

## 类别草稿与一致性修复

这是连续的四轮工作，不是四条互不相关的研究方向。阅读顺序为 C01 → C02 → C03 → C04；当前训练结论看 C04，验证器实现看 C03，首次分歧定位看 C02。

| 编号与实验 | 实际完成范围和判断 | 报告 / 协议 / 复现 | 关键证据 |
|---|---|---|---|
| C01 未训练类别掩码 | 已完成；同宽类别胜通用，但慢于全宽，72/96 序列与 AR 一致；未得到合格的无损强草稿 | [报告](../experiments/category_neuron_selection/REPORT.md) · [计划](../experiments/category_neuron_selection/PLAN.md) · [复现](../experiments/category_neuron_selection/REPRODUCE.md) | [正式记录](../experiments/category_neuron_selection/results/test/) · [掩码](../experiments/category_neuron_selection/masks/) · [证据检查](../experiments/category_neuron_selection/EVIDENCE_CHECK.json) |
| C02 保守一致性修复 | 2026-10-02 完成 A/B，成本门槛停止 C/D；历史回归通过，逐行验证太慢。该成本阻碍后来被 C03 解除 | [报告](../experiments/speculative_correctness/REPORT.md) · [协议](../experiments/speculative_correctness/PROTOCOL.md) · [复现](../experiments/speculative_correctness/REPRODUCE.md) | [首次分歧](../experiments/speculative_correctness/results/a_state/first_divergence.json) · [成本](../experiments/speculative_correctness/results/b_cost/) · [完成记录](../experiments/speculative_correctness/COMPLETION.json) |
| C03 验证器效率修复 | 2026-10-03 完成；selective_lt 保持原 AR，在规定回归内零分歧，原型 D 约 1.34–1.35×；非类别贡献 | [报告](../experiments/verifier_optimization/REPORT.md) · [协议](../experiments/verifier_optimization/PROTOCOL.md) · [复现](../experiments/verifier_optimization/REPRODUCE.md) | [perf64](../experiments/verifier_optimization/results/perf64/) · [perf256](../experiments/verifier_optimization/results/perf256/) · [成本门槛](../experiments/verifier_optimization/results/cost_gate/) |
| C04 首种子受控恢复训练 | 2026-10-08 收尾；数学/代码 × 通用/类别各 128 步，打包重载闭环完成；类别增量与超过全宽门槛未达，未开第二种子/新终测/框架适配 | [报告](../experiments/category_draft_recovery/REPORT.md) · [协议](../experiments/category_draft_recovery/PROTOCOL.md) · [复现](../experiments/category_draft_recovery/REPRODUCE.md) | [自然 EOS](../experiments/category_draft_recovery/results/natural/) · [固定 256](../experiments/category_draft_recovery/results/performance_256/) · [训练与权重](../experiments/category_draft_recovery/training/) · [审计](../experiments/category_draft_recovery/AUDIT.json) |

### 恢复训练资产不要混淆

- 正式四组为 `training/math_global`、`math_category`、`code_global`、`code_category`，保存 128 步检查点、曲线、合并 BF16 和打包 W8；`math_category_smoke` 仅是冒烟。
- [data](../experiments/category_draft_recovery/data/) 是使用的数据与排重记录；[data_initial](../experiments/category_draft_recovery/data_initial/) 是未使用的早期候选，不登记为训练数据。
- [teacher](../experiments/category_draft_recovery/teacher/) 是教师轨迹 / KV / logits；[windows](../experiments/category_draft_recovery/results/windows/) 保存重载与同前缀诊断。
- [profile_256](../experiments/category_draft_recovery/results/profile_256/) 是插桩诊断，不混入正式性能时间。
- C02–C04 是原 48 GPU 小时计划的分阶段推进，累计报告消耗 3.6970 GPU 小时；不能把上限 48 写成实际花费，也不能说原计划全部执行。

## 自推测解码跨阶段复核

2026-12-29 的 [T01 复核](../experiments/speculative_trace_audit/REPORT.md) 复用 S08、S09、C01–C04 的旧数据，0 GPU 小时。C04 自然 EOS 下，事后逐题九选一比全宽 K8 少用 2.64% 的 D 时间。旧原型的验证路径会影响接受统计，同输出子集的整题选择变化按固定成本估计不足 0.5%。[空分片补丁](../experiments/speculative_trace_audit/empty_split.patch) 通过离线编译及 CPU 解释器检查，未应用到原实现，尚无 GPU 性能结论。

[协议](../experiments/speculative_trace_audit/PROTOCOL.md) · [逐题复核](../experiments/speculative_trace_audit/results/run_001/) · [固定候选和分片计数](../experiments/speculative_trace_audit/results/run_002/) · [内核检查](../experiments/speculative_trace_audit/results/run_003/) · [选择代价](../experiments/speculative_trace_audit/results/run_004/) · [同题成本估算](../experiments/speculative_trace_audit/results/run_005/) · [8 题逐轮路径估算](../experiments/speculative_trace_audit/results/run_006/)

2026-12-30 的 [T02 首次拒绝干预](../experiments/draft_repair_value/REPORT.md) 按用户要求核验 T01 的挑错建议。单 H100、Qwen3-8B、自然 EOS、16 道旧开发题，2577 个起点、480 个首错事件、700 次修正后重验。按同卡实测轮价，35 个名额下，按剩余耗时挑选比最好的简单规则预计少用 0.049% 的 D，联合最优仅少用 0.467%。未通过 2% 筛选线，停止这项训练建议。限定允许预知路径、局部首错可免费修复的反事实。

[协议](../experiments/draft_repair_value/PROTOCOL.md) · [复现](../experiments/draft_repair_value/REPRODUCE.md) · [原始 GPU 轨迹](../experiments/draft_repair_value/results/run_007/) · [主比较](../experiments/draft_repair_value/results/run_007/analysis/summary.json) · [固定草稿补充对照](../experiments/draft_repair_value/results/run_007/analysis/fixed_path.json) · [CPU 辅助检查与评分修正](../experiments/draft_repair_value/CPU_FINDINGS.md)

T02 的[完整重放](../experiments/draft_repair_value/results/run_009/analysis.json)在另一张 H100 上独立完成。4 种路径 × 16 题 × 3 遍逐轮和逐 token 核对通过。按各遍总 D 中位数，剩余耗时排序和同预算联合最优相对简单规则分别少用 0.030% 和 0.451%。这些路径预先知道动作与正确 token。含中断累计 0.26189 GPU 小时，均已释放。见[执行记录](../experiments/draft_repair_value/RUNS.md)。

## MoE 专家内模块

| 编号与实验 | 执行状态及结论 | 报告 / 协议 / 复现 | 原始证据 |
|---|---|---|---|
| M01 条件化专家内观察 | 2026-10-12 完成；可跨题/模板读出任务，但等规模小干预未建立特异因果增量；没有加速测量 | [报告](../experiments/moe_neuron_modules/REPORT.md) · [协议](../experiments/moe_neuron_modules/PROTOCOL.md) · [复现](../experiments/moe_neuron_modules/REPRODUCE.md) | [pilot_v1](../experiments/moe_neuron_modules/results/pilot_v1/) · [干预统计](../experiments/moe_neuron_modules/results/pilot_v1/intervention_summary.json) |
| M02 同词汇的顺序与绑定 | 2026-10-12 完成；原始神经元读出 92.5%，聚类相对随机增量区间跨零，原模型主测试仅答对 8/80；未做加速 | [报告](../experiments/moe_order_binding/REPORT.md) · [协议](../experiments/moe_order_binding/PROTOCOL.md) · [复现](../experiments/moe_order_binding/REPRODUCE.md) | [run_v1](../experiments/moe_order_binding/results/run_v1/) · [统计](../experiments/moe_order_binding/results/run_v1/analysis.json) · [事后诊断说明](../experiments/moe_order_binding/DIAGNOSTIC_ADDENDUM.md) |

论文代码下载在 M01 的 [upstream](../experiments/moe_neuron_modules/upstream/)；仓库版本和附录边界见 [SOURCE_REVIEW](../experiments/moe_neuron_modules/SOURCE_REVIEW.md)。它们是参考代码，不是另外完成的模型加速实验。

## 历史计划和未验收探索

[AGENT](roadmaps/README.md) 中的路线图与阶段摘要、`PREDICTOR_FINDINGS.md`、各 `*_PLAN.md` 保存历史决策。目录里的 smoke、失败、中断、重试和开发筛选记录保留原位，不以其存在推断成功，也不删除为“垃圾”。

未独立验收的早期脚本、框架副本、旧部署与路径问题见[目录管理说明](WORKSPACE_GUIDE.md)。旧聊天提案不作为已运行证据；EP01/EP02为单层/多层及迁移窗口受控验证，EP03才是完整原生服务的小窗口观测，仍不代表多节点Wide-EP或完整生产复现。

## English summary

This index is a navigation table for completed runs. It separates EP serving,
GPU pipelines, neuron intervention, sparse self-drafting, verifier correctness,
and category-draft recovery so that speed, quality, and correctness results are
not combined into one metric.

The active experiment directories use English names. Each idea has an
`IDEA.md`, while `REPORT.md`, `PROTOCOL.md`, and `REPRODUCE.md` remain the
authoritative files for evidence, validity conditions, and commands.
