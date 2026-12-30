# 实验台账

更新：2026-10-19。当前研究暂停。返回[首页](../README.md) · [当前结论](CONCLUSIONS.md) · [管理规则](WORKSPACE_GUIDE.md)。

这里按研究问题登记 26 个阶段入口，不代表 26 份互相独立的测试集。补测、同一 campaign 的分报告、历史回归复用都在行内标明。编号仅用于导航，不改变原实验 ID 或结果文件名。

## 双卡流水线

共同源码与原型复现入口：[inference1/README.md](../LLM_mem/work/inference1/README.md)。D01–D08 使用自定义 CleanQwen3，不能与官方模型或 vLLM 的数字直接混排。它与官方模型有已知 bias/RMSNorm 实现差异。

| 编号与阶段 | 执行状态及结果范围 | 主报告 | 原始证据 |
|---|---|---|---|
| D01 双卡初测 | 已完成；真实预测未超过单卡 Graph；oracle 1.730× 只是理想对照 | [初测报告](../LLM_mem/work/inference1/DUAL_GPU_RESULTS_20260923.md) | [Graph 结果](../LLM_mem/work/inference1/results/dual_gpu_graph_20260923.json) |
| D02 第 28 层分段取消 | 已完成小试；batch1 相对单卡 Graph 吞吐约 +3.01%，不是 kernel 抢占 | [分段报告](../LLM_mem/work/inference1/DUAL_GPU_SEGMENTED_RESULTS_20260923.md) | [原始结果](../LLM_mem/work/inference1/results/dual_gpu_segmented_20260923.json) |
| D03 融合与停止点 | 已完成；慢轮影响总计时，未确立稳定额外收益 | [融合报告](../LLM_mem/work/inference1/DUAL_GPU_FUSED_RESULTS_20260923.md) | [原始结果](../LLM_mem/work/inference1/results/dual_gpu_fused_20260923.json) |
| D04 早层预测头 | 已完成；层 18 / 停止点 16 在 8 条留出上吞吐约 +8.98% | [预测头报告](../LLM_mem/work/inference1/DUAL_GPU_EARLY_PREDICTOR_RESULTS_20260923.md) | [训练与测速](../LLM_mem/work/inference1/results/early_predictor_pilot_20260923/) |
| D05 多数据集搜索 | 已完成；短任务收益较大，跨语言长输入收益较小 | [多数据集报告](../LLM_mem/work/inference1/results/multidata_predictor_20260923/run/REPORT.md) | [准确率与时序](../LLM_mem/work/inference1/results/multidata_predictor_20260923/run/) |
| D06 固定 17 层混合训练 | 已完成；同轮短任务相对旧预测器约 +4.26%，不作跨轮相减 | [混合训练报告](../LLM_mem/work/inference1/results/mixed_predictor_20260923/run/REPORT.md) | [同轮相对比较](../LLM_mem/work/inference1/results/mixed_predictor_20260923/run/relative_to_old.json) |
| D07 层与停止点搜索 | 已完成；选择层 18，未证明全局最优；长输入额外收益不明确 | [搜索报告](../LLM_mem/work/inference1/results/layer_checkpoint_search_20260923/REPORT.md) | [冻结清单](../LLM_mem/work/inference1/results/layer_checkpoint_search_20260923/manifest.json) |
| D08 D 阶段计时补测 | 已完成；短任务 D 1.2408×，长输入 1.1106×；复用 D07 题目，不是新留出 | [D 阶段报告](../LLM_mem/work/inference1/results/layer_checkpoint_search_20260923/DECODE_REPORT.md) | [原始计时](../LLM_mem/work/inference1/results/layer_checkpoint_search_20260923/performance_decode.json) |
| D09 原生 vLLM 迁移 | 已完成有限正结果；相对 TP1 有收益，同双卡 TP2 更快 | [最终报告](../LLM_mem/work/inference1/results/vllm_migration_20260926/FINAL_REPORT.md) | [结果目录](../LLM_mem/work/inference1/results/vllm_migration_20260926/) · [复现入口](../LLM_mem/work/inference1/vllm_migration/README.md) |

D09 的报告层级：[FINAL_REPORT](../LLM_mem/work/inference1/results/vllm_migration_20260926/FINAL_REPORT.md) 汇总结论；[EXECUTION_REPORT](../LLM_mem/work/inference1/results/vllm_migration_20260926/EXECUTION_REPORT.md) 记录重叠与 KV；[NATIVE_PREDICTOR_REPORT](../LLM_mem/work/inference1/results/vllm_migration_20260926/NATIVE_PREDICTOR_REPORT.md) 保存原生预测头负结果。[VLLM_MIGRATION_PLAN](../LLM_mem/work/inference1/VLLM_MIGRATION_PLAN.md) 是历史计划，不是执行状态。

## 神经元观察与干预

基础项目：[llm-modules](../LLM-view/llm-modules/README.md)，为模块发现论文实现与本地运行资产。它对整段文本的神经元激活作聚合，后续样本类别读出不是逐 token 输出预测。该项目与下表的干预实验分开管理。

| 编号与阶段 | 执行状态及结论 | 主报告与设计 | 原始证据与复现 |
|---|---|---|---|
| N01 Dense / MoE 缩放干预 | 已完成探索；观察到修复与破坏，没有确立模块门控优于简单对照；不测 speedup | [REPORT](../LLM-view/neuron_intervention/REPORT.md) | [dense_v2](../LLM-view/neuron_intervention/results/dense_v2/) · [moe_v2](../LLM-view/neuron_intervention/results/moe_v2/) · [运行说明](../LLM-view/neuron_intervention/README.md) |
| N02 等预算因果定位 | 已完成受控负结果；两模型各 512 题，梯度选择未超过随机 / 激活大小的主比较门槛 | [CAUSAL_REPORT](../LLM-view/neuron_intervention/CAUSAL_REPORT.md) · [协议](../LLM-view/neuron_intervention/CAUSAL_PROTOCOL.md) | [主比较](../LLM-view/neuron_intervention/results/v3_primary_comparisons.json) · [dense_v3](../LLM-view/neuron_intervention/results/dense_v3/) · [moe_v3](../LLM-view/neuron_intervention/results/moe_v3/) |

N02 控制更严格，但与 N01 的任务和预算并不完全相同，不能把前后正确率直接相减为定位器收益。

## 稀疏草稿与框架实验

共同代码目录：[sparse_draft_probe](../LLM-view/sparse_draft_probe/)。该项目有独立 Git 仓库；其 README 中较早的“最新”不代表整个研究线现状。S08 是长任务总报，S09 是之后的框架开发跟进；再往后的正确性与恢复训练见 C01–C04。

| 编号与阶段 | 执行状态及结论 | 主报告与协议 | 原始证据与复现 |
|---|---|---|---|
| S01 稀疏窗口与层组恢复 | 已完成机制探索；接受长度改善未抵消成本，非闭环 D benchmark | [REPORT](../LLM-view/sparse_draft_probe/REPORT.md) · [PROTOCOL](../LLM-view/sparse_draft_probe/PROTOCOL.md) | [dense_main](../LLM-view/sparse_draft_probe/results/dense_main/) · [moe_main](../LLM-view/sparse_draft_probe/results/moe_main/) · [运行说明](../LLM-view/sparse_draft_probe/README.md) |
| S02 Graph / KV / bonus 闭环 | 已完成负结果；优化 AR 下 Dense 0.913×、MoE 0.840× | [RUNTIME_REPORT](../LLM-view/sparse_draft_probe/RUNTIME_REPORT.md) · [协议](../LLM-view/sparse_draft_probe/RUNTIME_PROTOCOL.md) | [dense_runtime_main](../LLM-view/sparse_draft_probe/results/dense_runtime_main/) · [moe_runtime_main](../LLM-view/sparse_draft_probe/results/moe_runtime_main/) |
| S03 公共执行优化与 W8 草稿 | 已完成；推测相对优化后 AR 为 Dense 1.086×、MoE 0.946×；与公共优化收益分开 | [ENGINEERING_REPORT](../LLM-view/sparse_draft_probe/ENGINEERING_REPORT.md) · [说明](../LLM-view/sparse_draft_probe/ENGINEERING_NOTES.md) | [汇总](../LLM-view/sparse_draft_probe/results/engineering_summary.json)；复现命令在报告 |
| S04 宽度与末层精度 | 已完成；Dense 32 新题 D 1.160×，MoE 缩宽未回本；不是严格 AR 一致结论 | [WIDTH_REPORT](../LLM-view/sparse_draft_probe/WIDTH_REPORT.md) · [协议](../LLM-view/sparse_draft_probe/WIDTH_PROTOCOL.md) | [width_holdout](../LLM-view/sparse_draft_probe/results/width_holdout/)；复现命令在报告 |
| S05 神经元选择 | 已完成；复杂梯度未超过激活大小，最终仅 19/32 序列与 AR 一致 | [NEURON_USE_REPORT](../LLM-view/sparse_draft_probe/NEURON_USE_REPORT.md) · [协议](../LLM-view/sparse_draft_probe/NEURON_USE_PROTOCOL.md) | [neuron_holdout](../LLM-view/sparse_draft_probe/results/neuron_holdout/) · [选择记录](../LLM-view/sparse_draft_probe/results/neuron_mask_selection/) |
| S06 R00 / R02 | 已完成并按门槛停止；数值诊断、同预算分配，R02 未过扩展门槛；历史题不是全新留出 | [ROADMAP_EXPERIMENT_REPORT](../LLM-view/sparse_draft_probe/ROADMAP_EXPERIMENT_REPORT.md) · [协议](../LLM-view/sparse_draft_probe/ROADMAP_EXPERIMENT_PROTOCOL.md) | [r00_audit](../LLM-view/sparse_draft_probe/results/r00_audit_20260930/) · [r02_budget](../LLM-view/sparse_draft_probe/results/r02_budget_20260930/) |
| S07 R03 / R07 | 已完成并按门槛停止；均值补偿、块内宽度未可靠超过 R02 | [R03_R07_REPORT](../LLM-view/sparse_draft_probe/R03_R07_REPORT.md) · [协议](../LLM-view/sparse_draft_probe/R03_R07_PROTOCOL.md) | [首轮](../LLM-view/sparse_draft_probe/results/r03_r07_20260930/) · [复测](../LLM-view/sparse_draft_probe/results/r03_r07_repeat_20260930/) |
| S08 长任务与强基线 | 已完成；全宽 W8 K8 在限定低并发条件有收益，DFlash 更快；完整答案新错未消除 | [LONG_ROADMAP_REPORT](../LLM-view/sparse_draft_probe/LONG_ROADMAP_REPORT.md) · [协议](../LLM-view/sparse_draft_probe/LONG_ROADMAP_PROTOCOL.md) | [逐项证据矩阵](../LLM-view/sparse_draft_probe/results/longrun_20260930/COVERAGE.md) · [原始目录](../LLM-view/sparse_draft_probe/results/longrun_20260930/) · [复现](../LLM-view/sparse_draft_probe/LONG_ROADMAP_REPRODUCE.md) |
| S09 框架 attention W8 | 已完成开发回归；旧 32 题总请求约降低 4.528%，不是新终测，未修复与 Native 的全部分歧 | [FRAMEWORK_FOLLOWUP_REPORT](../LLM-view/sparse_draft_probe/FRAMEWORK_FOLLOWUP_REPORT.md) · [协议](../LLM-view/sparse_draft_probe/FRAMEWORK_FOLLOWUP_PROTOCOL.md) | [结果](../LLM-view/sparse_draft_probe/results/framework_followup_20260930/) · [复现](../LLM-view/sparse_draft_probe/FRAMEWORK_FOLLOWUP_REPRODUCE.md) |

S08 的以下文件是同一次长任务的分报告，不额外计为新独立终测：

- [原型与机制](../LLM-view/sparse_draft_probe/LONG_ROADMAP_BATCH_AB_REPORT.md)。
- [MoE 分支](../LLM-view/sparse_draft_probe/LONG_ROADMAP_MOE_REPORT.md)。
- [框架、并发与多 GPU](../LLM-view/sparse_draft_probe/LONG_ROADMAP_FRAMEWORK_REPORT.md)。
- [自然 EOS 与完整答案](../LLM-view/sparse_draft_probe/LONG_ROADMAP_QUALITY_REPORT.md)。
- [执行过程记录](../LLM-view/sparse_draft_probe/LONG_ROADMAP_PROGRESS.md)，状态以最终总报为准。

这些不同阶段的数据、配置和正确性契约不同，不应把各阶段 speedup 连起来当成同一消融曲线。

## 类别草稿与一致性修复

这是连续的四轮工作，不是四条互不相关的研究方向。阅读顺序为 C01 → C02 → C03 → C04；当前训练结论看 C04，验证器实现看 C03，首次分歧定位看 C02。

| 编号与实验 | 实际完成范围和判断 | 报告 / 协议 / 复现 | 关键证据 |
|---|---|---|---|
| C01 未训练类别掩码 | 已完成；同宽类别胜通用，但慢于全宽，72/96 序列与 AR 一致；未得到合格的无损强草稿 | [报告](../LLM-view/task_neuron_specialization_20261001/REPORT.md) · [计划](../LLM-view/task_neuron_specialization_20261001/PLAN.md) · [复现](../LLM-view/task_neuron_specialization_20261001/REPRODUCE.md) | [正式记录](../LLM-view/task_neuron_specialization_20261001/results/test/) · [掩码](../LLM-view/task_neuron_specialization_20261001/masks/) · [证据检查](../LLM-view/task_neuron_specialization_20261001/EVIDENCE_CHECK.json) |
| C02 保守一致性修复 | 2026-10-02 完成 A/B，成本门槛停止 C/D；历史回归通过，逐行验证太慢。该成本阻碍后来被 C03 解除 | [报告](../LLM-view/task_neuron_recovery_20261001/REPORT.md) · [协议](../LLM-view/task_neuron_recovery_20261001/PROTOCOL.md) · [复现](../LLM-view/task_neuron_recovery_20261001/REPRODUCE.md) | [首次分歧](../LLM-view/task_neuron_recovery_20261001/results/a_state/first_divergence.json) · [成本](../LLM-view/task_neuron_recovery_20261001/results/b_cost/) · [完成记录](../LLM-view/task_neuron_recovery_20261001/COMPLETION.json) |
| C03 验证器效率修复 | 2026-10-03 完成；selective_lt 保持原 AR，在规定回归内零分歧，原型 D 约 1.34–1.35×；非类别贡献 | [报告](../LLM-view/verification_efficiency_20261002/REPORT.md) · [协议](../LLM-view/verification_efficiency_20261002/PROTOCOL.md) · [复现](../LLM-view/verification_efficiency_20261002/REPRODUCE.md) | [perf64](../LLM-view/verification_efficiency_20261002/results/perf64/) · [perf256](../LLM-view/verification_efficiency_20261002/results/perf256/) · [成本门槛](../LLM-view/verification_efficiency_20261002/results/cost_gate/) |
| C04 首种子受控恢复训练 | 2026-10-08 收尾；数学/代码 × 通用/类别各 128 步，打包重载闭环完成；类别增量与超过全宽门槛未达，未开第二种子/新终测/框架适配 | [报告](../LLM-view/task_neuron_recovery_pilot_20261003/REPORT.md) · [协议](../LLM-view/task_neuron_recovery_pilot_20261003/PROTOCOL.md) · [复现](../LLM-view/task_neuron_recovery_pilot_20261003/REPRODUCE.md) | [自然 EOS](../LLM-view/task_neuron_recovery_pilot_20261003/results/natural/) · [固定 256](../LLM-view/task_neuron_recovery_pilot_20261003/results/performance_256/) · [训练与权重](../LLM-view/task_neuron_recovery_pilot_20261003/training/) · [审计](../LLM-view/task_neuron_recovery_pilot_20261003/AUDIT.json) |

### 恢复训练资产不要混淆

- 正式四组为 `training/math_global`、`math_category`、`code_global`、`code_category`，保存 128 步检查点、曲线、合并 BF16 和打包 W8；`math_category_smoke` 仅是冒烟。
- [data](../LLM-view/task_neuron_recovery_pilot_20261003/data/) 是使用的数据与排重记录；[data_initial](../LLM-view/task_neuron_recovery_pilot_20261003/data_initial/) 是未使用的早期候选，不登记为训练数据。
- [teacher](../LLM-view/task_neuron_recovery_pilot_20261003/teacher/) 是教师轨迹 / KV / logits；[windows](../LLM-view/task_neuron_recovery_pilot_20261003/results/windows/) 保存重载与同前缀诊断。
- [profile_256](../LLM-view/task_neuron_recovery_pilot_20261003/results/profile_256/) 是插桩诊断，不混入正式性能时间。
- C02–C04 是原 48 GPU 小时计划的分阶段推进，累计报告消耗 3.6970 GPU 小时；不能把上限 48 写成实际花费，也不能说原计划全部执行。

## MoE 专家内模块

| 编号与实验 | 执行状态及结论 | 报告 / 协议 / 复现 | 原始证据 |
|---|---|---|---|
| M01 条件化专家内观察 | 2026-10-12 完成；可跨题/模板读出任务，但等规模小干预未建立特异因果增量；没有加速测量 | [报告](../LLM-view/moe_module_probe_20261012/REPORT.md) · [协议](../LLM-view/moe_module_probe_20261012/PROTOCOL.md) · [复现](../LLM-view/moe_module_probe_20261012/REPRODUCE.md) | [pilot_v1](../LLM-view/moe_module_probe_20261012/results/pilot_v1/) · [干预统计](../LLM-view/moe_module_probe_20261012/results/pilot_v1/intervention_summary.json) |
| M02 同词汇的顺序与绑定 | 2026-10-12 完成；原始神经元读出 92.5%，聚类相对随机增量区间跨零，原模型主测试仅答对 8/80；未做加速 | [报告](../LLM-view/moe_order_binding_probe_20261012/REPORT.md) · [协议](../LLM-view/moe_order_binding_probe_20261012/PROTOCOL.md) · [复现](../LLM-view/moe_order_binding_probe_20261012/REPRODUCE.md) | [run_v1](../LLM-view/moe_order_binding_probe_20261012/results/run_v1/) · [统计](../LLM-view/moe_order_binding_probe_20261012/results/run_v1/analysis.json) · [事后诊断说明](../LLM-view/moe_order_binding_probe_20261012/DIAGNOSTIC_ADDENDUM.md) |

论文代码下载在 M01 的 [upstream](../LLM-view/moe_module_probe_20261012/upstream/)；仓库版本和附录边界见 [SOURCE_REVIEW](../LLM-view/moe_module_probe_20261012/SOURCE_REVIEW.md)。它们是参考代码，不是另外完成的模型加速实验。

## 历史计划和未验收探索

[AGENT](../AGENT/README.md) 中的路线图与阶段摘要、`PREDICTOR_FINDINGS.md`、各 `*_PLAN.md` 保存历史决策。目录里的 smoke、失败、中断、重试和开发筛选记录保留原位，不以其存在推断成功，也不删除为“垃圾”。

未独立验收的早期脚本、框架副本、旧部署与路径问题见[目录管理说明](WORKSPACE_GUIDE.md)。聊天中讨论过的 EP 新方向没有在本台账中虚构为已运行实验；当前也不自动创建其任务。
