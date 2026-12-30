# LLM 推理优化与神经元研究 / LLM Inference Optimization and Neuron Research

这是一个以可复现实验为中心的 LLM 推理研究记录库。

## 研究主线

我们的核心思路是使用模型本身已有的结构、激活和预测能力减少推理计算。给定一个完整模型，希望跳过一部分计算、缩窄计算范围、提前预测后续结果，或者把计算拆到多个 GPU 上，从而在输出质量和数值一致性可接受的前提下降低端到端推理成本。

研究问题可以概括为：

> 能否让模型在保持可接受质量的同时少做一部分计算，并获得真实的推理加速？

## 当前结论

目前没有进行中的实验。已经完成的证据支持暂停这条主线。当前测试的 Qwen3-8B、Qwen3-30B-A3B、W8 self-draft、单卡和双卡路径，都没有证明“任务划分 → 激活神经元收集 → 任务相关子网络 → 可部署净加速”这条链路成立。

这里的“没有收益”指核心研究目标没有形成稳定的端到端净收益。部分工程组件有局部结果，例如验证器效率优化和相对单卡的双卡收益，但它们没有证明任务相关神经元带来了独立贡献，也没有超过相同资源下的强基线。

最后一轮 [T02 首次拒绝修复实验](experiments/draft_repair_value/REPORT.md) 使用单张 H100 对 16 道自然 EOS 题进行反事实验证。按整段剩余耗时挑选错误，真实重放只比简单的新增交付规则少用 0.030% 的 D 时间。允许提前知道所有结果的联合最优也只少用 0.451%，低于预设的 2% 筛选线。因此当前不继续训练，也不继续构思这条路线的新变体。

这个结论限定在已有模型、算子、数据和部署路径。它不延伸到所有神经元研究、稀疏执行方法或其他模型结构。

## 已尝试的方向

### 1. 按任务类别选择神经元和子网络

**想法**是不同任务依赖不同的神经元。先收集数学、代码等任务类别的激活，再选择类别神经元、构造窄子网，或者通过恢复训练让子网重新获得草稿能力。

**具体实验**

- [类别神经元选择](experiments/category_neuron_selection/)
- [类别草稿恢复训练](experiments/category_draft_recovery/)
- [神经元激活模式与因果干预](experiments/neuron_intervention/)
- [MoE 专家内部任务模块](experiments/moe_neuron_modules/)
- [MoE 顺序和变量绑定](experiments/moe_order_binding/)

**结果**是类别信号可以被读出，局部干预也能观察到修复或破坏，但类别子网慢于全宽强对照，恢复训练没有带来可靠的类别增量，也没有建立可以安全裁剪的因果模块。

### 2. 稀疏 self-draft 和错误修复

**想法**是让目标模型使用稀疏 FFN、量化权重或关键计算组生成草稿，再由完整模型验证。另一条思路是优先修复最值得修复的首次拒绝，让每轮交付更多 token。

**具体实验**

- [稀疏 self-draft、量化和关键计算组恢复](experiments/sparse_self_draft/)
- [推测轨迹审计](experiments/speculative_trace_audit/)
- [首次拒绝修复价值](experiments/draft_repair_value/)

**结果**是部分离线接受率可以改善，但草稿成本、验证成本和质量约束抵消了节省。T02 的真实重放收益为 0.030%，全知联合最优为 0.451%，均低于继续训练的投入门槛。

### 3. 推测验证的正确性和批量效率

**想法**是保持自回归路径的数值一致性，同时恢复多 token 验证的批量效率。这样可以先解除验证器成本，再判断更窄的草稿是否有加速空间。

**具体实验**

- [推测验证数值一致性](experiments/speculative_correctness/)
- [验证器选择性算法和批量效率](experiments/verifier_optimization/)

**结果**是保守的 q1 数值路径可以修复规定范围内的分歧，selective verifier 也恢复了部分原型批量效率。这属于验证器工程结果，没有证明任务类别神经元或任务划分带来独立的端到端收益。

### 4. 双卡早层预测和流水线

**想法**是让一张 GPU 提前计算浅层结果，另一张 GPU 继续完整模型，通过早层预测、流水线重叠或分段执行减少单请求延迟。

**具体实验**见[双卡推理流水线](experiments/dual_gpu_pipeline/)。

**结果**是部分原型相对单卡有收益，但同样两张 GPU 上的原生 TP2 更快。早期 CleanQwen3 原型与官方模型存在实现边界，因此没有形成可部署的通用方案。

### 5. MoE 专家并行和真实服务调度

**想法**是利用专家 token 分布、跨层调度、迁移窗口或在线负载信息减少 EP 等待和专家执行的不均衡。

**具体实验**

- [EP 单层重放与专家负载](experiments/ep_execution_probe/)
- [EP 调度与迁移窗口](experiments/ep_scheduling_validation/)
- [真实负载下的 EP 服务观测](experiments/ep_serving_workload_observation/)

**结果**是观测到已有的完成时间、尾延迟和公平性权衡。局部 token 装箱或调度校准没有转化为稳定的整层、服务级净加速，也没有确认新的研究空白。

## 项目导览

建议按以下顺序阅读：

1. [当前结论](docs/CONCLUSIONS.md)，查看各条研究线的证据边界
2. 本页，了解整体研究思路和尝试过的方向
3. [实验台账](docs/EXPERIMENT_INDEX.md)，按阶段查看报告、协议和原始证据
4. [Idea 索引](docs/IDEA_INDEX.md)，查看每个实验目录的短说明
5. 各目录中的 `IDEA.md`、`REPORT.md`、`PROTOCOL.md` 和 `REPRODUCE.md`
6. [正式实验目录](experiments/README.md)，查看实验目录结构
7. [GitHub 上传说明](docs/GITHUB_UPLOAD.md)，准备公开仓库
8. [实验目录路径映射](docs/experiment_path_mapping.md)，查询英文路径迁移关系

每个 `IDEA.md` 只回答该目录测试了什么。完整数字、原始记录和复现命令以对应报告为准。

## 目录结构

| 目录 | 内容 |
|---|---|
| `experiments/` | 按研究问题保存的正式实验、报告和复现入口 |
| `docs/` | 当前结论、实验台账、Idea 索引、迁移记录和模板 |
| `references/` | 上游源码和外部实现，默认不视为本地实验结果 |
| `early_exploration/` | 未进入正式实验流程的早期原型 |
| `deployment/` | 服务启动脚本和部署配置 |
| `tools/` | GPU 检查等小型辅助工具 |

## 复现和上传原则

实验协议先于运行结果。正式运行使用独立的 `results/run_XXX/` 目录，原始输出不覆盖。报告会区分执行完成、质量通过、性能通过、证据不足和负结果。

仓库默认忽略模型权重、训练检查点、数据集、日志和大体积结果。上传 GitHub 前只提交源码、协议、报告、索引和必要的小型元数据。不要把本地模型文件、访问凭据或大体积运行产物加入仓库。

## English research map

The central idea is to use a model's own structure, activations, and predictions to reduce inference computation. We tested five directions.

1. **Task-conditioned neurons and subnets**. Category masks, recovery training, causal intervention, and MoE module discovery did not produce a deployable subnet speedup.
2. **Sparse self-drafting and repair**. Sparse FFN, quantization, recovered computation groups, trace auditing, and first-rejection repair did not repay their cost end to end.
3. **Speculative verification**. Numerical consistency and selective verification improved engineering behavior, but did not establish an independent task-neuron contribution.
4. **Two-GPU prediction and pipelining**. Some prototypes beat a single-GPU baseline, while native TP2 on the same resources remained faster.
5. **MoE expert parallel serving**. Token repacking, scheduling, migration windows, and realistic service observation did not produce a stable new net speedup.

The central research line is paused for the tested models, kernels, datasets, and deployment paths. Start with [Conclusions](docs/CONCLUSIONS.md), [Experiment index](docs/EXPERIMENT_INDEX.md), [Idea index](docs/IDEA_INDEX.md), and the per-directory `IDEA.md` files.

## 许可证

当前目录没有统一许可证。公开到 GitHub 前，请根据上游代码许可和你希望的使用方式补充许可证文件。
