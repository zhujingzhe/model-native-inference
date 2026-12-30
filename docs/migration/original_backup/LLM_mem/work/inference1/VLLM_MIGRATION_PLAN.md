# 主线转移：成熟引擎上的中间层推测流水线

启动日期：2026-09-26。状态：本轮成熟引擎接入与验证已完成。原生预测器适配
未提高准确率；固定原预测器后，最终代码七类任务 56 提示的合并 D 为 1.140×。
原生 TP2 在已测同双卡预算对照中仍更快；尚无普适收益或正交叠加结论。
完整结论与逐项证据见 [FINAL_REPORT.md](results/vllm_migration_20260926/FINAL_REPORT.md)。

## 目标与边界

将中间层预测、跨 GPU 提前执行下一 token 的目标模型前段、验证后复用
hidden/KV、拒绝后取消未提交计算的机制接入真正的 vLLM 执行路径，实测
它相对成熟框架的净收益。不能用旧自定义模型、仅借用 vLLM kernels 的
独立引擎或理想预测结果替代这一目标。

旧 CleanQwen3 实验作为机制原型保留，停止继续搜索其层数/预测器参数。
旧模型 bias/RMSNorm 与官方实现的差异不带入新实验；旧输出 token 不作为
原生 Qwen3 的正确性参考。测试可以复用提示词文本，但必须重建原生参考。

## 固定环境与实现原则

- 独立环境：项目下 `.venv-vllm030`，固定 PyPI `vllm==0.30.0`；先验证
  驱动/依赖/原生 Qwen3 支持，若确有不兼容再记录证据并调整版本。
- 不修改旧 `llm_infer` 环境，也不修改 `LLM_mem/inferworkframe/vllm`。
- 模型：本地原版 Qwen3-8B，BF16 权重和 KV，greedy 起步。
- GPU：初始使用物理 2、3 号 A800（每次启动前检查占用），不停止其他用户进程。
- 优先保留原生 Qwen3 运算、注意力、KV 管理与已有内核优化。
- 先实现 batch=1、固定起点 K=18；不预设此层在新引擎中最优。
- 原生基线保持正常编译/CUDA Graph 优化。若分段路径需要不同 Graph
  配置，显式报告其代价，不把关闭优化的原生引擎当唯一基线。

## 阶段与证据

1. 环境和原生基线
   - 锁定软件版本、模型配置、设备和启动参数。
   - 运行原生 vLLM 单卡及同预算双卡的合理配置。
   - 记录原生 greedy 参考 token、首 token、D 和 P+D 耗时。
2. 执行路径接入
   - 在 vLLM worker/model runner 中保留目标模型和 KV 语义。
   - 确认中间层尚未完成验证时，另一 GPU 真正开始目标前段执行。
   - 建立未确认 KV 的有效性边界；拒绝时不能污染已确认状态。
   - 用无推测/强制命中/强制拒绝测试调度与复用；强制预测只作诊断。
3. 原生目标上的预测器
   - 重采原生模型轨迹与中间层特征，验证/训练预测器。
   - 沿用训练、验证、测试隔离；测试不用于选参数，复用旧测试须明确。
4. 配对性能实验
   - V0：未改动的原生 vLLM。
   - V1：必要的分段/调度改造，但推测关闭。
   - V2：同一改造版本，真实预测与推测开启。
   - 主结论 V0/V2；V0/V1 是接入代价，V1/V2 是内部增益。
   - 在同 GPU 预算下另比较合理的原生 TP 配置；不同拓扑如实记录。
   - 覆盖中文、英文、代码、数学以及不同输入/输出长度。
   - 如首轮有收益，再验证其适用范围；不将 batch=1 结果称为多请求吞吐提升。
5. 报告
   - 报告正收益、无收益和回退，不保证一定加速。
   - 明确只有框架/模型/负载覆盖的范围得到证据，不能由单一配置证明普适。
   - 与另一种推测算法的组合属于后续正交性实验；不能只因接口兼容就宣称收益可叠加。

## 计时和正确性

- D 从首 token 完成到最终生成完成；N 个输出对应 N-1 个 D token。
- 包含实际预测、通信、拒绝重算、调度开销；不加入加载、编译、预热开销。
- 同提示词/输入 token、输出长度、采样设置、KV 精度、缓存策略配对。
- 分别报告 D ms/token、D speedup、P、P+D；保留无插桩计时对照。
- 逐 token 对比相同原生目标的 greedy 参考；不同 kernel 数值差异要定位，
  不将任意不一致自动解释为无害浮点误差。
- 置信区间按提示词配对重采样，轮次和 token 不当独立样本。

## 当前进度

- [x] 核对当前环境、模型和 GPU 可用性；确认旧环境无 vLLM。
- [x] 将主线与完成标准写入项目，保留旧实验。
- [x] 安装并验证固定版本 vLLM 原生基线（TP1/TP2 pilot）。
- [x] 完成 vLLM 执行路径中的分段、推测和 KV 复用（固定环境/模型范围）。
- [x] 完成原生目标上的预测器验证/训练（本轮微调未提高准确率，保留原预测器）。
- [x] 完成正确性与三路径配对实测，包括强制分支、逻辑 KV 和 GPU 时间线。
- [x] 发布有适用范围的性能结论，明确同双卡预算未胜出。

### 接入实现进度

首轮 GPU 结果见 [PILOT_REPORT.md](results/vllm_migration_20260926/PILOT_REPORT.md)。
旧未编译 stage Graph pilot 没有相对原生 vLLM 的净收益。后续将 P/D 编译方式、
native backed-dynamic AOT 及 Attention 分段边界对齐后，关闭/开启推测两条路径
各通过 24×64×2=3,072 个输出 token 与原生 TP1 的比较；开启真实预测时 D 为
1.167×。详见 [COMPILATION_REPORT.md](results/vllm_migration_20260926/COMPILATION_REPORT.md)。
以上是早期验证集结果，当时预测器尚未针对原生目标重训。

后续原生特征采集和固定配置适配已完成：384/96 个训练/验证提示，
10 轮 rank128 CE+KL 微调未超过原预测器，按验证准则锁定 epoch0。
见 [NATIVE_PREDICTOR_REPORT.md](results/vllm_migration_20260926/NATIVE_PREDICTOR_REPORT.md)。
独立于本轮选择的 test split 已完成 32×128×2 个推测版输出，全部符合原生 TP1，
D 为 1.186×；long_test 24×128×2 全部符合原生 TP1，D 为 1.082×。
两组关闭推测的分段对照也均完成且输出一致。合并七领域 56 提示 D 为
1.139×；短测试同预算 TP2 为 7.200 ms/token，快于接入版的 9.178。
见 [HELDOUT_REPORT.md](results/vllm_migration_20260926/HELDOUT_REPORT.md)。
上述执行验证现已完成，见
[EXECUTION_REPORT.md](results/vllm_migration_20260926/EXECUTION_REPORT.md)：
58/58 次跟踪推测真实跨 GPU 重叠；C18/C16 强制分支和 36 层逻辑 KV 检查通过。
编译 checkpoint 16/17 已实现，均比完整前段慢，故默认不启用内部暂停。
最终代码再跑 56 个测试提示、14,336 个计时输出，仍全部符合原生 TP1。

- 原生源码参考固定为 v0.30.0，提交
  `ced6857afa0ea7b2e3f0846a62e1394e90f15607`，保存在
  `vllm_migration/upstream`，尚未修改上游源码。
- `vllm_migration/benchmark_native.py`：通过 AsyncLLM 原生引擎记录首 token、
  D、总耗时、版本、设备、逐 token 输出；含 native/segmented/pipeline 三种模式。
- `vllm_migration/worker_extension.py` 和 `pipeline.py`：显式 RPC 安装实验执行路径，
  保留 V2 runner、原生 Qwen3 层、paged KV 和 sampler；分段路径以 stage Graph
  替换外层完整 Graph，V0 的完整编译/Graph 不作修改。
- 条件续算只在命中后提交；下一位置跨越当前已分配 KV block 边界时跳过推测，
  不提前写入未分配 block。当前仅支持 TP=1、batch=1、BF16、SM80/FA2。
- `vllm_migration/report.py`：严格配对输出与输入，分别统计 D 和 P+D speedup，
  按提示词 bootstrap；不一致时拒绝出加速报告。
- 新增 5 项原生流式计时/配对 CPU 检查通过，原有 8 项 D 计时检查通过。
- 编译路径在第 19 层 Attention 前交接，第 19 层 norm/QKV/RoPE 放到前卡；
  中途 checkpoint 同样对齐 Attention 边界，拒绝时不再提交 resume。
  C16/C17 各通过 3,072 个输出检查，但本验证集较慢；旧未编译路径保留。
- TP2 扩展样本自身与 TP1 有 token 差异，严格配对检查未通过；另行独立计时，
  不因此放宽接入版相对 TP1 的逐 token 正确性要求。
- 安装期间 2、3 号卡出现其他用户任务；GPU 实测启动时重新选择空闲双卡，
  不终止其他用户进程。临时文件与后续编译缓存放在本项目的数据盘目录。
