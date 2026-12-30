# 工程优化结果：Dense 首次确认小幅净收益，MoE 尚未超过新基线

2026-09-29。目标：实际修改执行路径、建立可追溯版本，确认是否还有性能收益。
两个模型分别单卡 A800 运行；卡间只并行实验，不是双卡流水线。
未改第三方安装版本、原始 checkpoint 或原有实验记录，也未发布远端提交。

## 一、公共执行路径确实明显变快

在相同的旧 32 题回归集上，每题三次配对计时，普通完整模型 D：

| 版本 | 实际变化 | Dense ms/token | MoE ms/token |
|---|---|---:|---:|
| V0 | 原来的静态 KV + CUDA Graph；MoE batched_mm | 16.510 | 21.453 |
| V1 | 融合 RMSNorm；MoE 直接读取专家权重、融合 Gate/Up | 14.366 | 13.607 |
| V2 | 融合 RoPE/KV 写入；不复制 KV heads 的 GQA 注意力 | 11.427 | 9.017 |

完整解码相对 V0 分别为 **1.445× / 2.379×**。这是公共运行时的工程收益，
不是推测机制的净收益。普通基线和推测分支都使用这些优化。

同一批回归题上，V2 的 BF16 稀疏推测仍只有 0.931× / 0.898×。
因此，单纯把整个模型执行得更快，还没有解决“草稿相对目标太贵”。
这些跨版本结果是分次运行的回归比较，不是随机交错所有版本的硬件测量；
浮点归约顺序也有变化，不能视为逐位质量等价证明。

## 二、W8 草稿在新测试集上的净收益

V3 只量化草稿 FFN，完整目标模型和验证保留原 BF16 权重：

- Dense：沿用 .75 宽度的静态 mask，草稿权重 W8；第 31–36 层恢复完整
  BF16 FFN。所有完整基线/验证层也保持 BF16。冻结 K=2。
- MoE：沿用 top-8 中保留 top-4 的草稿；仅第 1–32 层另存 W8 草稿权重，
  以便与完整 BF16 模型同时放入一张卡。第 33–40 层恢复完整专家计算，
  其他未量化层仍用 BF16 稀疏草稿。冻结 K=2。
- W8 使用 group=128 的对称权重量化，激活为 BF16、组内累加为 FP32；
  量化/打包是一次性准备，在线读取、计算、验证和控制成本全部计入 D。

参数只在旧验证集选取，然后冻结。新测试集 32 题，四来源各 8 题，
源 ID 和规范化文本排除了此前 **26 份实验 manifest**。两个模型使用
同一批新题，每题三次、轮换基线与推测的执行顺序。

| 新测试集 | 优化后完整基线 | W8 稀疏推测 | 净 speedup，95% 区间 | 时延变化 |
|---|---:|---:|---:|---:|
| Dense 8B | 11.418 ms/token | 10.512 ms/token | **1.086× [1.064, 1.108]** | −7.94% |
| MoE 30B-A3B | 9.014 ms/token | 9.525 ms/token | **0.946× [0.936, 0.957]** | +5.67% |

speedup = 基线耗时 / 推测耗时。先取每题各方法的三轮中位数，再求总时间比。
区间以题为单位、按数据源分层，10,000 次配对 bootstrap；不是把重复计时
当成独立题。以上是小规模工作负载的证据，不是普遍加速保证。

| 数据源，各 8 题 | Dense | MoE |
|---|---:|---:|
| GSM8K | 1.157× | 0.959× |
| MBPP | 1.096× | 0.959× |
| Dolly | 1.094× | 0.944× |
| Alpaca-ZH | 1.008× | 0.924× |

Dense 中文子集的区间约 [0.967, 1.050]，没有可靠的正收益证据。
不能只选数学子集宣称整体接近 20%。**当前整体净收益尚未达到 1.2×。**

## 三、分项成本与量化为什么不是自动加速

另外在四条旧验证提示词上采集 CUDA event；这些带 event 的计时没有
混入主测试，也不用于重新选择新测试配置。

| 固定 K=2，每轮中位数 | Dense W8 | MoE 部分层 W8 |
|---|---:|---:|
| 两步草稿 | 15.808 ms | 15.255 ms |
| 三位置完整验证 | 11.611 ms | 11.952 ms |
| 整轮 wall | 27.499 ms | 27.329 ms |
| 主测试每轮平均提交数，含纠正/bonus | 2.611 | 2.839 |

Dense 的两步草稿从 V2 的约 20.10 ms 降到约 15.81 ms，终于能覆盖验证
成本。MoE 两步草稿约 15.25 ms，而完整基线一步仅约 9.01 ms，接受率高
仍不足以抵消成本。按固定当前成本的近似，MoE 即使每轮都提交三个 token，
`3 × 9.01 / 27.33 ≈ 0.99×`；这不是绝对算法上限，但说明继续只提高
接受率没有多少空间，必须继续减少草稿/验证成本。

量化内核做了受控迭代，负结果也保留：

- 直接把逐组反量化塞进小 tile 的 tensor-core 路径明显变慢。
- 改为单 token 向量计算，再将缩放移到组内点积之后，Dense 稀疏 FFN
  单层由约 0.185 ms 降到 W8 0.104 ms。
- 同一实权重、随机激活的微测试里，当前 W4 仍为约 0.366 ms，相对输出
  L2 误差约 0.208；W8 约 0.012。MoE 的 W4 也未通过“草稿更便宜”门槛。
  因此没有把 W4 直接推进完整模型测试，更没有宣称 4-bit 必然更快。
- Dense 完整 BF16 FFN 的该自定义融合路径并未显著超过原线性算子，
  所以没有为了量化收益而刻意给完整基线保留一个已知更慢的 FFN 路径。

这些单层误差是数值误差，不是回答正确率指标。微测试倍数也不是模型倍数。

## 四、正确性、质量与计时边界

当前完整 64-token 序列与同版本逐 token 基线一致的题数：
**Dense 18/32，MoE 17/32**。各自三次重复在所有题上都稳定。
只看完整输出一致的题，净比例仍为 Dense **1.076×**、MoE **0.953×**；
但这个事后子集不能替代全体结果，也不能证明普遍无损。

15 项 CPU/CUDA 测试通过，覆盖接受/拒绝与 bonus 逻辑、统计口径、
RMSNorm、非连续输入、动态路由 Graph 重放、量化对照及目标路径不受
草稿量化影响、RoPE、KV 前缀保护、不同位置的因果 GQA。

在各自一条旧验证提示词的 61 次强制拒绝诊断中，已提交 KV 前缀不变；
清零所有未提交槽再验证，logits 完全相同，原轨迹也准确复现。没有发现
残留草稿 KV 污染。不过完整验证的批量/单步数值仍有差异：Dense 这条
轨迹第 5 个输出 token 首次偏离纯单步基线，MoE 为第 58 个。
诊断只覆盖有限轨迹，不能证明所有输入正确。

因此：**不能称严格无损，也没有测得或证明问答质量提升。**
完整目标参数未量化不等于不同形状/归约路径的 BF16 输出逐位相同。

计时约束保持一致：

- batch=1，提示词最多 384 chat tokens，KV 容量 512。
- 双方固定生成 64 tokens、忽略 EOS；D 只计首 token 之后的 63 个间隔，
  不含 P、模型加载、打包、Graph 捕获与预热。
- D 包含草稿、验证、CPU 接受/拒绝、逻辑 KV 回退及尾部普通解码。
- Dense 有 3 题、MoE 有 4 题在上限前遇到 EOS。排除双方任何路径遇到
  EOS 的题后，比例为 1.094× / 0.951×。仍不是实际 EOS 停止的服务测试。
- 注意力内核只针对当前无 padding、单 batch、head_dim=128、短 Q 的
  静态缓存场景；不是通用 paged attention 或完整 serving 框架。

没有测试原生 vLLM、TP2、长上下文、多 batch、随机采样或真实请求吞吐。
本轮结论应限定为这个原型和口径下的 decode 工程收益。

## 五、显存代价

以下 GiB 均按 2^30 bytes，峰值为 PyTorch allocated，不等同于 nvidia-smi：

| 模型 | W8 草稿副本 | 全过程峰值 allocated |
|---|---:|---:|
| Dense | 3.86 GiB | 27.27 GiB |
| MoE，仅前 32 层 | 18.28 GiB | 75.34 GiB |

Dense 打包完成后释放不用的稀疏 BF16 副本，峰值仍包含转换期间的临时
共存。MoE 实际 nvidia-smi 占用约 77 GiB（约 78,900 MiB），已接近卡容量；
不能忽略这部分代价，也不能直接外推到更长上下文和更大 batch。

## 六、版本、复现与下一步

| Git 提交 | 含义 |
|---|---|
| `180c788` | 优化前代码、协议和已有结果报告的基线快照 |
| `0023dff` | V1：RMSNorm、无权重 gather 的 MoE 内核 |
| `a6de5bc` | V2：RoPE/KV/GQA 融合 |
| `a41ac1f` | V3：W8 草稿、低比特筛选、新题冻结测试流程 |

两份最终新题运行的 metadata 均记录 `a41ac1f`、`code_dirty=false`。
后续报告/审计提交不改变上述已测运行时代码。所有提交仅在本地。

关键文件：`ENGINEERING_NOTES.md`、`expert_kernels.py`、`runtime_kernels.py`、
`decode_attention.py`、`quant_draft.py`、`test_kernels.py`。
完整原始数据：`results/{dense,moe}_engineering_w8_fresh/`；
跨版本汇总与新题排除审计：`results/engineering_summary.json`。

复现最终策略时使用已经冻结的 manifest 和 policy，不重新选新测试集：

```bash
CUDA_VISIBLE_DEVICES=3 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python runtime_followup.py --model /data1/hf_models/Qwen3-8B --previous results/dense_main --fused-norms --fast-attention --draft-bits 8 --dataset results/engineering_holdout/dataset.json --frozen-policy results/dense_engineering_w8_validation/frozen_policy.json --out results/dense_w8_reproduction
CUDA_VISIBLE_DEVICES=4 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python runtime_followup.py --model /data1/hf_models/Qwen3-30B-A3B-Instruct-2507 --previous results/moe_main --experts local_fused --fused-norms --fast-attention --draft-bits 8 --quant-layers 32 --dataset results/engineering_holdout/dataset.json --frozen-policy results/moe_engineering_w8_validation/frozen_policy.json --out results/moe_w8_reproduction
```

在本目录运行，先检查卡是否空闲，输出目录必须是新的。
按任务范围只实现、测量和版本化了有直接证据支持的路径，没有升级整套
环境或顺手改造 vLLM。下一阶段适合把 Dense 的正收益拿去测真实 EOS/
任务质量，并研究重要模块如何分配精度预算；MoE 当前应优先保留公共
内核收益，不默认开启仍慢且占显存的推测分支。
