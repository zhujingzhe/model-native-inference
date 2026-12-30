# 框架后续实验：降低草稿注意力投影成本

2026-09-30；本轮计划内性能确认、完整答案回归、同卡阶段诊断均已完成，GPU6已释放。

## 当前结论

沿用全宽 W8 FFN/head、K8，将**草稿** Q/K/V/O 投影由 BF16 改为 group128 W8，
32 条旧开发题的三组独立进程确认得到总延迟下降 **4.528%（1.0474×）**。
三组区组分别下降 5.176%、4.534%、4.351%；每组32/32输出与旧方案一致。
这是工程量化增量，不是神经元定位改进，也不是新的独立留出结论。

## 1. 瓶颈诊断改变了优化优先级

初始 GPU1、8 条开发题的插桩，每轮中位数：

| 阶段 | CUDA stream elapsed ms |
|---|---:|
| 八步草稿 | 61.914 |
| 目标验证 | 11.608 |
| 全前缀 KV gather | 0.734 |

同一轮 `.tolist()` 的 host wait 约61.796ms，主要等待尚未结束的草稿，不能再
作为独立 CPU 成本叠加。`sample_tokens` 包含 proposal，也不能与其子阶段相加。
CUDA event 区间包括启动间隙，不等于纯 kernel busy time；插桩结果不用于speedup。
短上下文中，KV 搬运不是当前最大成本。因此本轮未实现更复杂的增量KV状态管理。

证据：[初始成本分解](results/framework_followup_20260930/profile_summary.json)。

补充在GPU6对同8题分别插桩，warmup排除，未把插桩时间纳入正式性能：

| 指标 | 原方案 | 草稿attention W8 |
|---|---:|---:|
| 每轮八步draft中位数 ms | 61.989 | 57.678 |
| 每轮target verification中位数 ms | 11.716 | 11.575 |
| 每轮KV gather中位数 ms | 0.774 | 0.741 |
| 每轮平均有效提交token | 8.9643 | 8.7719 |
| 观测到完整验证的草稿轮数 | 56 | 57 |

草稿阶段约降低6.96%，但平均提交长度下降约2.15%，抵消部分收益。目标验证
未改，两个verification中位数差异不能单独算优化成果。这解释了为什么不能
把单阶段降幅直接当端到端speedup，也不能说量化没有影响草稿准确性。
提交数来自后续有效sampled token长度，56/56和57/57轮均观察到下一轮验证。

证据：[GPU6原方案诊断](results/framework_followup_20260930/profile_g6_original_summary.json)、
[GPU6候选诊断](results/framework_followup_20260930/profile_g6_attention_summary.json)。

## 2. 两个有限候选，不扩大搜索

### 失败：W8 FFN 输出行分块

同一层、同一份W8权重，BO=1/2/4/8/16、BK固定512，12个随机hidden作数值检查，
五组交替微测。BO4/8约与原版0.110ms持平，其余更慢；BO1/2还出现BF16差异。
停止该分支，正式方案没有启用 `--w8-bo`。

证据：[微测与数值检查](results/framework_followup_20260930/w8_micro.json)。

### 保留为候选：仅量化草稿注意力投影

复用现有W8 linear kernel。目标模型、目标验证器、K、FFN宽度、LM head、norm、
RoPE、attention kernel、KV精度与评分规则不变。原生目标始终BF16。
8题初筛下降3.638%，8/8输出一致，之后固定配置，不再调K/mask/精度。

量化草稿可能改变接受长度；“目标权重不变”本身不证明有限精度下输出严格一致。

## 3. GPU6、C1、固定64 token的确认

同一A800、同32条旧开发题（四域各8），候选与旧方案各三组独立进程、每题一次。
区组顺序：新/旧、旧/新、新/旧。按提示聚合三次中位数；按域分层prompt bootstrap。
原生与DFlash各单进程内每题三次。全部关闭profile；不包含加载、编译和warmup。

| 方法 | 总耗时 ms/request | D ms/token | TTFT提示中位数p50 ms | 非零块间隔p95 ms |
|---|---:|---:|---:|---:|
| Native V2 | 695.904 | 10.814 | 13.833 | 10.908 |
| 原全宽W8 K8 | 553.360 | 7.563 | 76.304 | 75.824 |
| 加草稿attention W8 | 528.305 | 7.233 | 71.991 | 71.112 |
| DFlash | 276.187 | 4.118 | 16.132 | 13.158 |

- 新/旧：速度比1.0474，prompt-bootstrap95% CI [1.0232,1.0730]，总延迟下降4.528%。
- 新/Native：速度比1.3172，CI [1.2872,1.3446]，总延迟下降24.084%。
- DFlash总耗时仍约为新候选的52.28%，本轮没有追上强基线。
- 新旧32/32输出一致，各自跨三进程32/32稳定；新候选与Native仅25/32一致。
- 分域描述性降幅：中文1.604%、Dolly9.468%、GSM8K4.189%、MBPP2.592%。
  每域只有8题，不据此设计新的按域选择器，也不声称跨域普适增量。

与上一轮相同，custom使用legacy runner，Native/DFlash使用V2。主要新增因果
对照是同legacy下的新旧proposer；本轮未重新执行native legacy控制。
prompt CI不等于完整的系统波动区间；三组独立区组的效果范围另行报告，没有
把三次重复当96个独立题。32题是开发集，不能替代之前128题冻结测试。

证据：[确认统计及逐题结果](results/framework_followup_20260930/confirmation_summary.json)、
[固定运行清单](results/framework_followup_20260930/confirmation_plan.json)。

## 4. 256-token回归

四域各2题，每题三次、ignore EOS。原版2219.932ms，新版2113.126ms，下降
**4.811%**，速度比1.0505，prompt CI [1.0353,1.0661]；8/8输出一致且重复稳定。
这说明收益不局限于64-token设置，但仍是固定长度，不是自然EOS服务性能。

证据：[长输出对照](results/framework_followup_20260930/long_comparison.json)。

## 5. 完整答案质量回归

沿用旧112条开发质量题、自然EOS、512 token上限、旧冻结解析器，GPU6上两种
方案分别重新运行，未作事后评分修正。

| 方案 | 冻结评分正确 | EOS完成 | 截断 |
|---|---:|---:|---:|
| 原全宽W8 K8 | 104/112 | 110/112 | 2/112 |
| 加草稿attention W8 | 104/112 | 110/112 | 2/112 |

**112/112完整token序列完全一致**，修复0、新错0；两种方案各输出18462 tokens。
只支持本次优化相对旧方案没有观测到新增退化，不代表旧方案与原生目标的已有
差异已经解决。这不是独立质量验收，不宣称2pp非劣或严格无损。
质量运行时长仅作描述，不用单次自然EOS时间替代正式的重复计时结论。

证据：[质量回归统计](results/framework_followup_20260930/quality_summary.json)、
[原方案原始输出](results/framework_followup_20260930/quality_original/records.jsonl)、
[新方案原始输出](results/framework_followup_20260930/quality_attention/records.jsonl)。

## 6. 显存、适用边界与后续

注意力W8 packed权重增加1,533,542,400 bytes。实测proposer新增allocated由
22,757,981,696增至24,263,867,904 bytes（约22.76→24.26GB，十进制）；当前
仍保留BF16副本，**这不是省显存方案**，也不是整张GPU总占用数字。

TTFT与块间停顿有所降低，但仍远差于原生/DFlash。串行逐请求起草、全前缀KV
拷贝、重复权重的问题仍在。本轮未测新候选C>1、长上下文、多GPU、新模型、
随机采样、代码执行质量或独立质量留出。没有进行DFlash压缩或新定位器训练。

后续应先解决不使用的BF16副本，再考虑批量草稿/首token调度；这些需要独立
缓存与状态回归，不能根据本轮小幅提速直接宣称生产可用。若追求较大幅度的
性能提升，仍应以DFlash为强基线研究更便宜或并行的草稿，而非继续只抬接受率。

## 7. 资源事件、实现与复现

GPU1 `original_screen8` 遇到其他用户占用，保留但排除计时；后续所有主比较
换到GPU6重新配对。driver每2秒检查同卡外来进程，不终止任何其他用户进程。
旧报告/结果不覆盖；现有两个runner仅新增可选proposer模块/质量输入入口，
默认路径保留。公共推理内核与vLLM上游未修改，新实现位于followup文件。

三个CPU测试已通过：完整/多token路径不变、prompt中位数统计、块间隔统计。
GPU输出一致性来自上述闭环回归，不由CPU测试替代。
收尾检查：GPU6显存占用0MiB，无本轮残留GPU进程；GPU0原有服务保持运行。

[协议与停止依据](FRAMEWORK_FOLLOWUP_PROTOCOL.md) ·
[复现命令、资源检查与原始文件说明](FRAMEWORK_FOLLOWUP_REPRODUCE.md)。
