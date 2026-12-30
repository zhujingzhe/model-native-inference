# 真实负载与 EP benchmark 选型、冻结数据切片

日期：2026-10-24（Asia/Shanghai）。本文件只记录数据准备与代码阅读；没有 GPU 性能结论。

## 选择结论

本轮选择已有原生 vLLM + Qwen3-30B-A3B EP2 服务，回放 **Qwen-Bailian 生产匿名形状**。真实到达时间、长度、块关系来自生产；prompt token **是本地确定性合成**，不是原始用户内容，也不是生产 MoE 路由轨迹。不能从合成 prompt 路由推断原始用户语义对应的专家分布。

同时保留另一条独立真实文本观察线的设计：可用 WildChat 非毒性公开版，但不要把其 prompt 与 Bailian arrival 拼接称作原始配对。

## Benchmark 候选的能力边界

| 候选 | 定位 | 本轮处理 |
| --- | --- | --- |
| [MoE-CAP](https://github.com/Auto-CAP/MoE-CAP) | MoE 专项成本、质量、性能、专家分布；支持 vLLM/SGLang，Apache-2.0 | 参考指标，未安装或替换现有引擎。官方已有 Qwen3-30B-A3B 配置；fixed-length 模式会重复/截断文本，不当真实生产负载。 |
| [MLPerf Mixtral](https://mlcommons.org/2024/08/moe-mlperf-inference-benchmark/) / [DeepSeek-R1](https://github.com/mlcommons/inference/blob/master/language/deepseek-r1/README.md) | 指定模型、数据、质量要求和 Server/Offline 等标准场景 | 不是通用 EP 逐请求 trace。换成 Qwen3 后不宣称正式 MLPerf 成绩；本轮不新建重环境。 |
| [vLLM bench serve](https://docs.vllm.ai/en/latest/benchmarking/cli/) | 端到端服务 benchmark harness | 适合现有环境；工具本身不提供生产 arrival 与原文的天然配对。 |
| [AIPerf trace replay](https://github.com/ai-dynamo/aiperf/blob/main/docs/benchmark-modes/trace-replay.md) | 多种生产形状格式的时间戳回放 | 可参考 fixed-schedule、发送漂移和流式指标；不为接入升级推理环境。 |
| [官方 Bailian trace-replayer](https://github.com/blitz-serving/trace-replayer) | Rust API 回放，匿名哈希映射到随机块，Apache-2.0 | 固定源码阅读后做小型 Python token-ID 适配，未编译/安装 Rust 依赖，不冒称原样复现该工具。 |

### 其他数据源

- [Mooncake FAST'25](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md)：conversation 和 tool/agent 是线上一小时样本，分别 12,031 和 23,608 请求；timestamp 毫秒、长度、512-token hash，无实际文本/token。synthetic 文件的 Poisson arrival 不当生产 trace。可作为后续独立数据源，本轮未下载。
- [BurstGPT](https://github.com/HPMLL/BurstGPT)：Azure 真实到达、token 长度、会话与完成耗时；无实际文本；CC-BY-4.0。前两组约 188 MB，第三组约 220 MB；Elapsed time 不是 TTFT。本轮未下载。
- [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M)：真实多语言、多轮内容，公开非毒性版 ODC-BY，下载约 3.36 GB，可局部访问。顶层 timestamp 是最后一轮时间，assistant timestamp 是收到完整响应的时间，**不能误作请求 arrival**。若取样，只保留文本/匿名样本 ID，不保留 hashed IP、请求头、地理信息。
- [Alibaba xMaaS 2026](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-maas)：主要是日/五分钟实例和小时应用统计，不是本轮所需逐请求输入+到达时间。未下载。

## 固定上游和下载范围

数据：[alibaba-edu/qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912)，commit `5f7439c51ec248a0c585f7d90a41a6f57773b912`。

回放器：[blitz-serving/trace-replayer](https://github.com/blitz-serving/trace-replayer/tree/84c9193ac67ebbf0e08db161bc9b048d597c2f80)，commit `84c9193ac67ebbf0e08db161bc9b048d597c2f80`。

保存了 README、LICENSE、有关 schema/上下文的说明，以及小量回放器源代码，均在 `upstream/`。源码只是定点快照，不是完整可编译 checkout；许可证原样保留。

只取得两个文件的 **首连续 256 行**，不按模型性能选题。应用层实际读取 response bytes 426,946，包含本次保存的说明/源码和 trace 前缀；每次读取有合计 50 MiB 硬上限，取得前缀后关闭响应。完整 LFS 对象没有下载：

| 文件 | LFS 完整对象字节数 | 首 256 行时间范围（秒） | 本轮保留 |
| --- | ---: | --- | ---: |
| qwen_traceA_blksz_16.jsonl（To-C） | 56,354,493 | 0–92.516 | 254 |
| qwen_traceB_blksz_16.jsonl（To-B） | 96,209,982 | 0–10.648 | 256 |

LFS oid、URL、前缀 SHA256、源码摘要、读取字节数在 [下载清单](data/bailian_fetch_manifest.json)。前缀无法校验整个 LFS 对象的 oid，二者分别记录，不混淆。

过滤规则在查看模型结果前固定：input/output 必须是正整数；input+output <= 32,768；output <= 2,048；hash 数量等于 ceil(input/16)。**不截断，不改输出长度，不因排除补取后续行。** To-C 的第 166、186 行因 output 分别为 2,480、2,381 而排除（原始记录保留在排除日志）；To-B 无排除。

| 已保留集合 | 输入长度中位数/最大值 | 输出长度中位数/最大值 | 原始类型 |
| --- | --- | --- | --- |
| To-C 254 | 759 / 16,744 | 280 / 1,982 | text 182, search 51, image 16, file 5 |
| To-B 256 | 739 / 11,202 | 55 / 1,677 | api 228, text 28 |

image/file/search 只保留匿名 token 形状，**不是实际多模态或检索执行**。To-C 26 个请求 turn>1，但其前序可能在切片外；To-B 本切片均为第一轮。排除会减少到达负载，故只称过滤后的窗口，不称完整生产窗口复现。

## 回放器代码阅读与本地适配

官方 `src/dataset.rs` 的 `BailianDataset::inflate`：同一 hash 缓存并复用随机 16-token 文本块；最后不足 16 token 的块另行生成。`src/token_sampler.rs` 通过 tokenizer 解码/重编码验证字符串块长度，只显式接受 Qwen2Tokenizer，并加入特殊分隔符。`src/apis/openai_api.rs` 再将合成文本放入 user message，对 Qwen3 exact-shape 使用必须额外确认模板行为。官方数据 README 已明确 hash 来自套用模板后的模型输入，不能再套模板。

本地 `prepare_trace.py` 因此直接构造 token IDs：

1. 冻结 seed=1234；每个 hash 用 `SHAKE256("bailian-synthetic-token-block-v1", seed, hash)` 产生 16 个普通词表 token IDs。
2. Qwen3 本地 tokenizer 普通词表为 0..151642，排除 added/special IDs。tokenizer 文件 SHA256 保存在每个输出 manifest。
3. 同一个 hash 对应同一块，最后不足一块时取该块的前缀；input 长度完全一致。
4. 直接调用 `/v1/completions`，`prompt` 为整数数组；不 decode/re-encode，不套 chat template。

这不是原始 token 恢复，也不是官方 Rust RNG 的逐位重现。原始数据的 hash 是有损匿名信息；不存在从 hash 解密原文的操作。

输入间的 hash-prefix 关系被确定性保留，但不承诺生产 KV hit 率完全复现：切片冷启动；官方 QA 指出末块可含 padding；原始输出不是新模型合成输出，output→future-input 的缓存关系未完全再现；服务缓存块大小也必须一致配置并记录。

## 产物接口与复现

运行目录即本文件所在目录。准备命令不需要 GPU 或额外依赖：

```bash
python3 prepare_trace.py fetch --kinds toc tob --lines 256
python3 prepare_trace.py prepare --source data/bailian_toc_first256.raw.jsonl --out data/bailian_toc_first256.tokens.jsonl
python3 prepare_trace.py prepare --source data/bailian_tob_first256.raw.jsonl --out data/bailian_tob_first256.tokens.jsonl
python3 -m unittest -v test_prepare_trace.py
```

脚本拒绝覆盖已存在产物。重新生成请指定独立输出名/目录，保留冻结文件。下载步骤如需重跑，不删除旧文件来伪造首次运行。

每个 token JSONL 行包含 `prompt_token_ids`, `arrival_s`, `target_output_tokens`, `source_id`, `source_line`, `source_timestamp_s`, `input_length`, `hash_ids`, `chat_id`, `parent_chat_id`, `turn`, `type`, `content_origin`。

客户端原速调度：`planned_send = run_origin + row["arrival_s"]`，必须另记 actual_send/drift。改变负载倍率时保存 `arrival_s / rate_multiplier`，不可继续称原速。

形状性能线的请求体可使用：

```python
body = {
    "model": served_name,
    "prompt": row["prompt_token_ids"],
    "max_tokens": row["target_output_tokens"],
    "min_tokens": row["target_output_tokens"],
    "ignore_eos": True,
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},
}
```

这是固定生产长度的性能回放，不是自然 EOS 质量评估。需用服务 usage 确认实际输入/输出长度。五项 CPU 单测通过：确定性、seed 区分、完整共享前缀、ragged 前缀、长度/排除规则、源时间零点保留（后两项合并用例）。

## 补检：DODOCO、moe-bench 与 TensorRT-LLM 指南

本节于 2026-10-24 追加，只补齐相关工作边界，不改变冻结数据、配置或 GPU 范围。

### DODOCO：合成 token 不能代表真实路由，已有直接观察

[原论文 v2](https://arxiv.org/html/2605.20982v2)的正式标题为 *Diagnosing Overhead in Dispatch Operations: Cross-architecture Observatory*（2026-07-17）。它覆盖 Qwen3-30B-A3B 等五个检查点，对照 uniform mock、shuffled、remapped、Romansh、Opus、Wikitext，使用 H100、NeMo/Megatron-Core 和 dispatcher 的 input_splits 插桩。研究直接报告 mock 与真实文本的路由失衡存在差距；因此“随机 token 不能代表真实路由”不能作为我们的新发现。注意使用 v2，不能沿用 v1 关于 batch-size 趋势的旧表述。

论文 §III 明确公开文本数据可用标准分词复现，项目特有部分是小型 dispatcher 插桩；本次核对 arXiv 摘要、v2 全文及代码关键词链接，**未找到能核实为该论文官方的完整 harness/patch 下载地址**。这表示尚未核实可直接执行的官方代码，不是断言作者没有代码。它也不是带原始 arrival 的生产服务回放基准。

边界：其测量是固定序列/窗口下的路由与 dispatch 分析，不能代替本轮混合 P/D 在线服务的端到端时间线。其 EP 扫描结论也不能简单改写成“复制/重排专家没有用”：逻辑专家选择不变与物理 rank 负载改善是不同指标；原文 §VII 明确其发现并不否定各类系统优化。

### yecohn/moe-bench：可用调参 harness，不是 DODOCO 官方代码

[项目 README](https://github.com/yecohn/moe-bench)提供 vLLM/SGLang server 配置扫点、原始日志、延迟/SLO 排名和报告。其[四卡 Qwen3-30B 配置](https://github.com/yecohn/moe-bench/blob/main/configs/moe_parallelism_4gpu.yaml)采用固定长度和并发网格，不提供生产 arrival+真实文本的来源配对。本次没有证据把它和 DODOCO 作者/实现关联起来；也未安装或运行。它适合参考实验管理，不替代本轮生产形状/真实内容分开观察的设计。仓库首页及 pyproject 未见明确许可证，不默认拥有任意再分发权。

### NVIDIA 官方指南：模块排行、真实路由与服务收益必须分开

[TensorRT-LLM MoE Performance Guide](https://nvidia.github.io/TensorRT-LLM/developer-guide/moe-perf-guide.html)（页面最后更新 2026-10-19，生成 commit `0372799`）提供 `bench_moe` 模块扫点与 InferenceX 端到端交叉验证。它说明 perfect-routing 微基准与真实 router 可有差距；online EPLB 的统计/更新在小 per-GPU batch 下可能无法隐藏，推荐受益条件通常包括较大 EP、MoE 占比高和 rank 失衡。这些都是已有工程边界，不能把本机 A800 EP2 的结果扩展成 EPLB 普遍结论，也不把“均衡不等于净加速”本身叫新空白。本轮不安装 TensorRT-LLM，不将其 Hopper/Blackwell 的调参阈值直接套到 A800。
