# Structured sparse draft and critical-group rescue experiment

This experiment tests **target agreement**, not answer correctness. See
`PROTOCOL.md` for the pre-test design and limitations. No target weights change.

Models: local Qwen3-8B and Qwen3-30B-A3B-Instruct-2507. Four public-data task
sources, 32 train / 16 validation / 48 test prompts per model. Each target
generates up to 24 tokens. Evaluate four-token speculative windows at offsets
4, 12, 20, excluding windows that would extend past the target EOS.

Every sparse candidate runs all attention layers. Dense FFNs keep fixed
activation-ranked 256-channel blocks; MoE FFNs keep the highest-router-weight
experts. Rescue one of six equal-depth groups to full FFN computation. Dense
group 0 is layers 1–6, group 5 layers 31–36; MoE groups span 8 layers each.
Indices in JSON actions are zero-based. Layer ranges in prose are one-based.

The oracle uses future verification outcomes and is NOT an online policy. Static,
random, uniform, lagged-magnitude, and ridge policies have no access to current
target outputs. Lagged features come from the preceding verified target token.

## Reproduction

Use the existing environment:

```bash
cd /data1/workspace/jingzhe/LLM/LLM-Inference/experiments/sparse_self_draft
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest -v test_probe.py
CUDA_VISIBLE_DEVICES=3 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u probe.py --model /data1/hf_models/Qwen3-8B --out results/dense_reproduction
```

GPU numbers are examples, not reservations; check availability before running.
Output directories must be fresh. The cached public-data manifest resolves from
the sibling `../dual_gpu_pipeline/results/` experiment after workspace migration.

MoE can run with the same `--phase all` default. For the main run we parallelize
independent prompt subsets (NOT model execution). On four available GPUs, run
indices 0,1,2,3 with separate output directories:

```bash
CUDA_VISIBLE_DEVICES=4 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u probe.py --model /data1/hf_models/Qwen3-30B-A3B-Instruct-2507 --out results/moe_trainval_s0 --phase trainval --shards 4 --shard-index 0
```

After **all four train/validation workers complete**, merge and freeze:

```bash
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python merge_shards.py trainval results/moe_main results/moe_trainval_s0 results/moe_trainval_s1 results/moe_trainval_s2 results/moe_trainval_s3
```

Only then run four test workers, substituting index and output directory:

```bash
CUDA_VISIBLE_DEVICES=4 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u probe.py --model /data1/hf_models/Qwen3-30B-A3B-Instruct-2507 --out results/moe_test_s0 --phase test --shards 4 --shard-index 0 --policy results/moe_main/frozen_policy.json
```

Merge and analyze after all workers finish:

```bash
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python merge_shards.py test results/moe_main results/moe_test_s0 results/moe_test_s1 results/moe_test_s2 results/moe_test_s3
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python analyze.py results/dense_main results/moe_main
```

## Artifacts and interpretation

- `dataset.json`: exact sampled prompts, source IDs and split membership.
- `masks.json`: retained dense channel blocks or MoE expert-count rule.
- `{train,validation,test}.jsonl`: every window, six rescue counterfactuals, base
  sparse draft, full sequential reference, verification outputs, timings, and
  lagged controller features. These are not all independent statistical samples.
- `frozen_policy.json`: selected retention, regularization, static group, fitted
  coefficients and all validation candidates; written before test execution.
- `coverage.json`: missing windows from short/EOS-completed responses.
- `timing.json`: three repeated rounds after warmup on a fixed validation subset.
- `analysis.json`, `policies_by_dataset.csv`: metrics, prompt-paired bootstrap
  intervals and per-dataset breakdown. Confidence intervals are exploratory,
  not multiple-comparison-adjusted confirmatory claims.
- `completion.json`: terminal successful state (not just a progress marker).

The recorded latency ratio is an **independent-window eager-HF iteration cost
estimate**. It excludes selection/feature capture overhead, excludes prefill,
does not include a fifth bonus token, and is not full end-to-end D speedup or a
comparison against vLLM. MoE uses eager expert dispatch. No measured latency may
be extrapolated into a mature serving framework without a separate benchmark.
An oracle or assumed perfect-acceptance ratio does not represent a deployable
result. Changing draft tokens may change MoE verification's expert-union cost.

Original `results/dense_smoke` used the earlier copying KV branch; it completed.
Original `results/moe_smoke` was interrupted. Both are retained. The resumed MoE
smoke and all main runs use immutable-prefix-view cache branches; none of the
smoke metrics contributes to main evaluation or policy selection.

## CUDA Graph / expert-backend runtime follow-up

`RUNTIME_PROTOCOL.md` specifies a separate closed-loop decode experiment.
It applies static KV and CUDA Graph to both the full target baseline and sparse
speculation; the latter includes correction/bonus tokens, cache rewind and CPU
accept/reject cost. It reuses the frozen masks/rates, selects K and fixed rescue
on fresh validation prompts, and tests on fresh prompts. This is fixed-length
64-token timing (EOS ignored in BOTH paths), not answer quality or vLLM serving.

```bash
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest -v test_probe test_runtime
CUDA_VISIBLE_DEVICES=3 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u runtime_followup.py --model /data1/hf_models/Qwen3-8B --previous results/dense_main --out results/dense_runtime_reproduction
CUDA_VISIBLE_DEVICES=4 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u runtime_followup.py --model /data1/hf_models/Qwen3-30B-A3B-Instruct-2507 --previous results/moe_main --out results/moe_runtime_reproduction
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python runtime_analyze.py results/dense_runtime_reproduction results/moe_runtime_reproduction
CUDA_VISIBLE_DEVICES=4 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python runtime_diagnose.py results/moe_runtime_reproduction
```

Check GPU availability first. `--smoke` uses disjoint training-pool prompts and
smaller shapes. `backend_screen.json` retains every candidate backend and capture
failure; `frozen_policy.json` is written before test; `test.jsonl` records paired
timings and full token sequences. `stage_profiles.json` and `runtime_numerics.json`
are separate untimed/instrumented diagnostics, not benchmark records.

## Versioned engineering optimizations

See `ENGINEERING_REPORT.md` for V0/V1/V2 comparisons and the frozen fresh-test
W8 result, and `ENGINEERING_NOTES.md` for kernel screening and design decisions.
Local Git contains the original baseline and each implemented version; result
directories are ignored by Git but retained on disk.

Flags in `runtime_followup.py`: `--fused-norms`, `--fast-attention`,
`--experts local_fused` (MoE), and `--draft-bits 8`. MoE additionally needs an
explicit memory budget such as `--quant-layers 32` on the current 80GB device.
The target remains BF16. Current W4 kernels did not pass the speed gate.
`--validation-only` performs selection without test execution;
`--frozen-policy` reuses a chosen policy without selecting on the new test.

```bash
CUDA_VISIBLE_DEVICES=3 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest test_probe test_runtime test_kernels -v
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python runtime_analyze.py results/dense_engineering_w8_fresh results/moe_engineering_w8_fresh
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python engineering_analyze.py
```

The specialized kernels are experimental single-batch, short-context paths,
not general-purpose vLLM replacements. Output differences and memory costs are
recorded; no strict lossless or answer-quality improvement claim is made.
# 后续探索结果（2026-09-29）

上一轮见 [WIDTH_REPORT.md](WIDTH_REPORT.md)：Dense 新题净 1.160×，相对
旧推测方案再快 1.066×；MoE 内部缩宽未获益。包含冻结配置、全部负结果、
EOS 上限与质量验证限制，复现命令见报告。执行代码快照 `bea00b2`。

最新见 [NEURON_USE_REPORT.md](NEURON_USE_REPORT.md)：保持宽度、量化和内核
不变，逐神经元静态选择使冻结方案新题达到 1.209×，相对上一轮最佳方案
额外降低 4.0% D 延迟。简单激活/加权激活对照为 1.224/1.229×，梯度评分
没有显示额外价值，未据测试结果重选方案。仅 batch1 固定 64-token D；
不宣称严格无损、回答质量提升或 vLLM 收益。执行代码快照 `c354fcb`。

路线图首轮实际实验见 [ROADMAP_EXPERIMENT_REPORT.md](ROADMAP_EXPERIMENT_REPORT.md)
（2026-09-30）：R00完成既有分歧的数值/状态诊断；R02同总通道预算的层组分配
在32题验证与独立进程复测中额外降低D延迟1.79%/1.80%，未达到预注册2%扩展门槛，
因此保留全部对照与负结果，停止扩大搜索。数据为验证筛查，不是新留出测试。

第二轮见 [R03_R07_REPORT.md](R03_R07_REPORT.md)：完成融合均值补偿、块内位置预算
及必要对照。R03 主验证/独立复测降低 D 延迟 0.33%/0.32%，没有可靠净收益；
R07“先宽后窄”降低 1.999%/1.985%，但未证明优于冻结 R02，且额外需要约
4.37 GB 打包 FFN。两者均未过预注册扩展门槛，保留负结果并停止本轮扩展。

全部剩余 R 的本轮长期探索已完成：[总报告](LONG_ROADMAP_REPORT.md)、
[逐项证据矩阵](results/longrun_20260930/COVERAGE.md)、[进度表](LONG_ROADMAP_PROGRESS.md)、
[统一协议](LONG_ROADMAP_PROTOCOL.md)、[已完成批次证据](LONG_ROADMAP_BATCH_AB_REPORT.md)、
[MoE](LONG_ROADMAP_MOE_REPORT.md)、[框架](LONG_ROADMAP_FRAMEWORK_REPORT.md)、
[完整质量](LONG_ROADMAP_QUALITY_REPORT.md)、[复现入口](LONG_ROADMAP_REPRODUCE.md)。
阶段报告区分实测、诊断和停止条件；冻结后的128题原型及六组框架测试均已完成。
完整质量另列；没有宣称严格无损，也未把低并发收益外推到高并发部署。
