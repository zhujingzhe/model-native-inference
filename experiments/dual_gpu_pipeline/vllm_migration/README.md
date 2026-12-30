# 原生 vLLM 中间层推测实验

本目录是固定版本的研究接入，不是通用插件或上游提交。使用真实 AsyncLLM、
V2 model runner、Qwen3 层、FA2、paged KV、原生 logits/sampler；不运行旧
CleanQwen3 目标模型。详细结果在 `../results/vllm_migration_20260926/`。

支持范围：本机 vLLM 0.30.0、原版 Qwen3-8B BF16、A800 SM80、batch1、
greedy、max_model_len=4096，关闭 prefix caching。原生 V0 保持编译/CUDA Graph；
V1/V2 使用相同编译阶段和 stage Graph。实验流水线在一个 TP1 worker 内使用
两张 GPU，不等于 vLLM 原生 TP2 或 PP2，也不是每卡一份完整模型。

第一块可见 GPU 放后段和原生 sampler，第二块放前 18 层及预测器。为保留
原生融合边界，第 19 层 norm/QKV/RoPE 在前卡，Attention 前交接。
`--checkpoint 0`（默认）表示完整前段；16/17 是在未来 token 的第 17/18 层
Attention 前暂停。拒绝时不提交剩余段，不能抢占已经提交的 CUDA kernel。
当前验证集上 16/17 均较慢，未作为默认；没有断言 18 是所有负载的最优点。

## 本机复现

从项目根目录执行。先检查 GPU 占用并选择空闲双卡，不终止其他用户任务。
以下示例假设物理 6/7 空闲；安装好的独立环境为 `.venv-vllm030`，无需修改
旧环境。输出使用新目录，脚本拒绝覆盖已有实验。

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=6,7
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$PWD/.venv-vllm030/bin:$CUDA_HOME/bin:$PATH"
export VLLM_LOGGING_LEVEL=WARNING VLLM_DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_RPC_BASE_PATH="$(mktemp -d /tmp/vllm-repro.XXXXXX)"
export VLLM_CACHE_ROOT="$PWD/.cache-vllm030"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache-vllm030/inductor"
RUN_DIR="$(mktemp -d "$PWD/results/vllm-repro.XXXXXX")"
export TMPDIR="$RUN_DIR"

python -m vllm_migration.benchmark_native --per-dataset 4 --tokens 64 --rounds 2 \
  --output "$RUN_DIR/native.json"

python -m vllm_migration.benchmark_native --per-dataset 4 --tokens 64 --rounds 2 \
  --mode segmented --compile-stages --reference "$RUN_DIR/native.json" \
  --output "$RUN_DIR/segmented.json"

python -m vllm_migration.benchmark_native --per-dataset 4 --tokens 64 --rounds 2 \
  --mode pipeline --compile-stages \
  --predictor results/layer_checkpoint_search_20260923/predictor_layer18.pt \
  --reference "$RUN_DIR/native.json" --output "$RUN_DIR/pipeline.json"

python -m vllm_migration.report "$RUN_DIR/native.json" "$RUN_DIR/pipeline.json" \
  --output "$RUN_DIR/comparison.json"
```

测试集使用 `--split test --per-dataset 8 --tokens 128 --rounds 2`；较长输入使用
`--split long_test`，其余相同。所有待比较路径必须使用相同提示/长度/轮次。
同资源对照另运行 native `--tp 2`；TP2 可因并行数值顺序改变 greedy 轨迹，
若输出不一致，严格配对脚本会拒绝，不因此放宽接入版对原生 TP1 的要求。

## 正确性与时间线（非性能）

```bash
python -m vllm_migration.check_execution --reference "$RUN_DIR/native.json" \
  --checkpoint 16 --trace "$RUN_DIR/trace.json" --output "$RUN_DIR/execution.json"
python -m vllm_migration.analyze_trace "$RUN_DIR/trace.json" \
  --output "$RUN_DIR/trace_summary.json"
```

上述程序强制命中/拒绝并比较逻辑 KV，且采集真实预测的 GPU 时间线。
所有诊断显式 `timing_valid=false`，不能用于 speedup；普通 benchmark 不安装
这些包装。源码、环境和模型固定，推理基线、强制分支和理想预测不能混用。

主指标 D 是首输出之后到完成的总耗时，N 输出对应 N−1 个 D token；包含
预测、通信、拒绝重算、调度和 IPC，排除启动、编译、预热及 HTTP。另报首
token 和 P+D。固定生成长度并忽略 EOS，不代表生产并发吞吐或所有采样设置。
