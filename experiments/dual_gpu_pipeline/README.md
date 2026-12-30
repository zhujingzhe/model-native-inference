# Qwen3-8B inference experiments

## Current research focus (2026-09-26)

The active work is now [integration and evaluation inside vLLM](VLLM_MIGRATION_PLAN.md):
native vLLM vs the segmented implementation with speculation disabled vs enabled.
The custom-engine results below are retained as prototype evidence, **not speedups
over vLLM**. New work must use the native target model and include integration
overhead, real prediction failures, and decode-only as well as P+D timing.

The original `parallel_inference.py` is an experimental one-token pipeline. On
one GPU it still verifies every token with all 36 layers, while speculative
front-layer work competes for the same compute resources. It should not be used
as the default fast path.

The practical single-GPU fast path is `cuda_graph_inference.py`. It captures the
complete fixed-shape decode step (all decoder layers, LM head, argmax, and output
write) as one CUDA Graph. Prefill remains eager because prompt lengths vary.

Run the fair benchmark with the repository's environment:

```bash
DEVICE=cuda:0 MAX_NEW_TOKENS=64 ROUNDS=5 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python \
  benchmark_cuda_graph.py
```

The benchmark warms both paths, alternates their order, reports medians, and
requires exact generated-token equality. CUDA Graph capture is intentionally
outside the measured region because it is a one-time runner initialization cost.

Measured on the local NVIDIA A800 with three rounds:

| New tokens | Max sequence | Eager | CUDA Graph | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 256 | 33.78 tok/s | 64.87 tok/s | 1.921x |
| 64 | 1024 | 35.02 tok/s | 56.31 tok/s | 1.608x |

Use the smallest `MAX_SEQ_LEN` that safely contains the prompt and generated
tokens. The current static cache attends over that fixed allocation during
decode, so an unnecessarily large value costs throughput.

Current scope: batch size 1, greedy decoding, and one captured graph per model,
cache shape, and device. Recreate the runner if any of those change.

The dual-GPU path remains experimental. It needs two otherwise idle GPUs and a
favorable hit/miss cost tradeoff; testing it on a busy second GPU gives misleading
results.

The September 23 two-A800 experiment is recorded in
[`DUAL_GPU_RESULTS_20260923.md`](DUAL_GPU_RESULTS_20260923.md). The new
`benchmark_dual_gpu.py` compares warmed single-GPU eager/Graph baselines with
dual-GPU serial/speculative paths, checking every generated token. Add
`--stage-graphs` to use `dual_gpu_graph_inference.py`, which captures the three
stages and overlaps the probe with verification. In this short-context pilot,
the best real dual-GPU configuration reached 65.24 tok/s versus 65.32 tok/s for
single-GPU Graph. `--oracle` is a diagnostic perfect-prediction control, not a
deployable speedup. Exactness here is relative to the custom CleanQwen3 baseline;
the report documents existing differences from the official HF model.

```bash
CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python benchmark_dual_gpu.py \
  --stage-graphs --tokens 64 --rounds 3 --max-seq-len 256 \
  --output results/dual_gpu_new.json
```

Use a fresh result path for each run. `dual_gpu_inference.py` now interprets
`MAX_NEW_TOKENS` as the exact output count, including the first prefill output.

For early stopping of incorrect speculative work at layer 28, compare the
original graph (`0`) with prefix checkpoints (`4`, `8`, `12`):

The follow-up [segmented-results report](DUAL_GPU_SEGMENTED_RESULTS_20260923.md)
records 67.32 tok/s with an 8-layer checkpoint and real, ungated predictions,
versus 50.67 tok/s for the same monolithic configuration and 65.35 tok/s for the
single-GPU Graph baseline. This is a 3.01% gain over that baseline in a small
batch-1 pilot, not a claim about two-GPU aggregate serving throughput.

```bash
CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python benchmark_dual_gpu.py \
  --stage-graphs --splits 28 --checkpoints 0,4,8,12 \
  --modes off:0,prob:0,prob:0.8,prob:0.99 --oracle \
  --tokens 64 --rounds 3 --max-seq-len 256 \
  --output results/dual_gpu_segmented_new.json
```

A checkpoint of `8` captures layers 1–8 and 9–28 separately. Only the first
graph is submitted before verification; the suffix is submitted only on a hit.
This is one stop checkpoint, not a checkpoint every eight layers. On a miss the
submitted prefix is drained before reusing its KV/input buffers, and the suffix
is never launched. A dedicated decision stream keeps acceptance off the busy
draft stream. Ordinary, non-speculative front passes still use the full graph.
The default checkpoint remains `0`, preserving the original behavior. Neither
weights, predictor, batching nor fixed layer ownership changes in this test.

`test_segmented_speculation.py` uses a tiny random model on two GPUs to check
forced hit/miss/mixed paths, disabled speculation, short outputs, cache bounds,
exact confirmed KV, and actual prefix/suffix replay counts:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python \
  -m unittest -v test_segmented_speculation.py
```

To isolate the cost of confidence gating and graph submission, compare:

- `prob:0`: original softmax prediction with a host confidence read, but always
  speculate (the previous segmented baseline).
- `argmax:0`: direct logit argmax, no softmax or host confidence read; prediction
  and prefix remain separate graphs.
- `fused:0`: direct argmax plus speculative prefix in one graph. An external
  token-ready event lets the decision stream wait for the prediction without
  waiting for the whole prefix. Final target verification remains unchanged.

The two new modes are unconditional, require threshold `0`, and are opt-in.
`fused` also requires a nonzero checkpoint and `--stage-graphs`. Prediction IDs
can differ from softmax-based argmax under rounding; the target's output is
always checked against the same unmodified greedy reference.

The [fused/checkpoint experiment report](DUAL_GPU_FUSED_RESULTS_20260923.md)
records 67.82 tok/s for argmax plus a 9-layer checkpoint versus 67.30 for the
previous probability/8-layer path and 65.30 for single-GPU Graph, using medians.
However, an anomalously slow round makes the new paths slightly slower than the
old one when summing **all** measured times. This is not yet evidence of a stable
extra speedup; the report retains both statistics and the raw outlier. Fusing
the graph showed no additional benefit over standalone argmax at checkpoint 9.

```bash
CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python benchmark_dual_gpu.py \
  --stage-graphs --splits 28 --checkpoints 6,7,8,9,10 \
  --modes off:0,prob:0,argmax:0,fused:0 --diagnostics \
  --tokens 64 --rounds 5 --max-seq-len 256 \
  --output results/dual_gpu_fused_new.json
```

`--diagnostics` runs separately **after** performance measurements, on prompt 0.
It records prefix GPU duration, whether the prefix was complete when the host
returned from waiting for the verifier, host decision time, the GPU gap before
resuming on a hit, and host drain time on a miss. These instrumented runs are
not included in the throughput results. Their CPU/GPU intervals have different
boundaries and must not be summed as a per-token cost breakdown. No cross-GPU
CUDA event timestamps are subtracted.

See `PREDICTOR_FINDINGS.md` and `benchmark_drafting.py` for the measured cost of
the current predictor, prompt-lookup decoding, and an optional small assistant
model benchmark.

## Frozen-target early predictor pilot (layers 18/20/24)

The [pilot report](DUAL_GPU_EARLY_PREDICTOR_RESULTS_20260923.md) records a held-out
**8.98% throughput gain** (64.93 to 70.77 tok/s) with layer-18 prediction and
a 16-layer speculative checkpoint. It does **not** reach 20%. All 16,896
compared output tokens in 264 formal runs match the unchanged custom reference.

`early_predictor.py` adds a rank-64 residual map (`h + up(down(h))`) before
the frozen draft norm and vocabulary head: 528,384 trainable parameters per
layer. It transforms **proposals only**, never the hidden states passed to the
verifier or reused with target KV. Both standalone and fused prediction paths
support it; existing runners default to an identity map.

`train_early_predictor.py` collects the target's own greedy trajectories and
trains with next-token cross entropy. The model is frozen. The small bilingual
prompt set has 48 training, 8 validation, and 8 held-out test prompts; splits are
by whole prompt, not randomly mixed token states. Epochs are selected on
validation, and test trajectories are not collected during training.

`benchmark_early_predictor.py` compares an unchanged single-GPU Graph baseline,
raw early predictions, and trained predictions with segmented early stopping.
It chooses among layers 18/20/24 on validation before opening test evaluation.
All cases are warmed and interleaved; every generated token is checked against
the same custom-model eager reference. Both all-run and median speeds are saved,
without removing slow runs. This remains batch-1 fixed-length greedy inference,
not a certification of Hugging Face equivalence or sampling correctness.

```bash
# Recheck GPU availability first. Use new paths; results are not overwritten.
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python train_early_predictor.py \
  --output results/early_predictor_new

CUDA_VISIBLE_DEVICES=2,3 HF_HUB_OFFLINE=1 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python benchmark_early_predictor.py \
  --predictors results/early_predictor_new \
  --output results/early_predictor_new/benchmark.json
```

The new nonzero-adapter test in `test_segmented_speculation.py` checks normal
and fused proposals, unchanged target weights/input hidden states, and exact
generated tokens plus valid KV across hits/misses and cache boundaries.

## Multi-dataset layer/checkpoint/gate experiment

The [completed experiment report](results/multidata_predictor_20260923/run/REPORT.md)
records a **20.75%** held-out short-context throughput gain (61.64 to 74.43
tok/s), with a paired-prompt bootstrap interval of 18.78%–22.81%. This is not
a universal 20% guarantee: the same configuration gains 12.23% on the sampled
English LongBench task and only 1.03% on Chinese. Full layer/dataset accuracy
results are in [this CSV](results/multidata_predictor_20260923/run/accuracy_by_layer_dataset.csv).
The selected layer-17 configuration uses a monolithic 17-layer speculative
front; layer-19's validation finalist instead uses a 17-layer stop checkpoint.
All 136,704 compared tokens in 2,136 formal runs match the custom reference.

`prepare_predictor_datasets.py` freezes public GSM8K, MBPP and Dolly subsets
(192 train / 64 validation / 128 test prompts each), plus a separate bilingual
LongBench generalization set. It records source URLs/revisions and sample IDs.
Short prompts must fit 448 tokens; long prompts are kept whole within 512–4032
tokens. These length-filtered subsets are not full official benchmark scores.

`multidata_predictor.py train` captures layers 16–32 on the same frozen-target
trajectories, stops at EOS, and trains 17 independent rank-64 proposal heads
with equal training budgets. Validation selects epochs, never test data.

`benchmark_multidata_predictor.py select` scans all 17 layers on validation,
shortlists three, searches B checkpoints (including a monolithic control) and
confidence gates, then confirms each finalist with two validation timing rounds.
It locks one global configuration by dataset-macro speedup. The test commands
run only after this lock; they do not change the configuration or weights.

```bash
# Recheck GPU availability, and choose a new output directory for each run.
python prepare_predictor_datasets.py --output results/multidata_new/data
CUDA_VISIBLE_DEVICES=2 python multidata_predictor.py train \
  --manifest results/multidata_new/data/manifest.json --output results/multidata_new/run
CUDA_VISIBLE_DEVICES=2,3 python benchmark_multidata_predictor.py select \
  --directory results/multidata_new/run
CUDA_VISIBLE_DEVICES=2 python multidata_predictor.py evaluate \
  --manifest results/multidata_new/data/manifest.json --output results/multidata_new/run
CUDA_VISIBLE_DEVICES=2,3 python benchmark_multidata_predictor.py test \
  --directory results/multidata_new/run
python report_multidata_predictor.py --directory results/multidata_new/run
```

Accuracy uses all held-out prompts. Expensive throughput measurements use
predeclared subsets (16 short prompts per dataset, 8 per long-context task),
three timing rounds, and paired prompt-level bootstrap intervals. Tokens and
timing repeats are not treated as independent samples. The fixed output length
for each benchmark prompt is its previously collected EOS-trimmed target length,
capped at 64, supplied equally to all methods. Thus no post-EOS tokens are counted,
but these timings do not include online EOS-detection overhead. Prefill/decode
and hit/miss instrumentation runs separately, outside throughput measurements.

## Fixed-layer bilingual predictor ablation

The [completed fixed-layer report](results/mixed_predictor_20260923/run/REPORT.md)
selects rank 128 with CE+KL on validation. On fresh, paired test prompts, the
three original English short-task types improve from **20.83% to 24.79%** over
single-GPU Graph; with Chinese short instructions included, the new predictor
is **4.26% faster than the old predictor** (20.63% over single GPU). The four
long-input tasks improve by 3.55% over the old predictor overall, but English
LongBench's point estimate regresses by 1.52% (paired interval crosses zero).
All 46,080 output tokens in 720 formal timing runs match the frozen reference.
These are batch-1 sampled workloads, not a universal 25% or 30% guarantee;
the default predictor and inference engines are unchanged.

`prepare_mixed_predictor.py` expands the previous training set to 1,856 prompts,
adding Chinese Alpaca instructions, Chinese CMRC reading contexts, and longer
English Dolly inputs. It retains 320 validation prompts and freezes 344 fresh
test prompts, excluding every prompt used in the preceding experiment. Chinese
CMRC contexts and new instruction groups are kept across only one split.

`mixed_predictor.py` keeps the target and layer 17 fixed. It collects early and
final-layer hidden states on the target's own greedy trajectories, then trains
rank 64/128 predictors with hard CE or 0.5 CE + 0.5 full-vocabulary target-to-draft
KL (temperature 1). Both objectives use identical initialization/order per rank.
All four runs use six epochs; validation chooses checkpoints. Collection can
run in two disjoint shards on separate GPUs; training can likewise run one rank
per GPU. No inference-engine, quantization or attention changes are involved.

`benchmark_mixed_predictor.py select` measures the four candidates at identical
layer/checkpoint/argmax settings. It locks a winner by six-dataset validation
macro speedup before the test collection/evaluation commands can run. The test
benchmark interleaves the single-GPU baseline, unchanged old predictor and new
winner on the same prompts, with exact-token checks and three timing rounds.

```bash
# Use the llm_infer Python environment and check GPU availability first.
python prepare_mixed_predictor.py \
  --previous results/multidata_predictor_20260923/data --output results/mixed_new/data
# Run both shard commands; independent shards may run concurrently.
CUDA_VISIBLE_DEVICES=2 python mixed_predictor.py collect --shard 0 \
  --manifest results/mixed_new/data/manifest.json --output results/mixed_new/run
CUDA_VISIBLE_DEVICES=3 python mixed_predictor.py collect --shard 1 \
  --manifest results/mixed_new/data/manifest.json --output results/mixed_new/run
# After BOTH collection shards finish, run both rank commands.
CUDA_VISIBLE_DEVICES=2 python mixed_predictor.py train --rank 64 \
  --manifest results/mixed_new/data/manifest.json --output results/mixed_new/run
CUDA_VISIBLE_DEVICES=3 python mixed_predictor.py train --rank 128 \
  --manifest results/mixed_new/data/manifest.json --output results/mixed_new/run
CUDA_VISIBLE_DEVICES=2,3 python benchmark_mixed_predictor.py select \
  --directory results/mixed_new/run
CUDA_VISIBLE_DEVICES=2 python mixed_predictor.py collect_test --shard 0 \
  --manifest results/mixed_new/data/manifest.json --output results/mixed_new/run
CUDA_VISIBLE_DEVICES=3 python mixed_predictor.py collect_test --shard 1 \
  --manifest results/mixed_new/data/manifest.json --output results/mixed_new/run
CUDA_VISIBLE_DEVICES=2 python mixed_predictor.py evaluate \
  --manifest results/mixed_new/data/manifest.json --output results/mixed_new/run
CUDA_VISIBLE_DEVICES=2,3 python benchmark_mixed_predictor.py test \
  --directory results/mixed_new/run
python report_mixed_predictor.py --directory results/mixed_new/run \
  --manifest results/mixed_new/data/manifest.json
```

The output `REPORT.md`, `accuracy_test.csv`, `speed_test.csv` and
`relative_to_old.json` distinguish improvements over the single-GPU reference
from improvements over the old predictor on this same workload. The limits of
the preceding benchmark still apply: custom-model greedy equivalence only,
batch 1, at most 64 outputs and no timed online EOS detection. Validation speed
screening is small (four prompts per dataset); rankings are not a guarantee.

## Joint layer/checkpoint search with the bilingual predictor

The [completed joint-search report](results/layer_checkpoint_search_20260923/REPORT.md)
selects **layer 18, complete speculative front** after screening 43 pairs and
confirming the finalists twice. On fresh paired tests, the original three
English short-task types improve from 24.71% to **26.67%** over single-GPU Graph.
Across all four short-task types the new configuration is **1.15% faster than
K17/C0** (paired 95% ratio interval [1.005, 1.018]); the long-input point estimate
is +0.72%, but its interval [0.997, 1.018] crosses no improvement. These are small
incremental gains, not a universal 30% speedup. Segmented cancellation helps
layers 19/20 in validation, but does not beat the selected layer-18 full front.
All 88,320 tokens in 1,380 formal timing runs match the frozen custom reference;
all 552,599,552 checked layer-17 hidden elements also match the earlier cache.
The old default configuration and inference engines remain unchanged.

`layer_checkpoint_search.py` keeps rank=128 and the CE+KL objective fixed, and
trains separate predictors for layers 14--20 (reusing the existing layer-17
checkpoint at its own layer). For train/validation it replays cached target IDs
through the first 20 layers, checks every layer-17 hidden value against the old
full-model cache, and reuses the original final-layer teacher features. This is
sequential decode collection, not batched teacher forcing or a new runtime.

The 43 predeclared layer/checkpoint combinations include complete speculative
fronts and segmented cancellation. `benchmark_layer_checkpoint_search.py select`
screens all pairs on two validation prompts per dataset, then confirms the top
three pairs plus K17/C0 on eight prompts per dataset for two timing rounds. The
winner is locked before opening fresh test evaluation. New heldouts exclude
both previous runs; English LongBench has only one unseen eligible document
group remaining and is explicitly omitted, leaving seven test datasets.

```bash
# Check that GPUs 2 and 3 are available; use a new result directory.
python layer_checkpoint_search.py prepare --output results/layer_search_new
CUDA_VISIBLE_DEVICES=2 python layer_checkpoint_search.py collect \
  --output results/layer_search_new --shard 0
CUDA_VISIBLE_DEVICES=3 python layer_checkpoint_search.py collect \
  --output results/layer_search_new --shard 1
# Run after both collection shards finish. Each row may run on its own GPU.
CUDA_VISIBLE_DEVICES=2 python layer_checkpoint_search.py train \
  --output results/layer_search_new --layers 14 16 18
CUDA_VISIBLE_DEVICES=3 python layer_checkpoint_search.py train \
  --output results/layer_search_new --layers 15 19 20
CUDA_VISIBLE_DEVICES=2,3 python benchmark_layer_checkpoint_search.py select \
  --directory results/layer_search_new
CUDA_VISIBLE_DEVICES=2 python layer_checkpoint_search.py collect_test \
  --output results/layer_search_new --shard 0
CUDA_VISIBLE_DEVICES=3 python layer_checkpoint_search.py collect_test \
  --output results/layer_search_new --shard 1
CUDA_VISIBLE_DEVICES=2 python layer_checkpoint_search.py evaluate \
  --output results/layer_search_new
CUDA_VISIBLE_DEVICES=2,3 python benchmark_layer_checkpoint_search.py test \
  --directory results/layer_search_new
python report_layer_checkpoint_search.py --directory results/layer_search_new
```

Fresh test timing alternates single-GPU Graph, the existing K17/C0 configuration
and the selected configuration. When the selected checkpoint is nonzero, a
same-layer full-front control is also measured. `REPORT.md`, `checkpoint_scan.csv`,
`accuracy_by_layer.csv` and `speed_test.csv` record all outcomes without changing
the default engine. Batch-1, custom greedy reference and fixed-output/EOS timing
limitations remain unchanged.

## Decode-only speedup (separate first-token timing boundary)

The locked layer/checkpoint configuration can be remeasured without repeating
the search or overwriting its original results:

```bash
# Check GPU availability first; use the llm_infer Python environment.
CUDA_VISIBLE_DEVICES=2,3 python benchmark_layer_checkpoint_search.py decode \
  --directory results/layer_checkpoint_search_20260923
python report_layer_checkpoint_search.py --decode-only \
  --directory results/layer_checkpoint_search_20260923
python -m unittest test_decode_timing test_multidata_metrics
```

`performance_decode.json` stores a separate uninstrumented P+D run and a P/D
timing run per prompt/configuration/round; both outputs must match the frozen
reference. The latter synchronizes both GPUs once after the first token is
computed and prepared for decode. Everything after that boundary through final
GPU completion is D, including failed speculation, communication and host
scheduling. With N output tokens, **D has N-1 tokens**, not N. Aggregate decode
speedup is `sum(baseline D seconds) / sum(candidate D seconds)` on paired prompts,
rounds and output lengths; ms/token is `1000 * sum(D seconds) / sum(N-1)`.
Confidence intervals resample whole paired prompts, not tokens or timing rounds.

`DECODE_REPORT.md` and `decode_speed.csv` report D speedup separately from the
uninstrumented P+D speedup and expose the first-token-boundary timing effect.
This reuses the existing test prompts and locked predictor, so it is a timing
remeasurement, not fresh validation or a new parameter search. Earlier P+D
records without this boundary cannot be converted to pure D measurements.
The reference is still the custom-model single-GPU CUDA Graph, **not vLLM**;
known bias/RMSNorm differences from official Qwen3 remain outside this change.
