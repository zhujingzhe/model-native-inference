# Engineering optimization log — 2026-09-29

User authorized implementation and version control to pursue further measured
speed gains. Local Git baseline: `180c788`. No remote pushes, package upgrades,
checkpoint changes, or deletion/overwrite of earlier result directories.

## Comparisons and gates

- Separate implementation gain (new full autoregressive / old full autoregressive)
  from speculative gain (new sparse speculation / equally optimized full model).
- V1: fuse Qwen RMSNorm for both paths; MoE also uses direct expert-weight loads
  and within-expert multi-token matrix multiplication, without gathered weights.
- First gate: native BF16 reference, strided top-4 views, changing routing/input
  under graph replay, and checkpoint-layer microbenchmarks. Then full-model smoke,
  validation selection and paired repeated decode testing.
- Keep the existing 8-validation / 32-test prompt manifest for V0/V1 paired
  engineering regressions. These are previously evaluated prompts, NOT a fresh
  held-out research result. Select policies only on validation. A later candidate
  intended as a generalizable gain needs a separately frozen fresh test.
- Same 64-output fixed-length D protocol as `RUNTIME_PROTOCOL.md`; report EOS,
  output differences, memory, and bonus/rejection cost. No vLLM or lossless claim.
- V2 choices will follow the measured kernel attribution rather than adding a
  predictor. A low-bit draft is allowed, but the target and its verification must
  remain full precision; quantization costs and changed acceptance must be counted.

## V1 implementation

`expert_kernels.py`: local BF16 expert backend for Qwen3, N<=16 and top-k<=8.
GPU-side routing dispatch; no CPU expert loop. Gate/Up+SiLU fusion, direct Down
weight reads, deterministic routed reduction. BF16 rounding boundaries track
the native batched implementation. All model attention, norm, routing and head
remain semantically unchanged, but numerical bit identity is not promised.

`runtime_kernels.py`: RMSNorm fuses FP32 variance and normalization, BF16 cast,
and weighted output. Used for both full baseline and sparse draft.

`bench_experts.py` tests real layer-25 checkpoint weights with fixed random
activations/routing. Microbenchmark output: `results/engineering_v1/expert_micro.json`.
The first run observed 1.68–4.11× expert-kernel gains at N=1/3/5/9/16, top-k=4/8;
these are NOT full-model gains. Relative L2 error to native batched_mm <0.00085.

Two CUDA tests in `test_kernels.py` passed before full-model runs. Full-model
smokes retained in `results/{dense,moe}_engineering_smoke_v1/`.
Main paired workloads: `results/{dense,moe}_engineering_v1/`.
`profile_runtime.py` attributes CUDA kernel costs outside benchmark timers.

## V2: measured attention/copy bottleneck

The V1 MoE profiler measured roughly 1.43 ms/step in memory-efficient attention,
1.01 ms in repeated KV copies, plus RoPE cat/multiply/add kernels. V2 adds
`decode_attention.py`: fused RoPE + static-cache writes and direct GQA split-K
attention, without replicating KV heads. It runs on both baseline and draft.
Native attention remains the path for Q>9 prefill and non-static caches.

CUDA tests compare RoPE and cache writes exactly against BF16 native operations,
check untouched cache prefixes and compare causal attention at prefix lengths
0,17,490 and Q=1,3,9. These kernel tests and both model smokes passed. Add
`--fast-attention` to V1 commands to reproduce V2. Numeric diagnostics read the
recorded backend flags, so they actually test the selected version.

## V3: low-bit draft screen and fresh-test gate

`quant_draft.py` builds separate group-128 symmetric W8/W4 draft weights. Original
BF16 target parameters remain intact. MoE quantization is dispatched only when
top-k is below the full target top-k; full verification and rescue keep BF16.
Dense frees its unused BF16 sparse copies after packing; the original full target
weights remain. Conversion workspace is bounded by row chunks and is outside D.

The first tensor-core dequantization prototype was slower than BF16. Its raw
microbenchmark is retained in `results/engineering_v3/dense_quant_micro.json`.
The next vector prototype is in `dense_quant_vector_micro.json`. The selected
group-reduction implementation scales each group sum instead of dequantizing
every multiply into BF16; it approximates FP32-dequantized groupwise products,
so its rounding is intentionally not identical to materialized BF16 weights.

The final dense micro screen (`dense_quant_group_micro.json`) measured sparse
FFN 0.185 ms native vs 0.104 ms W8; W4 was slower (0.366 ms) with much higher
output error (~0.208 relative L2). W4 fails the cheap-draft gate and is not used
for a full decode claim. MoE micro: full BF16 sparse top-4 0.065 ms vs W8 0.034 ms;
W4 0.085 ms also fails. This is not whole-model timing.

Dense W8 configuration is selected on the old runtime validation prompts only
(`dense_engineering_w8_validation`); rescue K=2 gives validation 1.085×. MoE W8
quantizes only layers 1–32, a preselected memory budget: duplicating all 48 layers
in INT8 alongside the full BF16 target would not fit the single 80GB card.
No quality-based layer search is performed for this memory limit.

`make_engineering_holdout.py` freezes 32 new test prompts, excluding source IDs
and normalized text from EVERY preceding local manifest; both model tokenizers
must give <=384 prompt tokens. Previous validation prompts are retained solely
for setup/diagnostics. Final tests use `--frozen-policy`, not a new search on the
fresh test. The sampling manifest records exactly which earlier manifests were
excluded. Runtime metadata records Git revision and whether the tree is dirty.

## Commands

Check GPU availability before choosing device indices. All output directories
for `runtime_followup.py` must be new.

```bash
CUDA_VISIBLE_DEVICES=3 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest test_probe test_runtime test_kernels -v
CUDA_VISIBLE_DEVICES=3 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python bench_experts.py --out results/reproduction/expert_micro.json
CUDA_VISIBLE_DEVICES=4 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python runtime_followup.py --model /data1/hf_models/Qwen3-30B-A3B-Instruct-2507 --previous results/moe_main --experts local_fused --fused-norms --dataset results/moe_runtime_main/dataset.json --out results/moe_engineering_reproduction
CUDA_VISIBLE_DEVICES=3 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python runtime_followup.py --model /data1/hf_models/Qwen3-8B --previous results/dense_main --fused-norms --dataset results/dense_runtime_main/dataset.json --out results/dense_engineering_reproduction
```
