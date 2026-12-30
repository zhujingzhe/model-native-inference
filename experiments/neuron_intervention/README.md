# Frozen dense/MoE neuron intervention pilot

This is a **quality/causal perturbation pilot**, not a speed benchmark. The original
models and `../llm-modules` are untouched. No model weights are trained or edited.

## Follow-up V3

The matched-active-budget follow-up is complete. See `CAUSAL_PROTOCOL.md` for the
pre-test design and `CAUSAL_REPORT.md` for the negative result: gradient-nominated,
finite-intervention-selected groups did not outperform random or activation-based
controls on 512 held-out examples per model. V3 changes the task generator and
layer/budget, so its absolute scores should not be compared directly with V2.
Code: `causal_followup.py`, `analyze_causal.py`; artifacts: `results/*_v3/`.

## Local non-dense models checked

These are confirmed from local `config.json`, not inferred solely from filenames:

| Directory under `/data1/hf_models/` | HF model type | Routed experts / selected per token | Extra note |
|---|---|---:|---|
| Qwen3-30B-A3B-Instruct-2507 | qwen3_moe | 128 / 8 | Selected; 48 layers, 768 channels/expert |
| Qwen1.5-MoE-A2.7B | qwen2_moe | 60 / 4 | Also has a shared expert |
| DeepSeek-Coder-V2-Lite-Instruct | deepseek_v2 | 64 / 6 | 2 shared experts; custom local modeling code |
| Moonlight-16B-A3B-Instruct | deepseek_v3 | 64 / 6 | 2 shared experts; custom local modeling code |

All weights must fit, not just the active-parameter count. The selected MoE runs
alone on an 80-GB A800 in BF16; the dense model runs on a separate A800. Native
MoE is not the same as dynamically skipping dense neurons, and this experiment
does not turn a dense checkpoint into an MoE.

## Predeclared protocol (2026-09-26)

- Models: local Qwen3-8B (dense) and Qwen3-30B-A3B-Instruct-2507 (native MoE).
  Compare each model against itself; differences between the two cannot establish
  a causal advantage of either architecture.
- Tasks: synthetic variable tracking and multi-step arithmetic modulo 10, English
  and Chinese, 1/2/4/8 operations. Objective answer is a single digit. Non-thinking
  chat mode with the fixed assistant prefix `Final answer: `,
  **unconstrained full-vocabulary greedy next token**, no forced digit
  vocabulary. Report digit compliance and digit-restricted accuracy separately.
  This is not a long-chain-of-thought or open-ended generation benchmark.
- Splits: 96 discovery / 64 calibration / 64 validation / 128 held-out test.
  Generated programs never overlap; prompt wrappers also differ by split.
  Current production data seed is 20261017, separate from the initial plumbing
  smoke (20260926) and the superseded format-sensitive pilot (20260927).
  Signed last-position neuron activations are retained; neighborhood
  discovery uses their absolute values.
  The smoke run used 4/8/12 operations and showed a floor/format-compliance risk;
  easy cases were added before production data and policy selection.
- Protocol amendment: the v1 dense run in `results/dense` returned non-digit first
  tokens for all calibration and test items under those prompt wrappers. It is a
  format-compliance failure, NOT a valid reasoning-quality intervention result.
  The v1 MoE run in `results/moe` was stopped before policy selection. Both records
  are retained. V2 fixes a common answer continuation prefix, checks it on separate
  development examples, and uses fresh independently seeded splits. No intervention
  gains, layers, or group sizes were tuned using v1 test outcomes.
- Observe all decoder-layer residual outputs using final RMSNorm + LM head.
  Final-layer candidate must match the native final head. Preserve per-example
  token trajectories, not sentence-averaged activations.
- At 1/2, 2/3, 5/6 depth, record actual gated MLP intermediate neurons (MoE:
  router-weighted and indexed by expert and channel). Four fixed-size co-activation
  neighborhoods from high-variance neurons; neighborhoods can overlap and are
  **not presumed semantic or causal modules**.
- Dense groups contain 128 channels; MoE groups contain 2048 expert-channel pairs
  (128 experts, 8 selected; roughly 128 active under uniform routing, but measure
  the actual count). This is not a matched-budget dense-vs-MoE comparison.
- Search 3 layers × 4 groups × gains {0.75, 1.25} on validation. Accuracy is primary;
  mean correct-answer log probability breaks ties. Select one fixed intervention.
- Calibrate ridge benefit predictors on a separate split using actual intervention
  changes in answer log probability. One gate uses current digit confidence,
  candidate identity, residual RMS; the other adds selected-neuron statistics.
  Gate threshold is chosen on validation. Never access future layers or ground
  truth when computing an online gate. Pilot evaluation reuses counterfactual
  predictions; **gate runtime is not measured**.
- Controls at the selected layer: 3 random groups (matching channel count AND MoE
  expert-wise counts), top mean-absolute-activation channels, generic representation
  steering along discovery correct-minus-incorrect mean residual. Each control's
  gain is tuned on validation; discovery groups search more candidates, a remaining
  selection-budget limitation. Do not select the best random seed on test.
- Intervene at the **last prompt position only**. Last-position lower layers and
  earlier-position KV are unchanged and reused. Each no-op suffix replay must have
  exactly identical logits to the ordinary forward. Intervention changes MLP
  intermediate amplitudes before down projection, not arbitrary hidden coordinates.
- Freeze all policy choices before test. Report repairs, regressions, accuracy,
  paired bootstrap intervals, exact McNemar p-values, task/language breakdowns.
  This small pilot is exploratory, not a confirmed capability improvement.

No activation-patching donor experiment, supervised weight fine-tuning, LoRA/ReFT
training comparison, benchmark-wide evaluation, or deployable sparse kernel is
claimed in this first round. They become follow-ups only if evidence warrants them.
The synthetic dataset is newly generated, not two independent public datasets.

## Run

Existing environment, no new dependencies:

```bash
cd /data1/workspace/jingzhe/LLM/LLM-Inference/experiments/neuron_intervention
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest -v test_pilot.py
CUDA_VISIBLE_DEVICES=0 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u pilot.py --model /data1/hf_models/Qwen3-8B --out results/dense_v2
CUDA_VISIBLE_DEVICES=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u pilot.py --model /data1/hf_models/Qwen3-30B-A3B-Instruct-2507 --out results/moe_v2
```

Use `--smoke` for four examples per split. Runs write their datasets, environment,
discovery activation arrays, every candidate policy, validation records, frozen
policy, and per-example test results. Completed output directories cannot be
overwritten. Elapsed run time includes observation and experiments and must never
be reported as an inference speedup.

After completion, run `python analyze.py results/dense_v2 results/moe_v2` to export
the task/difficulty/format breakdowns, repair/regression examples, and selected
neuron coordinates. `selected_neurons.csv` uses 1-based layers and 0-based expert
and channel indices. These are **candidate neurons**, not individually proven
important neurons: the causal intervention tests each group jointly.
