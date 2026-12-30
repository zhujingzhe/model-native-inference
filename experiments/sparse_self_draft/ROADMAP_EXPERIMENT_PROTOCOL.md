# Roadmap first experimental cycle — 2026-09-30

Contract: complete BF16 target verification, greedy only. G (strict agreement)
is an audit objective, not a passed claim. Until the R00 checks explain the
differences, this remains a numerically non-identical prototype, not an
intentionally approximate Q method or a proven lossless implementation.

Scope: R00 and R02 first. Do not implement all 32 directions. R03/R07 and the
MoE/framework branches are deferred until this bounded cycle is interpreted.
Use Qwen3-8B, the existing llm_infer environment, one idle A800 (physical GPU 1),
batch 1, 64 generated tokens, ignore EOS for D timing, 63 D intervals, K=2,
W8 group128 FFNs and head, existing common norm/attention optimizations.
Do not upgrade dependencies or alter the common inference kernels.

## R00

Reuse the **already observed** 13 divergent prompts from neuron_mask_fresh for
diagnosis only. Compare native and optimized full BF16 q1/q3, with compression
disabled; reproduce the existing activation-mask trajectory separately. For
each block compare serial and batch logits on identical input tokens and
identical committed KV, inspect the first argmax difference, layer hidden and
KV errors, and clear speculative slots to test stale-state dependence. Exercise
forced acceptance lengths 0/1/2, alternation, exact cache boundary, EOS and tail.
These finite checks cannot prove universal correctness or sampling equivalence.
If a state/mask bug appears, stop R02 and repair/rebaseline first.

PyTorch documents that batched and sliced math can differ numerically:
https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html . This is a
hypothesis to test, not permission to dismiss unexplained output changes.

## R02

Freeze the existing 24-prompt/192-position activation calibration from
results/neuron_calibration/scores.pt. No new calibration or gradient scoring.
Baseline: first 30 layers 9216 channels, final six layers 12288, all draft FFNs
W8 as in neuron_mask_explore.install_channels. Within each layer use the same
activation ordering. Do not use old test prompts to choose a new mask.

Freeze 32 validation prompts new to the P prototype (8/domain), excluding source
IDs and normalized text in every existing P dataset manifest. Use the first 2/domain (8 total)
for marginal screening. This is validation screening, not a fresh test result.
Cross-branch audit (during marginal screening, before candidate selection): all
32 occur in the older V branch's validation manifests. Therefore these are NOT
globally unseen prompts. No historical V test prompt was promoted to a new test.
Any final holdout must additionally exclude V manifests; the source manifest's
test pool alone is insufficient evidence of a genuinely new final test.
Five groups are layers 0–5, 6–11, 12–17, 18–23, 24–29 (zero based). Change one
group at a time to 7680 or 10752 channels. Measure actual warmed draft GPU cost,
q1/q3 verifier cost, closed-loop D, a1, conditional a2, commits/round and memory.

After the marginal table, freeze at most five additional nonuniform candidates:
up to three pairs of one widened and one narrowed group predicted by marginal
acceptance/time; one fixed-seed random same-channel-budget assignment; one
global activation-mass allocation with equal total channels. Keep uniform75,
uniform62.5, uniform87.5 (last six full), and all36-at75 as simple controls.
Actual time matching tolerance is 2% of uniform75 draft cost, not parameter
equality. A candidate outside tolerance cannot support the same-time claim.

Remeasure the best screening candidate plus controls on all 32 validation
prompts with three interleaved repetitions, and repeat the primary comparison
in a separate process. Primary comparison is the frozen marginal-selected
candidate against uniform75. Aggregate repetitions per prompt before stratified
paired bootstrap; report ratio of total times, not mean per-prompt ratios.

Expansion gate: >=2% D reduction vs uniform75 in both validation runs, bootstrap
CI above 1, and matched draft cost. Otherwise record a negative/inconclusive
result and stop this direction. Only if this passes, freeze policy before
sampling/evaluating 128 unseen test prompts (or explicitly report pool shortage).
Do not choose a new winner from those test results. Full task quality, sampling,
other models, new calibration distributions and serving performance are outside
this first fixed-length experiment.

FLAP already covers nonuniform structured pruning and bias compensation:
https://arxiv.org/abs/2312.11983 . This experiment tests acceptance-prefix value
per measured millisecond; it makes no new-method or novelty claim.

## Artifacts and reproducibility

Use fresh results/r00_audit_20260930 and results/r02_budget_20260930 directories.
Save source snapshots, command/environment/GPU metadata, data exclusions,
declared/frozen candidates, raw per-request tokens/times, separate profiles,
negative results and final reports. GPU 0 has a pre-existing vLLM process;
record it, and do not interfere with it. Sampling/packing/capture time and
multi-candidate peak memory are offline research costs, not serving costs.
