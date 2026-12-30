# Does neuron selection itself help? — 2026-09-29

This experiment isolates neuron selection from common runtime/quantization gains.
User requested exploration of useful neuron importance, not just more generic
engineering speedups. No checkpoint changes, dependency upgrades or framework
integration. Full target remains BF16; draft FFN and head use the already tested
W8 kernels, K=2, full width in last6 layers. Dense main on GPU3, calibration GPU4;
GPU0 untouched. Old MoE/Dense counterfactuals may be reanalyzed CPU-only.

## Question and controls

The old mask ranks averages of original contiguous256-neuron blocks. Static
arbitrary neuron selection can instead gather gate/up rows and matching down
columns OFFLINE, then run ordinary smaller contiguous matrices; original IDs
need not be consecutive. Packed width still obeys group128 quantization.

Train24/validation16 prompts are sampled with existing fresh_selection_data,
excluding all preceding local results manifests by source ID and normalized
text. Calibration uses up to8 native teacher positions per train prompt only.
Collect absolute activation, activation times down-column norm, RMS contribution
proxy and absolute activation times gradient of full-target top1/top2 margin.
The last is first-order decision sensitivity, NOT semantic causality or answer
correctness. Do not compute decision gradients online or read future layers at
deployment. Frozen model weights are not trained.

At 75% of first30 FFN width and100% last6, compare old incumbent block mask,
new block activation mask, channel activation/weighted/RMS/gradient masks, and
three seeded random-channel controls. Add predeclared62.5% activation/gradient
masks as cost/acceptance tradeoffs, not equal-cost comparisons. All drafts use
the same W8 head, so head quantization cannot explain differences.

Scout11 configurations on8 validation prompts,1 repeat. Retest top2 plus
incumbent and channel-activation75 on all16 validation prompts,3 repeats. Freeze
the maximum validation speedup plan before drawing fresh test32 (8/domain).
Test target baseline/current incumbent/chosen in rotated order,3 repeats, fixed
64-token D. Show acceptance, actual runtime, all negative controls and output
differences. Bootstrap prompts, not repeated timings.

Before opening the fresh test, additionally declare matched-width test controls:
block activation, individual-channel activation, and individual-channel weighted
masks, all from the SAME training calibration scores and the chosen width. Their
formulas are fixed now; they are not test-selected. Capture unique masks only;
if a control equals the chosen/incumbent mask, alias its outputs and explicitly
record that this is not an independent run. This distinguishes more calibration
data, finer selection granularity, stronger scoring, and narrower width.
Primary held-out comparison is chosen vs incumbent. Matched-control intervals
are exploratory, unadjusted for multiple comparisons; do not present tiny
secondary differences as a confirmed new importance mechanism.

No positive neuron-method claim unless an actual selected-mask change improves
held-out behavior against the strong incumbent. Gradient attribution must also
beat simple activation/weighted controls before claiming added gradient value.
If best static policy remains incumbent, keep it; do not manufacture an online
controller from the offline oracle. Historical six-rescue oracle is an optimistic
diagnostic in an OLD action space, not deployment speed or test generalization.

## Scope limits

No new EOS protocol here: last round already showed120-token cap insufficient
for complete answer-quality evaluation. This is a decision-agreement/compression
experiment, not an answer-quality improvement claim. BF16 serial/batched paths
may differ; preserve mismatches. No strict-lossless, vLLM or multi-request claim.
If a gate shows gradient plumbing/candidates are not viable, retain the negative
result and stop instead of broadening into a new model-training project.
