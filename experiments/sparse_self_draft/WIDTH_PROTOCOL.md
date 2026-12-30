# Width/precision exploration — 2026-09-29

User authorized bounded experiments to seek actual net speedup. Keep full target
BF16 and the existing fused RMSNorm/RoPE/GQA/expert backend unchanged. A800 single
GPU per model, GPU 3 Dense, GPU 4 MoE; GPU 0 belongs to another task. No vLLM or
distributed execution claim. Do not upgrade dependencies or alter checkpoints.

## Dense

- Fixed K=2, W8 group128 draft, 256-channel packed blocks; target/verification
  always original BF16. Full BF16 rescue is a candidate property, not target
  weight modification.
- Sample 24 calibration prompts from original train pool and 16 validation
  prompts from original validation pool, excluding source IDs and normalized
  text in all preceding local `results/*/dataset.json` manifests. Cap prompt
  length 384, no truncation. Calibration generates up to 24 native tokens.
- Activation and activation-times-down-column-norm are selection proxies, NOT
  proof of causal neuron importance. No novel-importance claim from this run.
- Compare incumbent 75% mask + last6 full FFN, newly calibrated 75% activation /
  weighted masks, 62.5% / 50% weighted masks, removing or W8-widening rescue,
  early12 at50%, and later-layer-biased width. All configs declared before screen.
- Scout on 8 of the 16 validation prompts. Retest top2 plus incumbent over all
  16 prompts, 3 repeats; select highest paired net speedup. This is adaptive
  validation selection, not held-out generalization evidence.
- Freeze the complete indices/full-layer set. Only then sample a fresh 32-prompt
  four-domain test excluding every prior local manifest. Run ordinary baseline,
  incumbent speculation and chosen speculation in rotated order, 3 repeats.
- Fixed64 D excludes P/packing/capture/warmup, includes both GPU branches and
  acceptance/control/rollback. Report prompt-level stratified bootstrap and
  repeat stability. Common engineering changes never count as speculation gain.

## MoE

- Micro-gate on a real checkpoint layer: top4 full768, top8 half384 and top4
  width512. Static masks use a weight-norm proxy; no activation/causal claim.
- Check kernels against the same pruned BF16 reference; report separate error
  versus full top8. Full/rescue must bypass W8 even when draft topk==8.
- Advance only promising cost candidates to existing 8-prompt validation with
  2 repeats. This is screening evidence, not a fresh-test positive claim.
- Current memory-limited first32 W8 incumbent vs narrowed W8 non-rescue layers
  may change both width and layer quantization coverage; report that confound.

## EOS and quality limits

- Companion Dense test actually stops at EOS, capped at120 new tokens so every
  <=384-token prompt fits current512 cache. Check EOS per ordinary token or
  verified burst on CPU and include that synchronization in BOTH paths' D.
- This timing policy differs from fixed64 GPU-only baseline launches; report it
  separately. Actual D-token counts, capped/completed counts and output equality
  are required. A changed output length is not quality-equivalent acceleration.
- Existing prompts do not carry reference answers. Do not claim answer-quality
  improvement from acceptance, logit error, output agreement or speed alone.
- Local GSM8K source files do contain references. A post-freeze descriptive
  check may map source IDs back to these records, assert exact question match,
  and score only clearly extracted complete answers. Report capped counts and
  small-sample limitations; never use these answers for configuration selection.
- Strict losslessness remains unproven due to BF16 batch/serial numerics. Preserve
  and disclose mismatches rather than weakening checks or editing results.

## Gates

If no candidate beats incumbent on validation, retain incumbent and report the
negative result. A micro-kernel win alone is not end-to-end acceleration. Do not
add an online predictor or rewrite attention/scheduling in this experiment.

### Pre-test refinement, declared after initial scout

Initial scout favored preserving late FFN width but changing its BF16 to W8.
Before any fresh test, isolate this change using the OLD incumbent mask with
last6 full-width W8 (not the newly weighted mask). Independently, a real-weight
LM-head micro gate found ~0.70ms BF16 vs ~0.36ms W8 at q1. Add draft-only head W8
to the stage1 winner and the old-mask late-W8 ablation. Keep full target/head
and q3 verification BF16. Compare incumbent, stage1 winner and these declared
variants on the SAME16 validation prompts,3 repeats, then freeze again. This is
adaptive validation exploration; no validation CI is a generalization claim.
The existing width experiment still does not alter attention or scheduling.
