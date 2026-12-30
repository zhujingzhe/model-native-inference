# Runtime follow-up, 2026-09-29

Follow the negative sparse-draft experiment with a bounded implementation test.
Do not alter the previous raw outputs, target checkpoints or library installation.

1. Apply static KV and CUDA Graph to BOTH full autoregressive baseline and sparse
   drafting/verification. All attention and target FFNs remain full computation.
2. For MoE, screen installed eager/batched_mm/grouped_mm expert implementations
   on one fixed layer and token counts 1,5,9; check BF16 numerical differences.
   Only graph-capturable implementations qualify. Choose minimum 4*T1+T5.
   Use the chosen implementation for BOTH full baseline and speculative path.
   This changes numerical reduction order; no claim of bitwise identity to eager.
   MoE prefill is chunked into at most 16 tokens to bound gathered-weight memory;
   identical prefill is used by both paths and is outside the D timer.
3. Reuse the previous TRAIN-derived dense masks and frozen retention rates
   (dense .75, MoE .5). Compare no-rescue and the previously selected fixed rescue
   group. No new neural controller, fine-tuning, quantization or custom kernel.
4. Draft length K in {2,4,8}. Full verification evaluates K+1 input positions:
   previous output plus K drafts. Accept the matching prefix and a target
   correction, or all K drafts plus the target bonus token. Rewind logical KV
   length to the committed prefix; never retain approximate draft KV there.
5. One static cache is shared serially: drafting only modifies uncommitted slots;
   full verification overwrites these with exact target state. Causal masks hide
   uncommitted future slots after rejection. No prefix copying between rounds.
6. Fresh prompts exclude both earlier dense/MoE manifests by source ID and
   normalized prompt. Four sources as before. 2 validation + 8 test prompts per
   source, maximum 384 chat tokens, no truncation. Freeze configuration using
   validation D latency only, before test execution.
7. Fixed-length timing benchmark: 64 output tokens, ignore EOS in BOTH paths.
   D starts after the first full-model token (prefill); 63 token intervals.
   This measures decode speed, not complete answer quality. Report EOS occurrence
   and output equality. Small remaining tails use full single-token steps.
8. Time all launches, draft assembly, verification, accept/reject synchronization,
   logical KV rewind and output selection. Exclude load/packing/capture/warmup;
   record prefill separately. Baseline accumulates GPU outputs and synchronizes
   at the end, not once per token. Rotate paired timing order; 3 test rounds.
9. Compare full eager-static vs full graph outputs and latency on validation;
   validate forced rejection and repeated reset before production testing.
   Native sparse-D gain is only spec versus full target with SAME optimized
   backend. The speedup over old Python eager is an implementation effect, not
   evidence for speculative decoding. Also report exactly matching-prompt subset.
10. This is still not a vLLM/TP2 comparison. A result from these two models and
    short batch-one workloads does not establish framework-level SOTA or general
    lossless sampling. Preserve numerical mismatches and test uncertainty.

After test, run separate CUDA-event diagnostics on one validation prompt per
domain to split draft and verification time. Those instrumented timings are
not used in the reported speedup. If serial/batched outputs differ, replay the
forced-rejection validation trace, compare same-prefix logits, check that the
committed prefix remains unchanged, and clear all future KV slots before a
second identical verification to test for stale-cache dependence.

Smoke uses unused training-pool prompts, one per domain/split, 16 generated
tokens, K=2, one timing round; its prompts are disjoint from runtime selection/test.
No smoke result selects production hyperparameters or contributes to final test.
