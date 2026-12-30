# Frozen pilot protocol (before GPU observations)

Date: 2026-10-12. No model training, no sparse execution benchmark, no changes
to prior experiments. First use one idle A800 (physical GPU 2). Stop this
pilot at 2 GPU-hours; stop only our own process on resource conflict. The
instrumented eager run is not a speed measurement.

## Question

In an already-selected expert, do neuron activation patterns preserve task
information across operands, paraphrase, language and wrapper changes?
Routing frequency, neuron activation, and causal necessity are separate claims.

## Data, split and position

- Qwen3-30B-A3B-Instruct-2507, original local BF16 weights, SDPA attention,
  eager experts, no thinking. No quantization or training.
- 40 unique **unordered** operand pairs drawn without replacement from digits
  0–9 excluding equal operands; random order of each pair. The available pool
  has 45 pairs: first 20 discovery, next 20 held-out.
  Seed 20261012; all operations on the same pair remain in the same split.
- Four operations: sum mod 10, product mod 10, maximum, minimum. Four prompt
  variants: English/plain A, Chinese/plain A, English/record B, Chinese/record B.
  Total 40 × 4 × 4 = **640 observations**.
- Discovery fits use only first 20 pairs and A variants (160 observations).
  Main generalization test uses other 20 pairs and B variants (160). All other
  views are controlled descriptive comparisons, not independent replicates.
- All prompts request one digit, use the same assistant prefix `Answer: `,
  and are observed at its final token. Assert this token ID is identical.
  Only the next-token decision is scored; this is NOT full-answer evaluation.
- Raw prompts, input IDs, target digit, full-vocabulary greedy token and
  digit log probabilities are recorded. No expected answer appears in prompts.

## Observation and controls

- Top-8 expert IDs/weights at all 48 layers, at the common final prompt token.
- Actual SwiGLU activation `silu(gate) * up` **before down projection and
  router weighting** at layers 24, 32, 40 (one-based).
- Use the native expert arithmetic in a recording wrapper, not an approximate
  recomputation with different matrix shapes. Assert exact logits and KV replay
  agreement with native execution on two smoke prompts before collecting.
- Non-selected experts are **missing**, not zero-activation examples.
- Pair comparisons: same operands/operation across prompt variants versus
  same operands/variant across operations. Compare routing cosine, adjacent
  top-1 expert transitions, and neuron cosine restricted to experts shared by
  both observations. Report shared-expert coverage and answer-matched subset.
- Confidence intervals resample operand-pair groups (2,000 bootstrap draws),
  not individual neurons or paraphrases.

## Discovery and generalization

- Routing nearest-centroid operation probe, conditional neuron probe, and
  ordered-path probe, no LLM training. Chance is 25% on balanced four-way data.
- For conditional probes, expert eligibility requires at least four discovery
  observations **per operation**. Center/normalize within each expert. Only
  observed experts contribute, average their class scores; report coverage.
  Report routing and neuron probes on the same covered subset as well.
  Also preserve per-expert test accuracy and mark experts always present in
  discovery, as a descriptive check on route-presence confounding; no selection
  or intervention layer is changed based on those scores.
- Cluster **neurons within each eligible expert** by their centered absolute
  discovery activation trajectories using spherical k-means, k=8, seed fixed,
  25 iterations. This is a lightweight adaptation, NOT CMoE reproduction.
  Evaluate module-mean features using the same conditional probing rule.
- Before analysis, add a dimensionality-matched negative control: five seeded
  random neuron partitions, eight equal groups each. Compare their held-out
  task accuracy against the eight clustered module means on identical rows.
  This control was added during collection, before fitting or viewing probe
  results; no model run or mask search is added.
- Cross-template/language transfer is descriptive: two languages occur in
  discovery; do not claim language-unseen transfer or semantic causality.
- Stable associations can still encode operation words or predicted answers.
  Pairwise answer-matched results are only a partial control for this.

## Bounded intervention

At layer 32 only, freeze module/channel selection using discovery data before
held-out intervention. For each eligible expert/operation, choose the module
with highest operation-vs-other standardized activation contrast, then its top
16 channels by contrast. If that cluster has fewer than 16, fill using highest
contrast outside it and record this. Noneligible experts are not modified.

On first eight held-out operand pairs, all four operations and both B prompts
(64 rows), halve exactly 16 channels in each eligible active expert:
task-selected module; mismatched task (operation +1 mod4); global activation
magnitude selection; five seeded random selections. Same active expert/channel
budget in each row. Recompute the complete last-token forward with the same
prefix KV; no altered prefix and no weight mutation. Include a no-op replay.
Report correct-token log-probability change, greedy flips, repairs/new errors
and actual intervened counts. This is a local necessity test, not a speedup.

If no expert passes coverage, report insufficient evidence and skip intervention.
If smoke replay fails, stop and debug instrumentation, not model behavior.
No broad sweep of layers, widths, tasks, masks or gains after seeing results.
