# Frozen lexical-control protocol — 2026-10-12

This follow-up tests whether the preceding MoE task signal survives removal of
operation-word frequency shortcuts. No LLM training, interventions, sparse
kernel, new literature survey, or change to previous experiment files is in
scope. Use one idle A800, physical GPU 2, maximum one GPU-hour including load.

## Task and exact controls

Each program has two registers and eight updates, four per register. Both
registers perform three additions and one multiplication, modulo 10. For one
register the order is AAAM; for the other it is MAAA. Reordering the **same
eight statements** exchanges those orders. The query selects either register.
The binary probe label is the queried register's AAAM versus MAAA order,
requiring both execution order and query binding (order bit XOR query bit).
The model itself is asked for the final numeric value, not for that label.

- Enumerate 70 interleavings of two four-update chains. Treat interleavings
  equivalent under register renaming as the same skeleton (35 canonical ones).
- Fixed seed 20261013, choose 20 distinct canonical skeletons: 10 discovery,
  10 test. Two numeric initializations per skeleton, both reorderings, both
  queried registers, English/plain and Chinese/record prompts: **320 views**.
- Discovery uses English views of first 10 skeletons (80 rows), primary test
  uses Chinese views of the other 10 (80 rows). The remaining 160 are descriptive
  transfer views, never fitting data. Train register names a/b; test x/y.
- All additions use positive one-digit constants. Multipliers in {3,7,9}.
  Select constants with `(sum(constants)*(multiplier-1)) % 10 == 2` and choose
  initial states analytically so final-answer histograms are exactly uniform
  and identical between the two probe classes in discovery and primary test.
  Thus reordering changes each answer by 2 modulo 10, and answer identity alone
  carries no class frequency signal in either split.
- For every fixed skeleton/initialization/query/language pair, assert exact
  equality of the **complete chat input token multiset** across reorderings,
  while the correct answer and label differ. All probes observe the common
  final assistant-prefix token (Answer: space). Statements have no line numbers.
- Persist arithmetic traces, code, prompts, input IDs, predictions, and an
  independent reference-interpreter check. No expected answer in prompts.

## Observations and frozen analysis

Use unchanged local Qwen3-30B-A3B-Instruct-2507 BF16, SDPA, eager experts, no
thinking. Reuse the prior Observer, with four new native/recorded exact-logit
smoke checks across both languages and bindings. Record selected expert IDs and
weights at all layers, actual pre-down SwiGLU neurons at layers 24/32/40.
No zero-imputation of neurons in unselected experts.

Report full-vocabulary greedy next-token correctness, numeric output validity,
gold log-probability and gold-versus-best-other margin. Score log-softmax in
FP64 to avoid collapsing near-certain answers to exactly zero; model remains
BF16. This is a one-answer-token mechanism experiment, not a speed benchmark.

Feature probes (all training-only fits, no tuning on held-out output):

1. Token count bag and gold-answer identity controls.
2. Full 48-layer routing: standardized cosine centroid, cosine 1-nearest
   neighbor, and RBF kernel ridge (bandwidth = discovery median nonzero squared
   distance; lambda 0.01, fixed). These probe fits do not train the LLM.
3. Adjacent-layer top-1 expert transition kernel centroid.
4. Conditional raw neurons and eight per-expert spherical k-means module means;
   expert eligibility requires >=4 discovery samples per class. Five seeded
   equal-size random partitions give dimension-matched module controls.
5. Eligible-expert-presence-only control. Also report same-covered-row routing,
   per-layer results, and always-selected expert examples without selecting
   new intervention sites based on test performance.

Primary comparison is module versus the **prespecified RBF routing** and versus
the average of the five fixed random partitions. All other readouts remain
descriptive, no best-test-method selection. If any chosen conditional readout
has missing coverage, report abstention and compare on identical covered rows.

Report accuracy and paired differences with 2,000 bootstraps clustered by the
20 canonical skeleton IDs (primary test has only 10 independent skeletons).
An exact binary-label group-swap null (2^10) may accompany primary accuracies;
it is a descriptive group-symmetry test, not a universal generalization bound.
Do not count tokens, paraphrases or two numeric initializations as independent
program structures. No test-based layer/mask/seed/width searches.

Matched similarity contrasts on held-out skeletons: same program across
English/Chinese wrappers versus same token bag with opposite execution order.
Use shared expert intersections and report coverage, not zero-filled arrays.

## Interpretation / stop

Even a positive result establishes representation/readout, not causal necessity
or acceleration. A chance result does not prove the model cannot represent
order: the fixed probe or strict shift may fail. Program correctness must be
reported alongside probe performance. This round deliberately does not retune
the old masks or run stronger ablations; those require this lexical control
first. Finish with raw evidence and a report, release the GPU, and do not
expand into training or kernel integration.
