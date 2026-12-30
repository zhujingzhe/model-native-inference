# Target-agreement-critical sparse draft probe (2026-09-29)

Scope: execute the proposed finite dense/MoE experiment, not another answer-quality
intervention. Frozen local Qwen3-8B and Qwen3-30B-A3B-Instruct-2507; BF16 HF SDPA.
No original checkpoint or existing experiment is modified.

## Frozen design, before test

- Reuse the cached public-data manifest from mixed_predictor_20260923. Four
  datasets: GSM8K, MBPP, Dolly, Alpaca-ZH. Preserve its train/validation/test
  boundaries, deterministically sample 8/4/12 prompts per dataset, reject prompts
  longer than 512 chat-template tokens, no truncation. These prompts are held out
  within THIS experiment, not claimed never inspected in all earlier projects.
- Normal non-thinking chat generation, no forced answer prefix or gold answer.
  Greedy target generates up to 24 tokens, stopping at EOS. Four-token draft
  windows start at generated-token offsets 4, 12, 20 when enough tokens exist.
  Report skipped windows and early EOS; do not continue beyond EOS.
- Candidate draft keeps all attention/KV operations and 50% or 75% of FFN work.
  Dense: keep fixed 256-channel blocks, ranked by intermediate activation size
  on the first two TRAIN prompts per dataset. Prepack reduced matrices once.
  MoE: keep the highest-router-weight 4 or 6 of the original 8 routed experts;
  preserve their original weights (no renormalization).
- Six equal-depth groups. Each rescue action restores full FFNs in ONE group;
  hence every action has the same structural retained-work budget within a model
  and retention rate. Attention, norms and output head are never approximated.
  This is structured block/expert sparsity with group-level restoration, NOT
  individually identified causal neurons or a globally optimal sparse subnetwork.
- Every window starts from exact target prefix KV. Draft tokens build their own
  approximate KV for four steps; full target verifies the drafted block from a
  separate exact prefix cache. No approximate draft KV is committed to target.
  Branches share immutable prefix tensor views; cache append is out-of-place.
- Record base draft plus all six rescue counterfactuals. Exact greedy agreement
  prefix length is primary; first-step distribution overlap at temperature 1 is
  secondary, not a stochastic-generation correctness claim.
- Actual committed count in this no-bonus implementation is min(accepted+1, K).
  Both correct draft tokens and the first target correction count. Four accepted
  drafts commit four tokens, not five. Verification inputs are [last input, first
  K-1 drafts]. Check accepted prefix against native sequential target trajectory.
- Controls: uniform cycling, seeded random, static best group on TRAIN, lagged
  activation/router magnitude from the PREVIOUS verified target token, ridge
  controller using previous verified hidden state + lagged magnitude. No policy
  uses current target logits, current/future activations or held-out labels.
  Per-window oracle chooses among the same six actions with future outcomes;
  explicitly an offline reference, not deployable speedup.
- Fit ridge on TRAIN to predict committed tokens (not gold-answer accuracy).
  Select regularization and retention on VALIDATION; freeze before TEST. Test
  does not pick seeds, budgets or model parameters. Oracle has privileged labels.
- Time draft, block verification and sequential target four-step decode with
  synchronized wall time, no activation capture in timed paths (guarded hooks
  remain registered); rotate action order. Prefix
  construction/prefill is excluded. Independent windows give an iteration-cost
  estimate, NOT complete end-to-end vLLM D speedup. Include KV branch setup and
  generated-token selection. Controller/feature capture overhead is additional.
  Repeat isolated timing on a fixed validation subset before final conclusions.
- Report per-dataset, per-prompt paired bootstrap CIs, full vs sparse controls,
  saved computation vs actual time. GPU eager MoE has different expert-union
  costs on verification batches; measure rather than assume one target step.

## Decision gate

First establish whether offline best rescue materially improves acceptance and
whether actual iteration costs leave room for a cheap controller. If a learned
policy provides no held-out advantage or even the optimistic candidate oracle
cannot repay drafting/verification costs in this harness, report that negative
result and do not expand to vLLM/custom kernels in this round. This cannot rule
out other sparsity patterns, optimized backends, models or longer contexts.

Smoke runs only validate plumbing and are kept separate. Main artifacts include
the selected prompt manifest, environment and masks, all counterfactual records,
frozen selection, statistical report and tests. No headline inference speedup is
claimed from sparse percentage, oracle selection or these HF microbenchmarks.

Execution note: MoE prompts may be split across four independent one-GPU workers
to shorten experimental wall time. Every worker runs the unchanged single-GPU
experiment. TRAIN/VALIDATION shards must all complete and be merged to freeze the
policy before any TEST worker starts. This is experiment parallelism, not a
four-GPU inference speedup. Partial/interrupted smoke outputs are retained.
