# MoE module observation pilot — 2026-10-12

Scope: inspect CMoE, MoE_analysis (The Expert Strikes Back), and the released
intra-expert sparse execution code; run a bounded, training-free observational
pilot on the local Qwen3-30B-A3B-Instruct-2507. No original weights, old results,
or installed environments are modified. This is not a speed benchmark or a
full reproduction of the three papers. Protocol and source review accompany
the resulting measurements.

External repositories are downloaded into `upstream/` for inspection, not
installed or executed blindly. Results are written to new directories.

Completed pilot: 640 observations, 160 disjoint problem+template test views,
64 local interventions with eight matched methods (including five random
seeds). Task information is readable; task-selective causal importance and
inference acceleration are NOT established.

- [Results and interpretation](REPORT.md)
- [Detailed source review](SOURCE_REVIEW.md)
- [Frozen protocol](PROTOCOL.md)
- [Reproduction commands](REPRODUCE.md)
- [Raw and derived artifacts](results/pilot_v1/)
