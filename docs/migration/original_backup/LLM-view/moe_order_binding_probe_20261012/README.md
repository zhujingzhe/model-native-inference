# MoE order / binding lexical-control pilot

Completed on 2026-10-12: 320 views, 160 exact token-multiset counterfactual pairs,
20 disjoint canonical program skeletons, one Qwen3 MoE, no model training.

Primary 80-view test: neuron readout 92.5%, clustered modules 80%, five random
partitions average 73.75%. Cluster-minus-random CI includes zero. Actual numeric
answers were only 8/80 correct: representation information is NOT demonstrated
causal utility or inference acceleration.

- [Report](REPORT.md)
- [Frozen protocol](PROTOCOL.md)
- [Bounded execution diagnostic and why it was added](DIAGNOSTIC_ADDENDUM.md)
- [Reproduction](REPRODUCE.md)
- [Evidence](results/run_v1/)

Previous code is reused read-only from `../moe_module_probe_20261012`; no prior
source, outputs, model weights or installed environment were changed.
