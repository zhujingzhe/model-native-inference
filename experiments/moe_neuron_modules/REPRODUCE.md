# Reproduction

No package installation, API keys, model downloads or original-weight edits.
Use the existing environment, run from this directory. Check the desired GPU
is still free before launching. Never terminate somebody else's job.

```bash
cd /data1/workspace/jingzhe/LLM/LLM-Inference/experiments/moe_neuron_modules
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest -v test_probe
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u probe.py --out results/pilot_v1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python analyze.py results/pilot_v1
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u intervene.py results/pilot_v1
```

The collection command refuses to overwrite an existing result directory;
use a **new output directory name** when repeating this experiment and pass that
same path to analysis and intervention. Intervention refuses to overwrite its
JSONL. CPU analysis regenerates only derived analysis/selection artifacts from
the fixed discovery subset. Don't use a modified selection with old intervention
outputs and call that a matched experiment.

Raw inputs and outputs: `results/pilot_v1/outputs.jsonl`.
Selected expert IDs/weights (all layers) and selected-expert activations (layers
24, 32, 40): `features.npz`. Axis order is observation, selected layer, top-k slot,
neuron. The expert ID for each slot comes from `expert_ids[observation, layer]`.
Never interpret absent experts as observed zeros.

`neuron_clusters.json` contains discovery-only membership and discovery row
indices; `frozen_intervention_selection.json` contains the exact channels and
control selections; `interventions.jsonl` contains all local perturbation outputs.
`analysis.json`, `intervention_summary.json` and `probe_scores.npz` are derived
statistics. `paired_similarities.json` preserves individual controlled pairs.

Two initial smoke checks compare native and recorded logits exactly and repeat
the native forward after KV crop. Each intervention sample also checks no-op
equality and baseline-token agreement with the observation run. These are local
instrumentation checks, not a proof about every possible input.

Source review assets can be re-downloaded without executing them:

```bash
git clone --depth 1 https://github.com/JarvisPei/CMoE.git upstream/CMoE
git clone --depth 1 https://github.com/jerryy33/MoE_analysis.git upstream/MoE_analysis
curl -L --fail https://arxiv.org/html/2605.08575v1 -o upstream/intra_expert_2605.08575v1.html
/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python extract_listing.py
```

The Git commands are for fresh directories; the exact inspected commits are
recorded in SOURCE_REVIEW.md. The third source is a paper listing, not a verified
installable repository. Its extracted text is intentionally not a Python module.

Timing: run summaries record one-GPU job wall time including model loading.
Instrumentation, CPU copies, and serialization are included. **No speedup can
be computed from these numbers.** Collection reserves 1.5 GPU-hours and the
intervention step reserves 0.5 GPU-hour. The first collection process loaded an
earlier 2-hour safety cap; the cap was tightened during collection, without
changing any data, feature, model or sampling logic.
