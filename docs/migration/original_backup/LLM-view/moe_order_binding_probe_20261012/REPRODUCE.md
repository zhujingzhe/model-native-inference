# Reproduce the lexical-control experiment

Use the existing environment, no installation or model download. Prior files in
`../moe_module_probe_20261012` are imported read-only (Observer and numerical
clustering helpers); their results and code are not changed.

```bash
cd /data1/workspace/jingzhe/LLM/LLM-view/moe_order_binding_probe_20261012
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -m unittest -v test_control
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python collect.py --audit-only --out results/data_check
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u collect.py --out results/run_v1
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python analyze_control.py results/run_v1
```

Both data creation commands refuse to overwrite existing output directories;
use new names on a repeat. Recheck GPU availability; do not terminate other
users' processes. The run cap is one GPU-hour, not a claim about decode speed.

The bounded execution diagnostic was added during collection after low numeric
accuracy was observed; it is not an independent test or a replacement dataset:

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u diagnose_execution.py results/run_v1
```

See DIAGNOSTIC_ADDENDUM.md for why it was added and its fixed first-eight-view
scope. It refuses to overwrite an existing diagnostic output.

## Artifacts

- `dataset.json`: prompts, programs, initial values, execution traces, exact
  reference answers and grouping/split metadata.
- `data_audit.json`: all 160 opposite-label token-multiset equality checks,
  common last token, lengths, per-class answer histograms.
- `outputs.jsonl`: all input token IDs, original greedy output, numeric validity,
  FP64 gold log-probability and gold-versus-best-other margin. No rows dropped.
- `features.npz`: all-layer top-8 expert IDs/weights, and actual SwiGLU features
  at layers 24/32/40. Activation axes: row, selected layer, top-k slot, neuron.
  Expert identity comes from `expert_ids[row, full_layer_index, slot]`.
- `smoke.json`, `environment.json`, `run_summary.json`: instrumentation checks,
  configuration and job duration/memory.
- `analysis.json`, `probe_scores.npz`, `paired_similarities.json`,
  `neuron_clusters.json`: all fixed readouts, raw scores, paired comparisons and
  discovery-only cluster membership. Absent expert activations are never zero
  examples in the conditional neuron fits.
- `execution_diagnostic.json`: whole-prompt/cached/shorter-program checks,
  including exact prompts. Distinct from frozen primary results.

Analysis never trains the language model. Centroid/kernel fitting and k-means
are offline readouts fitted only on the discovery split. Binary chance is 50%;
the prior four-way arithmetic experiment had 25% chance and is not a numerical
apples-to-apples benchmark. Ten primary test skeletons, not 80 independent
programs, determine uncertainty.
