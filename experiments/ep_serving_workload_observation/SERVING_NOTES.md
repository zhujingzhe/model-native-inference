# Real EP serving session interface

This wrapper starts the existing local vLLM environment and BF16 Qwen3-30B-A3B-Instruct-2507. It does not install packages or alter kernels. Configuration is DP2 + TP1 + EP2, native allgather/reduce-scatter communication, 32K model limit, 2,048 batched tokens, 32 sequences, memory utilization 0.75, chunked prefill and prefix caching enabled. Default compilation/CUDA Graph behavior is retained in every variant; no eager fallback is silently applied.

## Invocation

```bash
python serve_session.py \
  --gpus 3,7 --variant static \
  --out /absolute/new/results/run_001 \
  --seconds 1800 \
  --client-script /absolute/workload_client.py \
  --client-args '["--workload", "/absolute/workload.jsonl"]'
```

The exact client invocation is:

```text
<existing-venv>/bin/python -u <client-script> \
  --base-url http://127.0.0.1:<free-port> \
  --variant <static|eplb|routes|profile> \
  --out <run-directory>/client \
  <extra JSON-list arguments>
```

The client must support these three managed arguments. `base-url` has no `/v1` suffix; endpoints are appended by the client. The client creates its own `--out` directory. Extra arguments cannot override these three managed values. The client runs with an empty `CUDA_VISIBLE_DEVICES`; the serving processes alone own the selected cards. The working directory for both is the run directory, so input paths should be absolute.

## Variants and evidence boundaries

- `static`: linear expert placement, no EPLB, no diagnostic flags.
- `eplb`: native synchronous EPLB, `window_size=32`, `step_interval=64`, `num_redundant_experts=16`, `use_async=false`, `communicator=torch_nccl`, balancedness logging off. This is a preselected adaptation configuration, **not a claim of optimal EPLB tuning**. 128 logical + 16 redundant = 144 physical experts, 72 per EP rank. Synchronous NCCL avoids this environment's default asynchronous Gloo/CPU-staging fallback when NIXL is absent, but is not equivalent to an optimized asynchronous migration implementation. The installed configuration validator permits this combination; startup/runtime success remains to be measured. The upstream source warns about NCCL batched-P2P hangs under high load; timeouts remain evidence, not an automatic reason to change parameters.
- `routes`: static EP plus native routed-experts capture. The client should use nonstreaming requests and decode the returned `.npy` base64. IDs are logical IDs captured **before** EPLB remapping. Capture/D2H/CPU-storage costs mean this is a diagnostic run, not formal serving performance.
- `profile`: static EP plus iteration details and native Torch profiler. Stack collection is off, shape recording/detailed execute annotations are on, frontend profiling is ignored, and the GPU-worker collection cap is 20 iterations. The client controls `/start_profile` and `/stop_profile`; the wrapper does not start collection prematurely. Graph-mode GPU kernels remain observable, but graph replay does not supply eager per-layer NVTX ranges. This run is diagnostic, not a replacement for uninstrumented timings.

Native EPLB field validity was read in installed `vllm/config/parallel.py:EPLBConfig`; BF16 MoE support is exposed by `unquantized_fused_moe_method.py:supports_eplb`. No service or CUDA job was run to validate compatibility while preparing this wrapper.

## Guard, outputs and budget

The run directory must not exist. The wrapper resolves exactly two physical GPU indices, requiring <=32 MiB used, <=5% utilization, and no compute processes before launch. It polls compute-process ownership every two seconds; any external process on those cards aborts **only the server/client process groups created by this session**. It never signals the external PID. Missing NVIDIA diagnostics fail closed. GPU indices cannot be dynamically replaced.

The total `--seconds` cap is 1–1,800 seconds and starts before GPU readiness checks and model loading. Cleanup has up to 10 seconds of graceful termination plus a final kill/reap; that small overrun is included in accounting. `SIGINT`/`SIGTERM` also clean up own groups. Repeated external termination signals cannot interrupt that cleanup. A free localhost port is selected immediately before launch; if another process wins the port race, startup failure is retained.

Outputs:

- `meta.json`: selected GPUs/UUIDs, command lines, base URL, model/configuration, setup time, process IDs, completion/failure reason, whole elapsed time and budget.
- `server.log`, `client.log`: unmodified subprocess stdout/stderr. `client.log` exists only after readiness.
- `budget.json`: conservative `2 * entire elapsed seconds / 3600` GPU-hours, including setup, readiness, client, failure and cleanup. An initial busy-GPU refusal is also recorded, conservatively; it does not imply CUDA work occurred.
- `traces/`: native profiler output when that variant actually runs.
- `client/`: client-owned request records and analysis inputs.

No existing run is overwritten, including a previous failed run. `completed` means the service became healthy and the client exited 0; it is **not** by itself a claim of sufficient request count, correct routing coverage, performance gain or causal attribution.

CPU-only tests:

```bash
python -m unittest test_serve_session.py
```
