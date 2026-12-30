"""Bound a real local vLLM DP2+EP2 serving observation; never touch other jobs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


ROOT = Path("/data1/workspace/jingzhe/LLM")
VENV = ROOT / "LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030"
MODEL = Path("/data1/hf_models/Qwen3-30B-A3B-Instruct-2507")
EPLB_CONFIG = {
    "window_size": 32, "step_interval": 64, "num_redundant_experts": 16,
    "use_async": False, "communicator": "torch_nccl", "log_balancedness": False,
}


class SessionStopped(RuntimeError):
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="Exactly two physical GPU indices")
    parser.add_argument("--variant", choices=("static", "eplb", "routes", "profile"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New, non-existing run directory")
    parser.add_argument("--seconds", type=int, default=1800, help="Whole-session cap, including setup and client")
    parser.add_argument("--client-script", type=Path, required=True)
    parser.add_argument("--client-args", default="[]", help="JSON list of extra string client arguments")
    args = parser.parse_args(argv)
    args.gpu_indices = [item.strip() for item in args.gpus.split(",")]
    if len(args.gpu_indices) != 2 or len(set(args.gpu_indices)) != 2 or not all(item.isdigit() for item in args.gpu_indices):
        parser.error("--gpus must name exactly two distinct numeric GPU indices")
    args.gpus = ",".join(args.gpu_indices)
    if not 1 <= args.seconds <= 1800:
        parser.error("--seconds must be between 1 and 1800")
    try:
        args.extra_client_args = json.loads(args.client_args)
    except json.JSONDecodeError as exc:
        parser.error(f"--client-args is not valid JSON: {exc}")
    if not isinstance(args.extra_client_args, list) or not all(isinstance(item, str) for item in args.extra_client_args):
        parser.error("--client-args must be a JSON list of strings")
    if any(item.split("=", 1)[0] in ("--base-url", "--variant", "--out") for item in args.extra_client_args):
        parser.error("--base-url, --variant and --out are managed by the session")
    args.out = args.out.resolve()
    args.client_script = args.client_script.resolve()
    return args


def smi_query(fields, kind="gpu"):
    result = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True, timeout=10,
    )
    return [[item.strip() for item in row.split(",")] for row in result.stdout.splitlines() if row.strip()]


def compute_processes():
    rows = smi_query("gpu_uuid,pid", "compute-apps")
    return [(uuid, int(pid)) for uuid, pid in rows if pid.isdigit()]


def idle_gpu_uuids(indices):
    selected = {}
    snapshot = []
    for row in smi_query("index,uuid,memory.used,utilization.gpu"):
        index, uuid, memory, utilization = row
        if index not in indices:
            continue
        snapshot.append(row)
        if float(memory) > 32 or float(utilization) > 5:
            raise SessionStopped(f"GPU {index} is not idle: {row}")
        selected[uuid] = index
    if len(selected) != 2:
        raise SessionStopped(f"Could not resolve both selected GPUs: {indices}")
    busy = [(selected[uuid], pid) for uuid, pid in compute_processes() if uuid in selected]
    if busy:
        raise SessionStopped(f"Selected GPUs have external compute processes: {busy}")
    return selected, snapshot


def external_processes(uuid_to_index, owned_groups):
    conflicts = []
    for uuid, pid in compute_processes():
        if uuid not in uuid_to_index:
            continue
        try:
            process_group = os.getpgid(pid)
        except ProcessLookupError:
            continue
        if process_group not in owned_groups:
            conflicts.append({"gpu": uuid_to_index[uuid], "pid": pid, "process_group": process_group})
    return conflicts


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return handle.getsockname()[1]


def server_command(variant, out, port):
    command = [
        str(VENV / "bin/python"), "-m", "vllm.entrypoints.cli.main", "serve", str(MODEL),
        "--served-model-name", "qwen3-ep", "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--tensor-parallel-size", "1",
        "--data-parallel-size", "2", "--data-parallel-size-local", "2",
        "--enable-expert-parallel", "--all2all-backend", "allgather_reducescatter",
        "--enable-ep-weight-filter", "--max-model-len", "32768",
        "--max-num-batched-tokens", "2048", "--max-num-seqs", "32",
        "--gpu-memory-utilization", "0.75", "--enable-chunked-prefill", "--enable-prefix-caching",
    ]
    if variant == "eplb":
        command += ["--enable-eplb", "--eplb-config", json.dumps(EPLB_CONFIG)]
    elif variant == "routes":
        command += ["--enable-return-routed-experts"]
    elif variant == "profile":
        configuration = {
            "profiler": "torch", "torch_profiler_dir": str(out / "traces"),
            "torch_profiler_with_stack": False, "torch_profiler_record_shapes": True,
            "detailed_trace_annotation": True, "ignore_frontend": True, "max_iterations": 20,
        }
        command += ["--enable-logging-iteration-details", "--profiler-config", json.dumps(configuration)]
    return command


def client_command(args, base_url):
    return [
        str(VENV / "bin/python"), "-u", str(args.client_script),
        "--base-url", base_url, "--variant", args.variant, "--out", str(args.out / "client"),
        *args.extra_client_args,
    ]


def health_ready(base_url):
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=0.5) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return False


def stop_own_groups(processes):
    """Only groups explicitly created by this session, never external GPU PIDs."""
    for process in reversed(processes):
        if process.pid <= 1 or process.pid == os.getpgrp():
            raise RuntimeError("Refusing an unsafe process-group target")
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    for process in reversed(processes):
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # A server leader can exit before its worker descendants. Kill its own
    # group even after poll() says exited, so abandoned workers are not leaked.
    for process in reversed(processes):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def run_session(args):
    # This mkdir is deliberately exclusive. Re-running never overwrites evidence.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.mkdir()
    started_wall = time.time()
    started_clock = time.monotonic()
    state = {
        "started_unix": started_wall, "variant": args.variant,
        "gpus": args.gpu_indices, "max_seconds": args.seconds,
        "model": str(MODEL), "python": str(VENV / "bin/python"),
        "status": "starting", "timing_includes_setup_client_cleanup": True,
        "eplb_config": EPLB_CONFIG if args.variant == "eplb" else None,
        "diagnostic_only": args.variant in ("routes", "profile"),
    }
    meta = args.out / "meta.json"
    budget = args.out / "budget.json"
    children = []
    log_handles = []

    def save_meta():
        meta.write_text(json.dumps(state, indent=2) + "\n")

    def on_signal(number, frame):
        raise SessionStopped(f"session received {signal.Signals(number).name}")

    prior_handlers = {number: signal.signal(number, on_signal) for number in (signal.SIGTERM, signal.SIGINT)}
    save_meta()
    exit_code = 1
    try:
        if not args.client_script.is_file():
            raise FileNotFoundError(f"Client script not found: {args.client_script}")
        if not (VENV / "bin/python").is_file() or not MODEL.is_dir():
            raise FileNotFoundError("Existing inference environment or local model not found")
        uuids, snapshot = idle_gpu_uuids(args.gpu_indices)
        state.update(gpu_uuids=uuids, initial_gpu_snapshot=snapshot)
        port = free_port()
        base_url = f"http://127.0.0.1:{port}"
        command = server_command(args.variant, args.out, port)
        state.update(base_url=base_url, server_command=command)
        save_meta()
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus,
                           PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4",
                           TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                           VLLM_SERVER_DEV_MODE="1")
        # Absolute Python alone does not expose this existing venv's ninja to
        # FlashInfer subprocesses. No package installation or kernel fallback.
        environment["PATH"] = str(VENV / "bin") + ":/usr/local/cuda-13.0/bin:" + os.environ.get("PATH", "")
        environment["CUDA_HOME"] = "/usr/local/cuda-13.0"
        environment["CUDA_PATH"] = "/usr/local/cuda-13.0"
        state["session_environment"] = {key: environment[key] for key in (
            "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUDA_PATH", "PATH", "OMP_NUM_THREADS", "VLLM_SERVER_DEV_MODE",
            "HF_HUB_OFFLINE", "TOKENIZERS_PARALLELISM")}
        save_meta()
        # Do not inherit CUDA launch blocking from an unrelated diagnostic job.
        # Reject it rather than silently changing timing semantics.
        if environment.get("CUDA_LAUNCH_BLOCKING", "0") not in ("", "0"):
            raise SessionStopped("CUDA_LAUNCH_BLOCKING is set; unset it before a serving timing session")
        server_log = (args.out / "server.log").open("x")
        log_handles.append(server_log)
        server = subprocess.Popen(command, env=environment, cwd=args.out,
                                  stdout=server_log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        children.append(server)
        state.update(server_pid=server.pid, status="waiting_for_health")
        save_meta()
        next_gpu_check = 0.0

        def check_running():
            nonlocal next_gpu_check
            now = time.monotonic()
            if now - started_clock >= args.seconds:
                raise SessionStopped("whole-session wall-clock budget reached")
            if now >= next_gpu_check:
                conflicts = external_processes(uuids, {process.pid for process in children})
                next_gpu_check = now + 2
                if conflicts:
                    state["external_gpu_conflicts"] = conflicts
                    raise SessionStopped("external GPU compute process detected; only own groups will stop")
            if server.poll() is not None:
                state["server_exit_code"] = server.returncode
                raise SessionStopped(f"vLLM server exited unexpectedly: {server.returncode}")

        while not health_ready(base_url):
            check_running()
            time.sleep(0.2)
        check_running()
        state.update(ready_unix=time.time(), setup_seconds=time.monotonic() - started_clock, status="client_running")
        client = client_command(args, base_url)
        state["client_command"] = client
        save_meta()
        client_log = (args.out / "client.log").open("x")
        log_handles.append(client_log)
        client_environment = dict(environment, CUDA_VISIBLE_DEVICES="")
        process = subprocess.Popen(client, env=client_environment, cwd=args.out,
                                   stdout=client_log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        children.append(process)
        state["client_pid"] = process.pid
        save_meta()
        while process.poll() is None:
            check_running()
            time.sleep(0.2)
        check_running()
        state["client_exit_code"] = process.returncode
        if process.returncode:
            raise SessionStopped(f"workload client failed: {process.returncode}")
        state["status"] = "completed"
        exit_code = 0
    except (Exception, KeyboardInterrupt) as exc:
        state.update(status="aborted", stop_reason=f"{type(exc).__name__}: {exc}")
    finally:
        # A second termination signal must not interrupt cleanup of our workers.
        for number in prior_handlers:
            signal.signal(number, signal.SIG_IGN)
        try:
            stop_own_groups(children)
        except Exception as exc:
            state.update(status="cleanup_failed", cleanup_error=f"{type(exc).__name__}: {exc}")
            exit_code = 1
        for handle in log_handles:
            handle.close()
        elapsed = time.monotonic() - started_clock
        state.update(ended_unix=time.time(), elapsed_seconds=elapsed,
                     reserved_gpu_hours=elapsed * 2 / 3600, session_exit_code=exit_code,
                     cleanup_return_codes={str(process.pid): process.returncode for process in children})
        save_meta()
        budget.write_text(json.dumps({
            "gpus": args.gpu_indices, "elapsed_seconds": elapsed,
            "reserved_gpu_hours": elapsed * 2 / 3600,
            "accounting": "conservative whole-session reservation; setup, readiness wait, client and cleanup included",
            "status": state["status"],
        }, indent=2) + "\n")
        for number, handler in prior_handlers.items():
            signal.signal(number, handler)
    print(json.dumps(state, indent=2), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_session(parse_args()))
