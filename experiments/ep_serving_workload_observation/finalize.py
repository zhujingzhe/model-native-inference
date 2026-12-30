"""Archive this bounded observation after all owned sessions have ended."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sessions = []
    for path in sorted((root / "results").glob("run_*/meta.json")):
        meta = json.loads(path.read_text())
        if "ended_unix" not in meta:
            raise RuntimeError(f"Session has not ended: {path}")
        budget = json.loads((path.parent / "budget.json").read_text())
        sessions.append({"directory": str(path.parent), "variant": meta["variant"],
                         "status": meta["status"], "stop_reason": meta.get("stop_reason"),
                         "setup_seconds": meta.get("setup_seconds"),
                         "elapsed_seconds": budget["elapsed_seconds"],
                         "reserved_gpu_hours": budget["reserved_gpu_hours"],
                         "cleanup_return_codes": meta["cleanup_return_codes"]})
    total = sum(row["reserved_gpu_hours"] for row in sessions)
    if total > 2:
        raise RuntimeError(f"Budget exceeded: {total} GPU hours; do not silently approve")
    args.out.mkdir(parents=True, exist_ok=False)
    snapshot = args.out / "code_snapshot"
    snapshot.mkdir()
    hashes = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix in (".py", ".md"):
            shutil.copy2(path, snapshot / path.name)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "vllm", "transformers", "triton", "numpy", "aiohttp", "flashinfer-python")}
    result = {"scope": "EP service workload observation; not official MoE-CAP/MLPerf scores",
              "client_calendar_date": "2026-10-24", "sessions": sessions,
              "gpu_hour_cap": 2, "reserved_gpu_hours": total,
              "budget_includes_failures_setup_compile_client_cleanup": True,
              "python": platform.python_version(), "packages": versions,
              "cuda_toolkit": subprocess.check_output(
                  ["/usr/local/cuda-13.0/bin/nvcc", "--version"], text=True),
              "gpu_final_snapshot": subprocess.check_output([
                  "nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.used,utilization.gpu",
                  "--format=csv,noheader,nounits"], text=True),
              "gpu_topology": subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True),
              "snapshot_sha256": hashes,
              "status_note": "Read each session and report for actual coverage; cleanup codes are recorded, not a correctness or speedup proof."}
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"sessions": len(sessions), "reserved_gpu_hours": total}, indent=2))


if __name__ == "__main__":
    main()
