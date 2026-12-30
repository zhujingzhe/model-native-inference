"""Open-loop, token-ID workload observation against an unchanged vLLM server."""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
import time

import aiohttp

ROOT = Path(__file__).resolve().parent
MODEL = "/data1/hf_models/Qwen3-30B-A3B-Instruct-2507"


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def content_requests(path, limit, tokenizer):
    result = []
    for row in read_jsonl(path)[:limit]:
        ids = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False,
        )
        if len(ids) != row["prompt_tokens"]:
            raise ValueError(f"Frozen prompt token count changed: {row['request_id']}")
        result.append({"source_id": row["request_id"], "prompt": ids,
                       "max_tokens": 512, "ignore_eos": False})
    return result


def trace_requests(path, limit, speed):
    rows = read_jsonl(path)[:limit]
    start = rows[0]["arrival_s"]
    return [{"source_id": row["source_id"], "prompt": row["prompt_token_ids"],
             "max_tokens": row["target_output_tokens"], "ignore_eos": True,
             "arrival_s": (row["arrival_s"] - start) / speed} for row in rows]


def payload(request, stream=True):
    result = {"model": "qwen3-ep", "prompt": request["prompt"],
              "temperature": 0, "max_tokens": request["max_tokens"],
              "ignore_eos": request["ignore_eos"], "stream": stream,
              "return_token_ids": True}
    if request["ignore_eos"]:
        result["min_tokens"] = request["max_tokens"]
    if stream:
        result["stream_options"] = {"include_usage": True}
    return result


def consume_event(event, elapsed, record):
    if event.get("usage") is not None:
        record["usage"] = event["usage"]
    if event.get("metrics") is not None:
        record["server_request_metrics"] = event["metrics"]
    for choice in event.get("choices", []):
        ids = choice.get("token_ids") or []
        text = choice.get("text") or ""
        if choice.get("finish_reason") is not None:
            record["finish_reason"] = choice["finish_reason"]
        if ids or text:
            record["events"].append({"t_s": elapsed, "token_ids": ids, "text": text})
            if record["ttft_s"] is None:
                record["ttft_s"] = elapsed
                record["ttft_basis"] = "token_ids" if ids else "text_fallback"
            record["last_token_s"] = elapsed
            record["num_tokens"] += len(ids)


async def request_one(session, base, request, phase, repeat, origin, handle, inflight,
                      stream=True, route_dir=None):
    planned = request.get("arrival_s", 0)
    await asyncio.sleep(max(0, origin + planned - time.perf_counter()))
    sent = time.perf_counter()
    inflight[0] += 1
    record = {"phase": phase, "repeat": repeat, "source_id": request["source_id"],
              "planned_s": planned, "sent_s": sent - origin, "sent_unix": time.time(),
              "inflight_at_send": inflight[0], "prompt_tokens": len(request["prompt"]),
              "max_tokens": request["max_tokens"], "ignore_eos": request["ignore_eos"],
              "events": [], "num_tokens": 0, "ttft_s": None, "last_token_s": None,
              "error": None, "status": None, "usage": None}
    try:
        async with session.post(base + "/v1/completions", json=payload(request, stream)) as response:
            record["status"] = response.status
            if response.status != 200:
                raise RuntimeError((await response.text())[:4000])
            if stream:
                pending = b""
                async for chunk in response.content.iter_any():
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            record["sse_done"] = True
                            continue
                        event = json.loads(data)
                        if "error" in event:
                            raise RuntimeError(str(event["error"]))
                        consume_event(event, time.perf_counter() - sent, record)
                if not record.get("sse_done"):
                    raise RuntimeError("stream ended without [DONE]")
            else:
                event = await response.json()
                choice = event["choices"][0]
                consume_event(event, time.perf_counter() - sent, record)
                encoded = choice.get("routed_experts")
                if not encoded:
                    raise RuntimeError("No routed_experts returned by diagnostic server")
                import numpy as np
                routes = np.load(io.BytesIO(base64.b64decode(encoded)), allow_pickle=False)
                if routes.ndim != 3 or routes.shape[1:] != (48, 8):
                    raise ValueError(f"Unexpected route shape {routes.shape}")
                route_path = route_dir / (request["source_id"].replace("/", "_") + ".npy")
                np.save(route_path, routes, allow_pickle=False)
                record.update(routes_file=str(route_path), routes_shape=list(routes.shape),
                              routes_dtype=str(routes.dtype),
                              routes_min=int(routes.min()), routes_max=int(routes.max()),
                              timing_is_diagnostic_only=True)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        finished = time.perf_counter()
        record["e2e_s"] = finished - sent
        record["finished_s"] = finished - origin
        record["d_delivery_s"] = (None if record["ttft_s"] is None else
                                    record["last_token_s"] - record["ttft_s"])
        if record["usage"]:
            record["usage_completion_tokens"] = record["usage"].get("completion_tokens")
            record["token_ids_match_usage"] = record["num_tokens"] == record["usage_completion_tokens"]
        record["trace_shape_matches"] = (None if not request["ignore_eos"] else
                                           record["num_tokens"] == request["max_tokens"])
        inflight[0] -= 1
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
    return record


async def control(session, base, endpoint, out):
    async with session.post(base + endpoint) as response:
        row = {"unix": time.time(), "endpoint": endpoint, "status": response.status,
               "body": (await response.text())[:4000]}
        out.write(json.dumps(row) + "\n")
        out.flush()
        if response.status != 200:
            raise RuntimeError(f"Control endpoint failed: {row}")
        if endpoint == "/reset_prefix_cache" and json.loads(row["body"]).get("success") is not True:
            raise RuntimeError(f"Prefix cache was not reset: {row}")


async def snapshot_metrics(session, base, handle, **tags):
    row = {"unix": time.time(), **tags}
    try:
        async with session.get(base + "/metrics", timeout=aiohttp.ClientTimeout(total=10)) as response:
            row.update(status=response.status, text=await response.text())
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["ended_unix"] = time.time()
    handle.write(json.dumps(row) + "\n")
    handle.flush()


async def poll_metrics(session, base, handle, done):
    while not done.is_set():
        await snapshot_metrics(session, base, handle)
        try:
            await asyncio.wait_for(done.wait(), timeout=2)
        except asyncio.TimeoutError:
            pass


def phase_specs():
    return [("toc_1x", "toc", 1), ("tob_1x", "tob", 1), ("wildchat_1qps", "content", 1),
            ("toc_4x", "toc", 4), ("tob_4x", "tob", 4), ("wildchat_4qps", "content", 4)]


async def run(args):
    from transformers import AutoTokenizer
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    content = content_requests(args.content, args.limit, tokenizer)
    timeout = aiohttp.ClientTimeout(total=180, connect=10)
    connector = aiohttp.TCPConnector(limit=0)
    summary = {"variant": args.variant, "mode": args.mode, "started_unix": time.time(),
               "phases": [], "status": "running", "args": vars(args).copy()}
    summary["args"] = {key: str(value) if isinstance(value, Path) else value
                       for key, value in summary["args"].items()}
    summary["sources_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (args.content, args.trace_toc, args.trace_tob)}
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    done = asyncio.Event()
    with (args.out / "requests.jsonl").open("x") as handle, \
            (args.out / "metrics.jsonl").open("x") as metrics, \
            (args.out / "control.jsonl").open("x") as controls:
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            metric_task = asyncio.create_task(poll_metrics(session, args.base_url, metrics, done))
            try:
                warmup = [dict(row, max_tokens=16, arrival_s=index * 0.25)
                          for index, row in enumerate(content[:4])]
                origin = time.perf_counter()
                inflight = [0]
                warm_records = await asyncio.gather(*(
                    request_one(session, args.base_url, row, "warmup", 0, origin, handle, inflight)
                    for row in warmup))
                if any(row["error"] for row in warm_records):
                    raise RuntimeError("Warmup API failed; inspect requests.jsonl")
                specs = phase_specs()
                if args.mode == "routes":
                    specs = [("routes", "routes", 1)]
                elif args.mode == "profile":
                    specs = [("profile_tob_1x", "tob", 1)]
                for repeat in range(args.repeats if args.mode == "perf" else 1):
                    # Rotate by three: each group appears early once and late once.
                    ordered = specs if repeat == 0 else specs[3:] + specs[:3]
                    for name, source, scale in ordered:
                        await control(session, args.base_url, "/reset_prefix_cache", controls)
                        if source == "content":
                            requests = [dict(row, arrival_s=index / scale) for index, row in enumerate(content)]
                        elif source == "routes":
                            indices = [round(index * (len(content) - 1) / 15) for index in range(16)]
                            requests = [dict(content[index], max_tokens=16, arrival_s=pos * 0.25)
                                        for pos, index in enumerate(indices)]
                        else:
                            requests = trace_requests(args.trace_toc if source == "toc" else args.trace_tob,
                                                      min(args.limit, 64) if args.mode == "profile" else args.limit,
                                                      scale)
                        phase = {"name": name, "repeat": repeat, "n": len(requests),
                                 "started_unix": time.time(), "planned_last_s": requests[-1]["arrival_s"]}
                        summary["phases"].append(phase)
                        (args.out / f"plan_{name}_r{repeat}.json").write_text(json.dumps([
                            {key: value for key, value in row.items() if key != "prompt"}
                            for row in requests], indent=2) + "\n")
                        routes = args.out / "routes"
                        if args.mode == "routes":
                            routes.mkdir(exist_ok=True)
                        if args.mode == "profile":
                            await control(session, args.base_url, "/start_profile", controls)
                        await snapshot_metrics(session, args.base_url, metrics,
                                               phase=name, repeat=repeat, boundary="start")
                        phase["started_unix"] = time.time()
                        origin = time.perf_counter()
                        inflight = [0]
                        records = await asyncio.gather(*(
                            request_one(session, args.base_url, row, name, repeat, origin, handle, inflight,
                                        stream=args.mode != "routes", route_dir=routes)
                            for row in requests))
                        phase.update(ended_unix=time.time(), wall_s=time.perf_counter() - origin,
                                     failures=sum(row["error"] is not None for row in records))
                        await snapshot_metrics(session, args.base_url, metrics,
                                               phase=name, repeat=repeat, boundary="end")
                        print(json.dumps(phase), flush=True)
                        (args.out / "progress.json").write_text(json.dumps(summary, indent=2) + "\n")
                        if args.mode == "profile":
                            await control(session, args.base_url, "/stop_profile", controls)
                        if phase["failures"] / phase["n"] > 0.05:
                            summary["status"] = "stopped_failure_threshold"
                            return 2
                summary["status"] = "completed"
                return 0
            finally:
                done.set()
                await metric_task
                summary["ended_unix"] = time.time()
                (args.out / "completion.json").write_text(json.dumps(summary, indent=2) + "\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("perf", "routes", "profile"), default="perf")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--content", type=Path, default=ROOT / "data/wildchat_content_v2/requests.jsonl")
    parser.add_argument("--trace-toc", type=Path, default=ROOT / "data/bailian_toc_first256.tokens.jsonl")
    parser.add_argument("--trace-tob", type=Path, default=ROOT / "data/bailian_tob_first256.tokens.jsonl")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
