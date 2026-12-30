"""Localhost, CPU-only HTTP/SSE tests for the real serving workload client.

No model, GPU, tokenizer or public network service is used. These test transport
and arrival behavior rather than model correctness or GPU performance.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
import tempfile
import time
import unittest

import aiohttp
from aiohttp import web
import numpy as np

import workload_client as client


def sse(event):
    return ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode()


def choice(ids=None, text="", finish_reason=None, **extra):
    return {"choices": [{"index": 0, "text": text, "token_ids": ids or [],
                          "finish_reason": finish_reason, **extra}]}


class WorkloadClientIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.handler = None

        async def dispatch(request):
            return await self.handler(request)

        app = web.Application()
        app.router.add_post("/v1/completions", dispatch)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.http = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=5),
        )
        self.temporary = tempfile.TemporaryDirectory()

    async def asyncTearDown(self):
        await self.http.close()
        await self.runner.cleanup()
        self.temporary.cleanup()

    def request(self, source="case/001", arrival=0):
        return {"source_id": source, "prompt": [31, 32, 33], "max_tokens": 2,
                "ignore_eos": False, "arrival_s": arrival}

    async def issue(self, request=None, stream=True):
        handle = io.StringIO()
        inflight = [0]
        record = await client.request_one(
            self.http, self.base, request or self.request(), "integration", 0,
            time.perf_counter(), handle, inflight, stream=stream,
            route_dir=Path(self.temporary.name),
        )
        self.assertEqual(inflight[0], 0)
        saved = [json.loads(line) for line in handle.getvalue().splitlines()]
        self.assertEqual(saved, [record])
        return record

    def streaming_handler(self, body, fragment=False):
        async def handler(request):
            self.last_payload = await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            if fragment:
                # Splits JSON, SSE delimiters and UTF-8 characters across HTTP
                # writes. iter_any() is allowed to coalesce writes again.
                for position in range(0, len(body), 3):
                    await response.write(body[position:position + 3])
                    await asyncio.sleep(0)
            else:
                await response.write(body)
            await response.write_eof()
            return response
        return handler

    async def test_fragmented_sse_multiple_tokens_unicode_and_usage(self):
        body = (
            b": keepalive\r\n\r\n" +
            sse(choice([41, 42], "你好")) +
            sse(choice([43], "！")) +
            sse(choice([], "", "stop")) +
            sse({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 3}}) +
            b"data: [DONE]\r\n\r\n"
        )
        self.handler = self.streaming_handler(body, fragment=True)
        record = await self.issue()
        self.assertIsNone(record["error"])
        self.assertTrue(record["sse_done"])
        self.assertEqual(record["num_tokens"], 3)
        self.assertEqual([event["token_ids"] for event in record["events"]], [[41, 42], [43]])
        self.assertEqual("".join(event["text"] for event in record["events"]), "你好！")
        self.assertEqual(record["ttft_basis"], "token_ids")
        self.assertEqual(record["finish_reason"], "stop")
        self.assertEqual(record["usage_completion_tokens"], 3)
        self.assertGreaterEqual(record["d_delivery_s"], 0)
        self.assertGreaterEqual(record["e2e_s"], record["last_token_s"])
        self.assertTrue(self.last_payload["stream"])

    async def test_prompt_only_first_event_does_not_become_first_output_token(self):
        output_sent = {}

        async def handler(request):
            await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(sse(choice(prompt_token_ids=[31, 32, 33])))
            await asyncio.sleep(0.04)
            output_sent["unix"] = time.time()
            await response.write(sse(choice([41], "a", "stop")) + b"data: [DONE]\n\n")
            await response.write_eof()
            return response

        self.handler = handler
        record = await self.issue()
        self.assertIsNone(record["error"])
        self.assertEqual(len(record["events"]), 1)
        self.assertEqual(record["num_tokens"], 1)
        self.assertGreaterEqual(record["sent_unix"] + record["ttft_s"] + 0.002, output_sent["unix"])

    async def test_http_error_is_recorded_and_inflight_released(self):
        async def handler(request):
            await request.json()
            return web.Response(status=503, text="test overloaded, do not hide this failure")

        self.handler = handler
        record = await self.issue()
        self.assertEqual(record["status"], 503)
        self.assertIn("test overloaded", record["error"])
        self.assertIsNone(record["ttft_s"])
        self.assertEqual(record["num_tokens"], 0)

    async def test_stream_error_after_first_token_is_not_a_success(self):
        self.handler = self.streaming_handler(
            sse(choice([41], "a")) + sse({"error": {"message": "injected midstream failure"}})
        )
        record = await self.issue()
        self.assertEqual(record["status"], 200)
        self.assertEqual(record["num_tokens"], 1)
        self.assertIsNotNone(record["ttft_s"])
        self.assertIn("injected midstream failure", record["error"])

    async def test_missing_done_is_error_even_if_finish_reason_was_received(self):
        self.handler = self.streaming_handler(sse(choice([41], "a", "stop")))
        record = await self.issue()
        self.assertEqual(record["finish_reason"], "stop")
        self.assertIn("without [DONE]", record["error"])

    async def test_open_loop_sends_all_arrivals_before_any_completion(self):
        # Every request waits until all have arrived. A hidden one-at-a-time
        # semaphore would deadlock this test instead of silently reducing load.
        count = 12
        all_arrived = asyncio.Event()
        arrivals = []

        async def handler(request):
            await request.json()
            arrivals.append(time.perf_counter())
            if len(arrivals) == count:
                all_arrived.set()
            await asyncio.wait_for(all_arrived.wait(), timeout=2)
            return web.Response(body=sse(choice([41], "a", "stop")) + b"data: [DONE]\n\n",
                                content_type="text/event-stream")

        self.handler = handler
        origin = time.perf_counter()
        inflight = [0]
        handle = io.StringIO()
        records = await asyncio.wait_for(asyncio.gather(*[
            client.request_one(self.http, self.base, self.request(str(index), index * 0.002),
                               "open_loop", 0, origin, handle, inflight)
            for index in range(count)
        ]), timeout=4)
        self.assertEqual(len(arrivals), count)
        self.assertEqual(max(row["inflight_at_send"] for row in records), count)
        self.assertTrue(all(row["error"] is None for row in records))
        self.assertEqual(inflight[0], 0)
        self.assertEqual(len(handle.getvalue().splitlines()), count)
        self.assertTrue(all(row["sent_s"] >= row["planned_s"] - 0.001 for row in records))
        self.assertLess(max(row["sent_s"] - row["planned_s"] for row in records), 0.5)

    async def test_nonstream_routing_array_is_decoded_and_saved(self):
        routes = (np.arange(4 * 48 * 8).reshape(4, 48, 8) % 128).astype(np.uint8)
        buffer = io.BytesIO()
        np.save(buffer, routes, allow_pickle=False)
        encoded = base64.b64encode(buffer.getvalue()).decode()

        async def handler(request):
            self.last_payload = await request.json()
            return web.json_response(choice([41, 42], "ab", "stop", routed_experts=encoded))

        self.handler = handler
        record = await self.issue(stream=False)
        self.assertIsNone(record["error"])
        self.assertFalse(self.last_payload["stream"])
        self.assertEqual(record["routes_shape"], [4, 48, 8])
        self.assertEqual(record["routes_dtype"], "uint8")
        self.assertEqual((record["routes_min"], record["routes_max"]), (0, 127))
        self.assertTrue(record["timing_is_diagnostic_only"])
        self.assertEqual(Path(record["routes_file"]).name, "case_001.npy")
        np.testing.assert_array_equal(np.load(record["routes_file"], allow_pickle=False), routes)

    async def test_nonstream_missing_routes_is_an_error(self):
        async def handler(request):
            await request.json()
            return web.json_response(choice([41], "a", "stop"))

        self.handler = handler
        record = await self.issue(stream=False)
        self.assertIn("No routed_experts", record["error"])

    async def test_nonstream_wrong_layer_shape_is_an_error(self):
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((4, 47, 8), dtype=np.uint8), allow_pickle=False)
        encoded = base64.b64encode(buffer.getvalue()).decode()

        async def handler(request):
            await request.json()
            return web.json_response(choice([41], "a", "stop", routed_experts=encoded))

        self.handler = handler
        record = await self.issue(stream=False)
        self.assertIn("Unexpected route shape", record["error"])


if __name__ == "__main__":
    unittest.main()
