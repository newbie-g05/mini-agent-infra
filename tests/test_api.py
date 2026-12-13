"""HTTP + SSE 层测试：用 ASGITransport 直连 app，不需要起端口。"""

from __future__ import annotations

import json
import unittest

import httpx

from agent_infra.api.app import create_app
from agent_infra.api.store import RunStore
from agent_infra.runtime import Runtime
from agent_infra.testing import ScriptedLLM, text_reply, tool_reply
from agent_infra.tools import build_registry
from agent_infra.types import RunConfig


def make_client(replies, *, registry=None, repeat_last: bool = False) -> tuple[httpx.AsyncClient, RunStore]:
    app = create_app(
        llm=ScriptedLLM(replies, repeat_last=repeat_last),
        registry=registry if registry is not None else build_registry(with_rag=False),
        cfg=RunConfig(max_steps=4),
    )
    store = RunStore()
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test"), store


class TestHealth(unittest.IsolatedAsyncioTestCase):
    async def test_health(self):
        client, _ = make_client([text_reply("ok")])
        async with client:
            resp = await client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("calculate", body["tools"])
        self.assertIsInstance(body["model"], str)


class TestSyncRun(unittest.IsolatedAsyncioTestCase):
    async def test_run_and_fetch(self):
        client, _ = make_client([
            tool_reply("calculate", '{"expr":"6*7"}', call_id="c1"),
            text_reply("答案是 42"),
        ])
        async with client:
            resp = await client.post("/runs", json={"input": "6*7 等于几"})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()

            self.assertEqual(body["final"], "答案是 42")
            self.assertEqual(body["stop_reason"], "final")
            self.assertEqual(len(body["steps"]), 2)
            self.assertEqual(body["steps"][0]["tool_results"][0]["output"], "42")
            self.assertGreater(body["usage"]["total"], 0)

            run_id = body["run_id"]
            again = await client.get(f"/runs/{run_id}")
            self.assertEqual(again.status_code, 200)
            self.assertEqual(again.json()["run_id"], run_id)

            listing = await client.get("/runs")
            self.assertEqual(listing.status_code, 200)
            self.assertEqual(listing.json()["items"][0]["run_id"], run_id)

    async def test_unknown_run_404(self):
        client, _ = make_client([text_reply("ok")])
        async with client:
            resp = await client.get("/runs/r_not_exist")
        self.assertEqual(resp.status_code, 404)

    async def test_empty_input_rejected(self):
        client, _ = make_client([text_reply("ok")])
        async with client:
            resp = await client.post("/runs", json={"input": ""})
        self.assertEqual(resp.status_code, 422)

    async def test_max_steps_override(self):
        """请求里带 max_steps=1 时，运行必须按 1 步刹住（HTTP 层也要尊重刹车）。"""
        client, _ = make_client(
            [tool_reply("calculate", '{"expr":"1+1"}', call_id="l")], repeat_last=True)
        async with client:
            resp = await client.post("/runs", json={"input": "1+1", "max_steps": 1})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["stop_reason"], "max_steps")
        self.assertEqual(len(body["steps"]), 1)


class TestStream(unittest.IsolatedAsyncioTestCase):
    async def test_sse_event_sequence(self):
        client, _ = make_client([
            tool_reply("calculate", '{"expr":"2+2"}', call_id="c1"),
            text_reply("等于 4"),
        ])
        events: list[dict] = []
        async with client:
            async with client.stream("POST", "/runs/stream",
                                     json={"input": "2+2 等于几"}) as resp:
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/event-stream", resp.headers["content-type"])
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        continue
                    events.append(json.loads(payload))

        names = [e["event"] for e in events]
        self.assertEqual(names[0], "run_start")
        self.assertIn("llm_call", names)
        self.assertIn("tool_start", names)
        self.assertIn("tool_end", names)
        self.assertIn("run_end", names)
        self.assertEqual(names[-1], "result")

        result = events[-1]["result"]
        self.assertEqual(result["final"], "等于 4")
        self.assertEqual(result["stop_reason"], "final")

    async def test_stream_stores_result(self):
        client, _ = make_client([text_reply("你好呀")])
        run_id = None
        async with client:
            async with client.stream("POST", "/runs/stream", json={"input": "你好"}) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: ") and line[6:] != "[DONE]":
                        payload = json.loads(line[6:])
                        if payload["event"] == "run_start":
                            run_id = payload["run_id"]
            self.assertIsNotNone(run_id)
            got = await client.get(f"/runs/{run_id}")
            self.assertEqual(got.status_code, 200)
            self.assertEqual(got.json()["final"], "你好呀")

    async def test_index_page_served(self):
        client, _ = make_client([text_reply("ok")])
        async with client:
            resp = await client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("mini-agent-infra", resp.text)


class TestRuntimeStream(unittest.IsolatedAsyncioTestCase):
    """不经过 HTTP，直接测 Runtime.stream() 的契约。"""

    async def test_stream_yields_and_ends_with_result(self):
        runtime = Runtime(
            llm=ScriptedLLM([
                tool_reply("calculate", '{"expr":"3*3"}', call_id="c1"),
                text_reply("9"),
            ]),
            registry=build_registry(with_rag=False),
            cfg=RunConfig(max_steps=3),
        )
        seen = []
        async for ev in runtime.stream("3*3"):
            seen.append(ev["event"])
        self.assertEqual(seen[0], "run_start")
        self.assertEqual(seen[-1], "result")

    async def test_early_exit_cancels_run(self):
        """消费方提前退出（模拟客户端断开）时，后台任务必须被取消。"""
        runtime = Runtime(llm=ScriptedLLM([text_reply("不会被读完")]),
                          registry=build_registry(with_rag=False),
                          cfg=RunConfig(max_steps=3))
        agen = runtime.stream("hello")
        first = await agen.__anext__()
        self.assertEqual(first["event"], "run_start")
        await agen.aclose()          # 提前关闭生成器


if __name__ == "__main__":
    unittest.main()
