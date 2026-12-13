"""Runtime 测试：四道刹车 + 消息回填 + 并行调用 + trace。全部离线。"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path

from pydantic import BaseModel

from agent_infra.registry import Registry
from agent_infra.runtime import Runtime
from agent_infra.testing import (RaisingLLM, ScriptedLLM, SlowLLM,
                                 multi_tool_reply, text_reply, tool_reply)
from agent_infra.tools import build_registry
from agent_infra.trace import TraceWriter
from agent_infra.types import RunConfig, StopReason


def slow_registry(delay_s: float = 1.0) -> Registry:
    class Empty(BaseModel):
        pass

    registry = Registry()

    @registry.tool("slow_task", "故意很慢", Empty)
    async def slow_task() -> str:
        await asyncio.sleep(delay_s)
        return "done"

    return registry


class TestHappyPath(unittest.IsolatedAsyncioTestCase):
    async def test_final_answer(self):
        llm = ScriptedLLM([
            tool_reply("calculate", '{"expr":"1+1"}', call_id="c1"),
            text_reply("答案是 2。"),
        ])
        result = await Runtime(llm, build_registry(), RunConfig(max_steps=4)).run("1+1 等于几")

        self.assertEqual(result.stop_reason, StopReason.FINAL)
        self.assertEqual(result.final, "答案是 2。")
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.steps[0].tool_results[0].output, "2")
        self.assertTrue(result.steps[0].tool_results[0].ok)
        self.assertEqual(result.usage.total, 33)        # 12+6 + 10+5

    async def test_direct_answer_without_tools(self):
        llm = ScriptedLLM([text_reply("你好，有什么可以帮你？")])
        result = await Runtime(llm, build_registry(), RunConfig()).run("你好")
        self.assertEqual(result.stop_reason, StopReason.FINAL)
        self.assertEqual(len(result.steps), 1)

    async def test_tools_passed_to_model(self):
        llm = ScriptedLLM([text_reply("ok")])
        await Runtime(llm, build_registry(), RunConfig()).run("hi")
        names = {t["function"]["name"] for t in llm.calls[0]["tools"]}
        self.assertEqual(names, {"calculate", "city2latlon", "get_weather",
                                 "word_count", "search_docs"})

    async def test_empty_registry_sends_no_tools(self):
        llm = ScriptedLLM([text_reply("ok")])
        await Runtime(llm, Registry(), RunConfig()).run("hi")
        self.assertIsNone(llm.calls[0]["tools"])


class TestMessageBackfill(unittest.IsolatedAsyncioTestCase):
    async def test_assistant_tool_calls_message_present(self):
        """漏了这条消息，真实 API 会直接 400。用假模型守住它。"""
        llm = ScriptedLLM([
            tool_reply("calculate", '{"expr":"6*7"}', call_id="call_xyz"),
            text_reply("42"),
        ])
        await Runtime(llm, build_registry(), RunConfig()).run("6*7")

        messages = llm.calls[1]["messages"]
        assistant = [m for m in messages if m.get("tool_calls")]
        self.assertEqual(len(assistant), 1)
        self.assertEqual(assistant[0]["role"], "assistant")
        call = assistant[0]["tool_calls"][0]
        self.assertEqual(call["id"], "call_xyz")
        self.assertEqual(call["function"]["name"], "calculate")
        self.assertEqual(call["function"]["arguments"], '{"expr":"6*7"}')

        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_xyz")
        self.assertEqual(tool_msgs[0]["content"], "42")

    async def test_message_order(self):
        llm = ScriptedLLM([
            tool_reply("calculate", '{"expr":"1+1"}', call_id="c1"),
            text_reply("2"),
        ])
        await Runtime(llm, build_registry(), RunConfig()).run("1+1")
        self.assertEqual([m["role"] for m in llm.calls[1]["messages"]],
                         ["system", "user", "assistant", "tool"])


class TestBrakes(unittest.IsolatedAsyncioTestCase):
    async def test_max_steps(self):
        llm = ScriptedLLM([tool_reply("calculate", '{"expr":"1+1"}', call_id="l")],
                          repeat_last=True)
        result = await Runtime(llm, build_registry(), RunConfig(max_steps=3)).run("1+1")
        self.assertEqual(result.stop_reason, StopReason.MAX_STEPS)
        self.assertEqual(len(result.steps), 3)
        self.assertEqual(len(llm.calls), 3)
        self.assertIn("max_steps=3", result.error)

    async def test_token_budget(self):
        llm = ScriptedLLM([tool_reply("calculate", '{"expr":"1+1"}', call_id="b")],
                          repeat_last=True)
        result = await Runtime(llm, build_registry(),
                               RunConfig(max_steps=10, token_budget=5)).run("1+1")
        self.assertEqual(result.stop_reason, StopReason.BUDGET)
        self.assertEqual(len(result.steps), 1)
        self.assertGreaterEqual(result.usage.total, 5)

    async def test_tool_timeout_is_observation_not_failure(self):
        llm = ScriptedLLM([
            tool_reply("slow_task", "{}", call_id="c3"),
            text_reply("工具超时了，我改用估算。"),
        ])
        result = await Runtime(llm, slow_registry(1.0),
                               RunConfig(max_steps=4, tool_timeout_s=0.2)).run("跑慢任务")

        self.assertEqual(result.stop_reason, StopReason.FINAL)
        tr = result.steps[0].tool_results[0]
        self.assertFalse(tr.ok)
        self.assertIn("超时", tr.output)
        tool_msgs = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
        self.assertIn("超时", tool_msgs[0]["content"])

    async def test_run_timeout(self):
        result = await Runtime(SlowLLM(1.0), build_registry(),
                               RunConfig(max_steps=3, run_timeout_s=0.2)).run("随便问问")
        self.assertEqual(result.stop_reason, StopReason.TIMEOUT)
        self.assertIn("整轮超时", result.error)
        self.assertEqual(result.steps, [])

    async def test_cancel(self):
        cancel = asyncio.Event()
        cancel.set()
        result = await Runtime(ScriptedLLM([text_reply("不该被调用")]),
                               build_registry(), RunConfig()).run("hi", cancel=cancel)
        self.assertEqual(result.stop_reason, StopReason.CANCEL)

    async def test_unexpected_exception(self):
        result = await Runtime(RaisingLLM(ValueError("boom")), build_registry(),
                               RunConfig()).run("hi")
        self.assertEqual(result.stop_reason, StopReason.ERROR)
        self.assertIn("boom", result.error)


class TestParallelTools(unittest.IsolatedAsyncioTestCase):
    async def test_two_calls_in_one_step(self):
        llm = ScriptedLLM([
            multi_tool_reply([("calculate", '{"expr":"1+1"}'),
                              ("word_count", '{"text":"a b a"}')]),
            text_reply("ok"),
        ])
        result = await Runtime(llm, build_registry(), RunConfig(max_steps=4)).run("两个都算")
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(len(result.steps[0].tool_results), 2)
        outputs = [tr.output for tr in result.steps[0].tool_results]
        self.assertIn("2", outputs)
        self.assertTrue(any('"words": 3' in o for o in outputs))

        tool_msgs = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertEqual(len({m["tool_call_id"] for m in tool_msgs}), 2)

    async def test_parallel_is_faster_than_serial(self):
        class Empty(BaseModel):
            pass

        registry = Registry()

        @registry.tool("s1", "慢工具1", Empty)
        async def s1() -> str:
            await asyncio.sleep(0.2)
            return "1"

        @registry.tool("s2", "慢工具2", Empty)
        async def s2() -> str:
            await asyncio.sleep(0.2)
            return "2"

        llm = ScriptedLLM([multi_tool_reply([("s1", "{}"), ("s2", "{}")]),
                           text_reply("done")])
        started = time.perf_counter()
        await Runtime(llm, registry, RunConfig(tool_timeout_s=2)).run("并行")
        self.assertLess(time.perf_counter() - started, 0.38)


class TestTrace(unittest.IsolatedAsyncioTestCase):
    async def test_trace_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracer = TraceWriter(tmp)
            llm = ScriptedLLM([
                tool_reply("calculate", '{"expr":"1+1"}', call_id="c1"),
                text_reply("2"),
            ])
            result = await Runtime(llm, build_registry(), RunConfig(), tracer=tracer).run("1+1")
            tracer.close()

            path = Path(tmp) / f"{result.run_id}.jsonl"
            self.assertTrue(path.exists())
            events = [json.loads(line)["event"]
                      for line in path.read_text("utf-8").splitlines()]
            self.assertEqual(events[0], "run_start")
            self.assertEqual(events[-1], "run_end")
            self.assertIn("llm_call", events)
            self.assertEqual(events.count("tool_start"), 1)
            self.assertEqual(events.count("tool_end"), 1)

    async def test_tracer_failure_does_not_break_run(self):
        class BrokenTracer:
            def emit(self, *a, **kw):
                raise RuntimeError("磁盘满了")

            def close(self):
                pass

        result = await Runtime(ScriptedLLM([text_reply("ok")]), build_registry(),
                               RunConfig(), tracer=BrokenTracer()).run("hi")
        self.assertEqual(result.stop_reason, StopReason.FINAL)


if __name__ == "__main__":
    unittest.main()
