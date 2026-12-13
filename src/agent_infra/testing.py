"""测试替身（test double）：不联网、不花钱的假模型。

为什么需要它：
- M3 的验收点是"刹车灵不灵"，这跟真模型无关。用假模型可以 100% 复现
  max_steps / timeout / budget / cancel 四种停止原因，且每次结果一致。
- 面试时这是加分点："我的运行时停机制有离线单测覆盖，不依赖外部服务。"

ScriptedLLM 会记录每次收到的 messages，所以还能断言"assistant 的 tool_calls 有没有回填"。
"""

from __future__ import annotations

import asyncio
import copy
from typing import Optional

from .types import ModelReply, ToolCall, Usage


def text_reply(content: str, *, prompt: int = 10, completion: int = 5,
               latency_ms: int = 1) -> ModelReply:
    """模型直接给最终答案（不带工具调用）。"""
    return ModelReply(content=content, tool_calls=[],
                      usage=Usage(prompt, completion), latency_ms=latency_ms)


def tool_reply(name: str, arguments: str = "{}", *, call_id: Optional[str] = None,
               prompt: int = 12, completion: int = 6,
               latency_ms: int = 1) -> ModelReply:
    """模型要求调用一个工具。"""
    return ModelReply(
        content=None,
        tool_calls=[ToolCall(id=call_id or f"call_{name}", name=name, arguments=arguments)],
        usage=Usage(prompt, completion),
        latency_ms=latency_ms,
    )


def multi_tool_reply(calls: list[tuple[str, str]], *, prefix: str = "call",
                     prompt: int = 15, completion: int = 9) -> ModelReply:
    """模型一次要求并行调用多个工具。calls = [("名字", '{"参数":1}'), ...]"""
    return ModelReply(
        content=None,
        tool_calls=[
            ToolCall(id=f"{prefix}_{i}", name=name, arguments=args)
            for i, (name, args) in enumerate(calls)
        ],
        usage=Usage(prompt, completion),
    )


class ScriptedLLM:
    """按剧本依次返回 ModelReply，并记录每次收到的对话。"""

    def __init__(self, replies: list[ModelReply], repeat_last: bool = False,
                 name: str = "scripted") -> None:
        self._replies = list(replies)
        self.repeat_last = repeat_last
        self.name = name
        self.calls: list[dict] = []

    async def chat(self, messages: list[dict], tools: Optional[list[dict]] = None) -> ModelReply:
        self.calls.append({
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
        })
        if not self._replies:
            raise RuntimeError("ScriptedLLM 的剧本已用完，请检查测试剧本长度")
        if self.repeat_last and len(self._replies) == 1:
            return self._replies[0]
        return self._replies.pop(0)


class SlowLLM:
    """每次调用都慢 delay_s 秒，用来验证整轮超时（run_timeout_s）。"""

    def __init__(self, delay_s: float = 1.0) -> None:
        self.delay_s = delay_s
        self.calls = 0

    async def chat(self, messages: list[dict], tools: Optional[list[dict]] = None) -> ModelReply:
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        return text_reply("慢死了")


class RaisingLLM:
    """直接抛异常，用来验证 Runtime 的 ERROR 兜底。"""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def chat(self, messages: list[dict], tools: Optional[list[dict]] = None) -> ModelReply:
        raise self.exc
