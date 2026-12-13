"""模型网关：整个项目里**唯一**直接依赖 openai SDK 的地方。

它做三件事：
1. 把请求/响应和 SDK 的对象结构隔离开（上层只看到 ModelReply）。
2. 自己控制重试：只对"瞬时错误"重试，参数错误（400）立即失败，别浪费时间。
3. 超时交给 SDK 的 timeout，重试的退避自己写（这样能看到每一次失败）。
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Optional, Protocol

from .types import ModelReply, ToolCall, Usage

try:  # 让"没装 openai"时也能 import 本模块，只在真正构造时失败
    from openai import (APIConnectionError, APITimeoutError, AsyncOpenAI,
                        InternalServerError, RateLimitError)
except ImportError:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore[assignment]

    class APIConnectionError(Exception):
        ...

    class APITimeoutError(Exception):
        ...

    class RateLimitError(Exception):
        ...

    class InternalServerError(Exception):
        ...


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

# 只有这些错误值得重试（网络抖动、限流、服务端 5xx）
RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)


class LLM(Protocol):
    """运行时只依赖这个协议，不依赖任何具体 SDK。测试里用假模型实现它。"""

    async def chat(
        self,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
    ) -> ModelReply:
        ...


class DeepSeekLLM:
    """任何 OpenAI 兼容端点都能用：改 base_url 即可。"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> None:
        if AsyncOpenAI is None:  # pragma: no cover
            raise RuntimeError("缺少依赖：pip install openai")

        key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "缺少 API key：把 .env.example 复制成 .env 并填入 DEEPSEEK_API_KEY"
            )

        self.model = model or os.environ.get("MODEL", DEFAULT_MODEL)
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        # max_retries=0：不用 SDK 自带的重试，避免"重试次数"说不清
        self.client = AsyncOpenAI(
            api_key=key,
            base_url=base_url or os.environ.get("BASE_URL", DEFAULT_BASE_URL),
            timeout=timeout_s,
            max_retries=0,
        )

    async def chat(
        self,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
    ) -> ModelReply:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                resp = await self.client.chat.completions.create(**kwargs)
            except RETRYABLE as e:
                last_error = e
                if attempt >= self.max_retries:
                    break
                await asyncio.sleep(min(2 ** attempt, 8))   # 1s, 2s, 4s...
                continue
            return to_reply(resp, int((time.perf_counter() - started) * 1000))

        raise RuntimeError(f"模型调用失败（已重试 {self.max_retries} 次）：{last_error}")


def to_reply(resp: Any, latency_ms: int = 0) -> ModelReply:
    """把 SDK 的响应翻译成 ModelReply。四个坑全在这里兜住。"""
    msg = resp.choices[0].message

    # 坑：msg.tool_calls 可能是 None；arguments 是字符串且可能为空
    calls = [
        ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "")
        for tc in (getattr(msg, "tool_calls", None) or [])
    ]

    # 坑：调工具时 content 是 None，上层绝不能直接 .strip()
    content = getattr(msg, "content", None)

    usage = getattr(resp, "usage", None)
    return ModelReply(
        content=content,
        tool_calls=calls,
        usage=Usage(
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        ),
        latency_ms=latency_ms,
    )
