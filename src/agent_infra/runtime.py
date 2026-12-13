"""Runtime：Agent 主循环 + 四道刹车 + 事件流。

这是整个项目里"Infra 味道"最重的一层。它只依赖两个抽象：
- LLM（能回一句话或一组工具调用）
- Registry（能给出工具说明书、能安全执行一次调用）

所以只要换掉这两个，同一份运行时可以跑真实模型、也可以跑离线测试。

四道刹车（缺一不可）：
1. max_steps   —— 防死循环（模型反复调同一个工具）
2. run_timeout —— 防单轮卡死（网络挂住、工具假死）
3. tool_timeout—— 单个工具超时，转成"可见的观察结果"交给模型降级
4. token_budget—— 防成本失控

事件流（M6）：`run()` 与 `stream()` 共用同一个执行体，事件同时流向
tracer（落盘 JSONL）和调用方传入的 sink（API 层转成 SSE）。这样
"落盘日志"和"前端实时状态"永远不会出现两套不一致的逻辑。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, AsyncIterator, Callable, Optional

from .llm import LLM
from .registry import Registry
from .trace import NullTracer
from .types import (ModelReply, RunConfig, RunResult, Step, StopReason,
                    ToolCall, ToolResult, Usage)

EventSink = Optional[Callable[[dict], None]]

DEFAULT_SYSTEM_PROMPT = """你是一个可以使用工具的助手。

工具使用规则：
- 问到本项目的实现细节、技术概念、或文档里写过的内容：必须先调用 search_docs 检索，再基于检索结果回答，并用 [1][2] 标注引用的条目编号。
- 需要精确计算或数学函数（开方、三角函数等）：调用 calculate，不要心算。
- 需要天气：先调用 city2latlon 拿到经纬度，再调用 get_weather。
- 需要统计文本的字数或词频：调用 word_count。
- 需要查看沙箱目录里的文件或当前时间：使用 file_list / file_read / system_time（通过 MCP 接入的外部工具）。
- 闲聊、常识、简单推理等不需要工具的问题：直接回答，不要为了用工具而用工具。
- 同一条查询不要重复检索；结果不理想时改写关键词重试，最多一次。

回答要求：简洁的中文，不要复述工具的原始输出，不要编造知识库里没有的内容。
"""


class Runtime:
    def __init__(
        self,
        llm: LLM,
        registry: Optional[Registry] = None,
        cfg: Optional[RunConfig] = None,
        tracer=None,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.llm = llm
        self.registry = registry if registry is not None else Registry()
        self.cfg = cfg or RunConfig()
        self.tracer = tracer or NullTracer()
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    # ------------------------------------------------------------------ 对外

    async def run(
        self,
        user_input: str,
        cancel: Optional[asyncio.Event] = None,
        sink: EventSink = None,
    ) -> RunResult:
        """跑一轮。永远返回 RunResult，不抛异常（除了 CancelledError）。"""
        result = RunResult(run_id="r_" + uuid.uuid4().hex[:8], user_input=user_input)
        messages = self._initial_messages(user_input)
        self._emit(sink, "run_start", result.run_id,
                   input=user_input, cfg=_cfg_dict(self.cfg))

        started = time.perf_counter()
        try:
            # Python 3.10 没有 asyncio.timeout，用 wait_for 包住整个循环
            await asyncio.wait_for(
                self._loop(messages, result, cancel, sink),
                timeout=self.cfg.run_timeout_s,
            )
        except asyncio.TimeoutError:
            result.stop_reason = StopReason.TIMEOUT
            result.error = f"整轮超时（>{self.cfg.run_timeout_s}s）"
        except asyncio.CancelledError:
            result.stop_reason = StopReason.CANCEL
            self._emit(sink, "run_cancelled", result.run_id)
            raise
        except Exception as e:                      # 兜底：任何意外都要有 stop_reason
            result.stop_reason = StopReason.ERROR
            result.error = f"{type(e).__name__}: {e}"

        result.latency_ms = int((time.perf_counter() - started) * 1000)
        self._emit(
            sink, "run_end", result.run_id,
            stop_reason=result.stop_reason.value,
            steps=len(result.steps),
            tokens=result.usage.total,
            latency_ms=result.latency_ms,
            error=result.error,
        )
        return result

    async def stream(
        self,
        user_input: str,
        cancel: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[dict]:
        """边跑边产出事件，最后补一条 `result` 携带完整结果。

        消费方提前退出（例如客户端断开）时，finally 会取消后台任务 ——
        这就是"断连即停"，避免用户已经关页面、服务端还在烧 token。
        """
        queue: asyncio.Queue[dict] = asyncio.Queue()
        holder: dict[str, RunResult] = {}

        async def _runner() -> None:
            holder["result"] = await self.run(user_input, cancel=cancel,
                                             sink=queue.put_nowait)

        task = asyncio.create_task(_runner())
        try:
            while True:
                if task.done() and queue.empty():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                yield event
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

        if "result" in holder:
            yield {"event": "result", "result": holder["result"].to_dict()}
        elif task.exception() is not None:
            raise task.exception()

    # ------------------------------------------------------------------ 循环

    async def _loop(
        self,
        messages: list[dict],
        result: RunResult,
        cancel: Optional[asyncio.Event],
        sink: EventSink,
    ) -> None:
        for index in range(self.cfg.max_steps):
            # 刹车 ①：外部取消（前端断开、用户点停止）
            if cancel is not None and cancel.is_set():
                result.stop_reason = StopReason.CANCEL
                return

            # 刹车 ④：预算（放在调用模型之前检查，避免超支一整轮的用量）
            if result.usage.total >= self.cfg.token_budget:
                result.stop_reason = StopReason.BUDGET
                return

            # ---- 决策：问模型下一步做什么 ----
            reply = await self._ask(messages, result)
            step = Step(
                index=index,
                content=reply.content,
                tool_calls=reply.tool_calls,
                usage=reply.usage,
                latency_ms=reply.latency_ms,
            )
            self._emit(
                sink, "llm_call", result.run_id, step=index,
                prompt_tokens=reply.usage.prompt_tokens,
                completion_tokens=reply.usage.completion_tokens,
                latency_ms=reply.latency_ms,
                tool_calls=[tc.name for tc in reply.tool_calls],
                content=reply.content,
            )

            # ---- 没有工具调用 = 最终答案 ----
            if not reply.tool_calls:
                result.steps.append(step)
                result.final = reply.content or ""
                result.stop_reason = StopReason.FINAL
                messages.append({"role": "assistant", "content": result.final})
                return

            # ---- 行动：把带 tool_calls 的 assistant 消息原样回填（漏了会 400） ----
            messages.append(_assistant_message(reply))

            # ---- 观察：执行工具（并行），结果按 call_id 回填 ----
            step.tool_results = await self._run_tools(
                reply.tool_calls, result.run_id, index, sink)
            for tr in step.tool_results:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tr.call_id,
                    "content": tr.output,
                })
            result.steps.append(step)

        # 刹车 ②：跑满 max_steps
        result.stop_reason = StopReason.MAX_STEPS
        result.error = f"达到步数上限 max_steps={self.cfg.max_steps}，可能任务过复杂或工具描述不清"

    # ------------------------------------------------------------------ 内部

    async def _ask(self, messages: list[dict], result: RunResult) -> ModelReply:
        tools = self.registry.schemas() if len(self.registry) else None
        reply = await self.llm.chat(messages, tools=tools)
        result.usage = result.usage + reply.usage
        return reply

    async def _run_tools(
        self,
        calls: list[ToolCall],
        run_id: str,
        step_index: int,
        sink: EventSink,
    ) -> list[ToolResult]:
        """并行执行本步的所有工具调用，每个都带独立超时。"""

        async def one(call: ToolCall) -> ToolResult:
            self._emit(sink, "tool_start", run_id, step=step_index,
                       tool=call.name, args=call.arguments)
            try:
                tr = await asyncio.wait_for(
                    self.registry.call(call), timeout=self.cfg.tool_timeout_s)
            except asyncio.TimeoutError:
                # 刹车 ③：超时不是"整轮失败"，而是一个可见的观察结果
                tr = ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=False,
                    output=(f"Error: 工具执行超时（>{self.cfg.tool_timeout_s}s）。"
                            f"可以重试、改用其他工具，或直接说明无法获取。"),
                    latency_ms=int(self.cfg.tool_timeout_s * 1000),
                )
            self._emit(sink, "tool_end", run_id, step=step_index, tool=call.name,
                       ok=tr.ok, latency_ms=tr.latency_ms,
                       output_chars=len(tr.output), source=tr.source,
                       output=tr.output)
            return tr

        return list(await asyncio.gather(*(one(c) for c in calls)))

    def _initial_messages(self, user_input: str) -> list[dict]:
        messages: list[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_input})
        return messages

    def _emit(self, sink: EventSink, event: str, run_id: str, **fields: Any) -> None:
        """一处产出事件，同时喂给 tracer（落盘）和 sink（SSE 推送）。"""
        record = {"run_id": run_id, "event": event, **fields}
        try:
            self.tracer.emit(run_id, event, **fields)
        except Exception:
            pass          # 观测不能影响主流程
        if sink is not None:
            try:
                sink(record)
            except Exception:
                pass


def _assistant_message(reply: ModelReply) -> dict:
    """把模型的工具调用意图还原成一条可回填的消息。"""
    return {
        "role": "assistant",
        "content": reply.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in reply.tool_calls
        ],
    }


def _cfg_dict(cfg: RunConfig) -> dict:
    return {
        "max_steps": cfg.max_steps,
        "run_timeout_s": cfg.run_timeout_s,
        "tool_timeout_s": cfg.tool_timeout_s,
        "token_budget": cfg.token_budget,
    }
