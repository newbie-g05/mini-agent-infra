"""工具注册表：让"新增一个工具"变成 5 行代码，且运行时零改动。

三个职责：
1. 注册：@registry.tool(...) 装饰器，或 add_raw() 直接给 JSON Schema（M5 的 MCP 用）。
2. 生成说明书：schemas() 产出可以直接塞进 tools 参数的列表。
3. 安全执行：call() 永不抛异常，任何错误都转成字符串喂回模型。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from pydantic import BaseModel, ValidationError

from .types import ToolCall, ToolResult

# 工具输出上限。超了必须截断，否则一次抓网页就能把上下文塞满。
MAX_TOOL_OUTPUT_CHARS = 4000


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Awaitable[Any]]
    args_model: Optional[type[BaseModel]] = None
    parameters: Optional[dict] = None      # 走 add_raw() 时直接给的 JSON Schema
    source: str = "builtin"                # builtin / external


class Registry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # ---------------- 注册 ----------------

    def tool(
        self,
        name: str,
        description: str,
        args_model: Optional[type[BaseModel]] = None,
        source: str = "builtin",
    ) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
        """装饰器：把 async 函数注册成工具。

        用法：
            @registry.tool("calculator", "计算数学表达式", CalcArgs)
            async def calculator(expr: str) -> str: ...
        """

        def deco(fn: Callable[..., Awaitable[Any]]):
            self.add(Tool(name=name, description=description, fn=fn,
                          args_model=args_model, source=source))
            return fn

        return deco

    def add_raw(
        self,
        name: str,
        description: str,
        parameters: dict,
        fn: Callable[..., Awaitable[str]],
        source: str = "external",
    ) -> None:
        """工具参数不是 pydantic 模型时用这个（例如从 MCP server 拿到的 inputSchema）。"""

        self.add(Tool(name=name, description=description, fn=fn,
                      parameters=parameters, source=source))

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具名重复：{tool.name}")
        self._tools[tool.name] = tool

    # ---------------- 查询 ----------------

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def schemas(self) -> list[dict]:
        """输出可以直接传给 chat.completions 的 tools 参数。"""
        out: list[dict] = []
        for tool in self._tools.values():
            if tool.args_model is not None:
                params = tool.args_model.model_json_schema()
                params.pop("title", None)      # 对模型没用
            elif tool.parameters is not None:
                params = tool.parameters
            else:
                params = {"type": "object", "properties": {}}
            out.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": params,
                },
            })
        return out

    def remove(self, name: str) -> None:
        """移除工具。M5 里 on_conflict="override" 用它覆盖本地同名工具。"""
        self._tools.pop(name, None)

    # ---------------- 执行 ----------------

    async def call(self, call: ToolCall) -> ToolResult:
        """执行一个工具调用。**任何情况下都不抛异常**，错误一律变成字符串。"""
        started = time.perf_counter()

        def done(output: Any, ok: bool, source: str = "builtin") -> ToolResult:
            text = output if isinstance(output, str) else json.dumps(
                output, ensure_ascii=False, default=str)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=ok,
                output=truncate(text),
                latency_ms=int((time.perf_counter() - started) * 1000),
                source=source,
            )

        tool = self._tools.get(call.name)
        if tool is None:
            return done(f"Error: 工具 {call.name} 不存在。可用工具：{self.names()}", False)

        try:
            raw = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as e:
            return done(f"Error: 参数不是合法 JSON（{e}）。请重新给出参数。", False, tool.source)
        if not isinstance(raw, dict):
            return done("Error: 参数必须是一个 JSON 对象。", False, tool.source)

        kwargs: dict = raw
        if tool.args_model is not None:
            try:
                kwargs = tool.args_model.model_validate(raw).model_dump()
            except ValidationError as e:
                return done(f"Error: 参数校验失败：{format_validation(e)}", False, tool.source)

        try:
            output = await tool.fn(**kwargs)
        except TypeError as e:
            # 最常见：schema 里的参数名和函数签名不一致
            return done(f"Error: 参数不匹配（{e}）。请检查参数名与类型。", False, tool.source)
        except Exception as e:
            return done(f"Error: {type(e).__name__}: {e}", False, tool.source)

        if output is None:
            return done("(工具没有返回内容)", True, tool.source)
        return done(output, True, tool.source)


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[已截断，原始长度 {len(text)} 字符]"


def format_validation(exc: ValidationError) -> str:
    items = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "(根)"
        items.append(f"{loc}: {err.get('msg', '')}")
    return "；".join(items)
