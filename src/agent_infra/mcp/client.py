"""MCP client：动态发现外部工具，并挂到本地 Registry 上（M5）。

这里解决的是"工具从写死在代码里，变成可插拔"的问题：
1. 启动 server 子进程（stdio 传输）；
2. `list_tools()` 拿到工具清单（名字 / 描述 / input_schema）；
3. 每个工具包一层 adapter，用 `registry.add_raw()` 注册，`source="mcp"`；
4. 模型调用时，请求被转发到 server 进程执行，结果文本回填。

三个容易踩的坑（都在这份代码里处理了）：
- **会话生命周期**：`ClientSession` 在 `async with` 退出后立刻失效。如果把工具注册进去
  却让会话先关闭，拿到的是死引用，调用时报连接已关闭。所以这里用 `AsyncExitStack`
  把连接保持到 `aclose()`，属于"长连接"方案。
- **schema 形态不同**：MCP 给的是 JSON Schema（`input_schema`），本地工具用 pydantic。
  所以走 `add_raw()`，不走 `@registry.tool`。
- **错误信息被吞**：server 端异常在客户端只会显示 `"Error executing tool xxx"`。
  所以 server 侧必须把异常转成可读文本（见 server.py），这里再按 `is_error` 判断。
"""

from __future__ import annotations

import asyncio
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..rag.paths import project_root
from ..registry import Registry

DEFAULT_SERVER_MODULE = "agent_infra.mcp.server"


@dataclass
class AttachReport:
    """注册结果：方便在 demo / trace 里说明"这次接入了哪些工具"。"""

    registered: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        msg = f"注册 {len(self.registered)} 个: {self.registered}"
        if self.skipped:
            msg += f" | 跳过（重名）{len(self.skipped)} 个: {self.skipped}"
        return msg


def _content_text(result: Any) -> str:
    """把 CallToolResult.content 拼成纯文本。"""
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
    return "\n".join(parts).strip()


def _make_adapter(session: Any, tool_name: str):
    """把一个 MCP 工具包成本地 Registry 能调用的 async 函数。"""

    async def call(**kwargs: Any) -> str:
        result = await session.call_tool(tool_name, kwargs)
        text = _content_text(result)
        if getattr(result, "is_error", False):
            # 抛出去，让 Registry 统一转成 ok=False + "Error: ..." 喂回模型
            raise RuntimeError(text or "MCP 工具执行失败")
        return text or "(工具没有返回内容)"

    call.__name__ = f"mcp_{tool_name}"
    return call


async def attach_tools(
    session: Any,
    registry: Registry,
    *,
    on_conflict: str = "skip",
    source: str = "mcp",
) -> AttachReport:
    """从已初始化的 MCP 会话中发现工具并注册进 Registry。

    on_conflict:
        "skip"     —— 与已有工具重名时保留本地实现（默认，行为可预测）
        "override" —— 用 MCP 实现覆盖本地同名工具
    """
    if on_conflict not in ("skip", "override"):
        raise ValueError(f"on_conflict 只能是 skip 或 override，收到 {on_conflict}")

    report = AttachReport()
    listed = await session.list_tools()

    for tool in getattr(listed, "tools", None) or []:
        name = tool.name
        schema = dict(getattr(tool, "input_schema", None) or {"type": "object", "properties": {}})
        schema.pop("title", None)

        if name in registry:
            if on_conflict == "skip":
                report.skipped.append(name)
                continue
            registry.remove(name)

        registry.add_raw(
            name=name,
            description=(tool.description or f"MCP 工具 {name}"),
            parameters=schema,
            fn=_make_adapter(session, name),
            source=source,
        )
        report.registered.append(name)

    return report


class MCPManager:
    """管理一个 MCP server 子进程的生命周期，并把它的工具挂到 Registry。

    为什么不是一个简单的 AsyncExitStack：
    mcp SDK 底层的 anyio 要求「进入和退出必须在同一个 task」。
    如果 `start()` 在 A 任务里进入上下文、`aclose()` 在 B 任务里退出，
    就会报 `Attempted to exit cancel scope in a different task than it was entered in`。
    FastAPI 的 startup/shutdown 正好是两个不同的 task，单测的 setUp/tearDown 也是。

    所以这里让**一个后台任务**独占连接：它在自己内部 `async with`，注册完工具后
    await 一个停止事件；`aclose()` 只负责触发事件并等这个任务结束。
    这样无论谁调用 start/close，连接的进出都发生在同一个 task 里。
    """

    START_TIMEOUT_S = 20.0

    def __init__(
        self,
        *,
        command: Optional[str] = None,
        args: Optional[list[str]] = None,
        cwd: Optional[str | Path] = None,
        env: Optional[dict[str, str]] = None,
    ) -> None:
        self.command = command or sys.executable
        self.args = list(args) if args is not None else ["-m", DEFAULT_SERVER_MODULE]
        self.cwd = Path(cwd) if cwd else project_root()
        self.env = dict(os.environ) if env is None else dict(env)
        self.env.setdefault("PYTHONPATH", str(project_root() / "src"))
        self.env.setdefault("PYTHONIOENCODING", "utf-8")
        self.session: Any = None
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._ready: Optional[asyncio.Future] = None

    async def start(self, registry: Registry, *, on_conflict: str = "skip") -> AttachReport:
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        self._stop = asyncio.Event()
        self._task = loop.create_task(self._run(registry, on_conflict))
        try:
            return await asyncio.wait_for(asyncio.shield(self._ready),
                                          timeout=self.START_TIMEOUT_S)
        except asyncio.TimeoutError:
            await self.aclose()
            raise RuntimeError(f"MCP server 启动超时（>{self.START_TIMEOUT_S}s）")
        except BaseException:
            await self.aclose()
            raise

    async def _run(self, registry: Registry, on_conflict: str) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        params = StdioServerParameters(
            command=self.command,
            args=self.args,
            cwd=str(self.cwd),
            env=self.env,
        )
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self.session = session
                    report = await attach_tools(session, registry, on_conflict=on_conflict)
                    if self._ready is not None and not self._ready.done():
                        self._ready.set_result(report)
                    await self._stop.wait()
        except BaseException as exc:            # 启动失败：把异常交给 start()
            if self._ready is not None and not self._ready.done():
                self._ready.set_exception(exc)
            else:
                raise
        finally:
            self.session = None

    async def aclose(self) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self._task), timeout=10.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            except Exception:
                pass                            # 关闭阶段的异常不再向上扩散
        self._task = None
        self.session = None

    async def __aenter__(self) -> "MCPManager":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
