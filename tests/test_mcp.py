"""MCP 接入测试：先用假会话测适配逻辑（不依赖 SDK），再跑一次真实 stdio 往返。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from agent_infra.mcp.client import AttachReport, MCPManager, attach_tools
from agent_infra.registry import Registry
from agent_infra.types import ToolCall


class FakeTool:
    def __init__(self, name: str, description: str = "", schema: dict | None = None):
        self.name = name
        self.description = description
        self.input_schema = schema or {"type": "object", "properties": {}, "title": f"{name}Args"}


class FakeResult:
    def __init__(self, text: str, is_error: bool = False):
        self.content = [SimpleNamespace(type="text", text=text)]
        self.is_error = is_error


class FakeSession:
    """只实现 attach_tools 用到的那几个方法。"""

    def __init__(self, tools: list[FakeTool], responses: dict[str, FakeResult] | None = None):
        self._tools = tools
        self._responses = responses or {}
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        return SimpleNamespace(tools=self._tools)

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append((name, arguments))
        return self._responses.get(name, FakeResult("ok"))


class TestAttachTools(unittest.IsolatedAsyncioTestCase):
    async def test_register_dynamic_tools(self):
        session = FakeSession([
            FakeTool("file_list", "列目录", {"type": "object", "properties": {}}),
            FakeTool("system_time", "当前时间"),
        ])
        registry = Registry()
        report = await attach_tools(session, registry)

        self.assertIsInstance(report, AttachReport)
        self.assertEqual(sorted(report.registered), ["file_list", "system_time"])
        self.assertEqual(report.skipped, [])
        self.assertEqual(sorted(registry.names()), ["file_list", "system_time"])

        # schema 要能进 tools 参数，且 title 被清掉
        schemas = {s["function"]["name"]: s["function"]["parameters"] for s in registry.schemas()}
        self.assertNotIn("title", schemas["file_list"])

        # 来源要能区分内置和外部（trace 里靠它分辨）
        self.assertEqual(registry.get("file_list").source, "mcp")

    async def test_conflict_skip_keeps_builtin(self):
        registry = Registry()

        @registry.tool("system_time", "本地实现")
        async def local_time() -> str:
            return "local"

        session = FakeSession([FakeTool("system_time", "MCP 实现")])
        report = await attach_tools(session, registry, on_conflict="skip")

        self.assertEqual(report.skipped, ["system_time"])
        self.assertEqual(report.registered, [])
        self.assertEqual(registry.get("system_time").source, "builtin")

    async def test_conflict_override_uses_mcp(self):
        registry = Registry()

        @registry.tool("system_time", "本地实现")
        async def local_time() -> str:
            return "local"

        session = FakeSession([FakeTool("system_time", "MCP 实现")],
                              {"system_time": FakeResult("2026-12-14T00:00:00")})
        report = await attach_tools(session, registry, on_conflict="override")

        self.assertEqual(report.registered, ["system_time"])
        self.assertEqual(registry.get("system_time").source, "mcp")
        tr = await registry.call(ToolCall(id="a", name="system_time", arguments="{}"))
        self.assertTrue(tr.ok)
        self.assertEqual(tr.output, "2026-12-14T00:00:00")

    async def test_bad_on_conflict(self):
        with self.assertRaises(ValueError):
            await attach_tools(FakeSession([]), Registry(), on_conflict="merge")

    async def test_adapter_forwards_arguments(self):
        session = FakeSession([FakeTool("file_read")],
                              {"file_read": FakeResult("文件内容")})
        registry = Registry()
        await attach_tools(session, registry)

        tr = await registry.call(
            ToolCall(id="a", name="file_read", arguments='{"path": "README.txt"}'))
        self.assertTrue(tr.ok, tr.output)
        self.assertEqual(tr.output, "文件内容")
        self.assertEqual(session.calls, [("file_read", {"path": "README.txt"})])

    async def test_is_error_becomes_failed_result(self):
        session = FakeSession([FakeTool("file_read")],
                              {"file_read": FakeResult("Error: ValueError: 路径越界", is_error=True)})
        registry = Registry()
        await attach_tools(session, registry)

        tr = await registry.call(
            ToolCall(id="a", name="file_read", arguments='{"path": "../../.env"}'))
        self.assertFalse(tr.ok)
        self.assertIn("路径越界", tr.output)


SDK_AVAILABLE = True
try:
    import mcp  # noqa: F401
except ImportError:  # pragma: no cover
    SDK_AVAILABLE = False


@unittest.skipUnless(SDK_AVAILABLE, "未安装 mcp SDK")
class TestRealStdioRoundTrip(unittest.IsolatedAsyncioTestCase):
    """真的起一个 server 子进程，走 stdio 协议往返一次。"""

    async def asyncSetUp(self):
        self.registry = Registry()
        self.manager = MCPManager()
        self.report = await self.manager.start(self.registry)

    async def asyncTearDown(self):
        await self.manager.aclose()

    async def test_tools_discovered(self):
        self.assertEqual(sorted(self.report.registered), ["file_list", "file_read", "system_time"])
        self.assertTrue(all(self.registry.get(n).source == "mcp" for n in self.report.registered))

    async def test_call_real_tool(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="file_read", arguments='{"path": "README.txt"}'))
        self.assertTrue(tr.ok, tr.output)
        self.assertIn("沙箱", tr.output)

    async def test_read_only_sandbox(self):
        """越界路径必须被拒绝，而且错误信息要能回到模型手里。"""
        tr = await self.registry.call(
            ToolCall(id="a", name="file_read", arguments='{"path": "../../.env"}'))
        self.assertFalse(tr.ok)
        self.assertIn("越界", tr.output)

    async def test_absolute_path_rejected(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="file_read", arguments='{"path": "C:/Windows/win.ini"}'))
        self.assertFalse(tr.ok)
        self.assertIn("绝对路径", tr.output)

    async def test_server_crash_degrades(self):
        """server 起不来时，宿主必须还能用（降级而不是崩）。"""
        bad = MCPManager(args=["-m", "agent_infra.mcp.this_module_does_not_exist"])
        with self.assertRaises(Exception):
            await bad.start(Registry())
        await bad.aclose()


if __name__ == "__main__":
    unittest.main()
