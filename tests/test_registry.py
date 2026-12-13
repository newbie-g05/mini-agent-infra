"""注册表测试：schema 生成、安全执行、永不抛异常。"""

from __future__ import annotations

import unittest

from pydantic import BaseModel, Field

from agent_infra.registry import Registry
from agent_infra.tools import build_registry
from agent_infra.types import ToolCall


class IntArgTool(BaseModel):
    k: int = Field(4, ge=1, le=10, description="1 到 10 之间")


class TestSchemas(unittest.TestCase):
    def test_builtin_schemas(self):
        registry = build_registry()
        names = {s["function"]["name"] for s in registry.schemas()}
        self.assertEqual(names, {"calculate", "city2latlon", "get_weather",
                                 "word_count", "search_docs"})

        for s in registry.schemas():
            self.assertEqual(s["type"], "function")
            self.assertIn("description", s["function"])
            self.assertEqual(s["function"]["parameters"]["type"], "object")

    def test_required_params(self):
        schemas = {s["function"]["name"]: s["function"]["parameters"]
                   for s in build_registry().schemas()}
        self.assertEqual(schemas["calculate"]["required"], ["expr"])
        self.assertEqual(schemas["city2latlon"]["required"], ["city"])
        # 有默认值的参数不能进 required
        self.assertEqual(schemas["get_weather"]["required"], ["lat", "lon"])
        self.assertEqual(schemas["word_count"]["required"], ["text"])

    def test_default_value_survives(self):
        schemas = {s["function"]["name"]: s["function"]["parameters"]
                   for s in build_registry().schemas()}
        self.assertEqual(schemas["get_weather"]["properties"]["unit"]["default"], "celsius")
        self.assertEqual(schemas["word_count"]["properties"]["top_k"]["default"], 5)


class TestCallSafety(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.registry = build_registry()

    async def test_ok(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="calculate", arguments='{"expr":"1+1"}'))
        self.assertTrue(tr.ok)
        self.assertEqual(tr.output, "2")
        self.assertEqual(tr.call_id, "a")

    async def test_unknown_tool_lists_alternatives(self):
        tr = await self.registry.call(ToolCall(id="a", name="nope", arguments="{}"))
        self.assertFalse(tr.ok)
        self.assertIn("不存在", tr.output)
        self.assertIn("calculate", tr.output)

    async def test_invalid_json(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="calculate", arguments="{expr:1+1}"))
        self.assertFalse(tr.ok)
        self.assertIn("不是合法 JSON", tr.output)

    async def test_arguments_not_object(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="calculate", arguments="[1,2]"))
        self.assertFalse(tr.ok)
        self.assertIn("JSON 对象", tr.output)

    async def test_validation_error(self):
        registry = Registry()

        @registry.tool("t", "测试", IntArgTool)
        async def t(k: int = 4) -> str:
            return str(k)

        tr = await registry.call(ToolCall(id="a", name="t", arguments='{"k": 99}'))
        self.assertFalse(tr.ok)
        self.assertIn("参数校验失败", tr.output)

    async def test_missing_required(self):
        tr = await self.registry.call(ToolCall(id="a", name="calculate", arguments="{}"))
        self.assertFalse(tr.ok)
        self.assertIn("参数校验失败", tr.output)

    async def test_tool_raising_becomes_error_string(self):
        """工具抛异常 -> ok=False + 可读错误，绝不向上抛。"""
        registry = Registry()

        @registry.tool("boom", "会炸的工具")
        async def boom() -> str:
            raise ValueError("炸了")

        tr = await registry.call(ToolCall(id="a", name="boom", arguments="{}"))
        self.assertFalse(tr.ok)
        self.assertIn("ValueError", tr.output)
        self.assertIn("炸了", tr.output)

    async def test_bad_expression_is_error_not_crash(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="calculate", arguments='{"expr":"1/0"}'))
        self.assertFalse(tr.ok)
        self.assertIn("除数为 0", tr.output)

    async def test_truncation(self):
        registry = Registry()

        @registry.tool("big", "返回超长文本")
        async def big() -> str:
            return "x" * 10_000

        tr = await registry.call(ToolCall(id="a", name="big", arguments="{}"))
        self.assertTrue(tr.ok)
        self.assertLess(len(tr.output), 4_500)
        self.assertIn("已截断", tr.output)

    async def test_none_output(self):
        registry = Registry()

        @registry.tool("silent", "不返回内容")
        async def silent() -> None:
            return None

        tr = await registry.call(ToolCall(id="a", name="silent", arguments="{}"))
        self.assertTrue(tr.ok)
        self.assertEqual(tr.output, "(工具没有返回内容)")

    async def test_dict_output_is_json_text(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="word_count", arguments='{"text":"a b a"}'))
        self.assertTrue(tr.ok)
        self.assertTrue(tr.output.startswith("{"))
        self.assertIn('"words": 3', tr.output)

    async def test_duplicate_name_rejected(self):
        registry = Registry()

        @registry.tool("dup", "第一个")
        async def first() -> str:
            return "1"

        with self.assertRaises(ValueError):
            @registry.tool("dup", "第二个")
            async def second() -> str:
                return "2"


class TestAddRaw(unittest.IsolatedAsyncioTestCase):
    """M5 的 MCP 工具走这条路径：直接给 JSON Schema，没有 pydantic 模型。"""

    async def test_raw_schema(self):
        registry = Registry()
        schema = {"type": "object", "properties": {"text": {"type": "string"}},
                  "required": ["text"]}
        captured = {}

        async def fn(**kwargs) -> str:
            captured.update(kwargs)
            return "ok"

        registry.add_raw("external_echo", "外部工具", schema, fn, source="mcp")

        self.assertEqual(registry.schemas()[0]["function"]["parameters"], schema)
        tr = await registry.call(
            ToolCall(id="a", name="external_echo", arguments='{"text":"hi"}'))
        self.assertTrue(tr.ok)
        self.assertEqual(captured, {"text": "hi"})
        self.assertEqual(tr.source, "mcp")


if __name__ == "__main__":
    unittest.main()
