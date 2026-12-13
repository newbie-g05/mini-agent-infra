"""评测框架测试：判分逻辑与指标计算必须自己可靠，否则测出来的是噪声。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_infra.eval.metrics import (Case, Report, judge, load_cases,
                                      percentile)
from agent_infra.types import RunResult, Step, StopReason, ToolCall, Usage


def make_result(tools: list[str], final: str | None,
                stop: StopReason = StopReason.FINAL,
                steps: int | None = None, tokens: int = 100,
                latency_ms: int = 500) -> RunResult:
    r = RunResult(user_input="x", final=final, stop_reason=stop,
                  latency_ms=latency_ms, usage=Usage(tokens, 0))
    count = steps if steps is not None else max(1, len(tools))
    for i in range(count):
        names = tools if i == 0 else []
        r.steps.append(Step(index=i,
                            tool_calls=[ToolCall(id=f"c{i}-{j}", name=n)
                                        for j, n in enumerate(names)],
                            tool_results=[]))
    return r


class TestPercentile(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(percentile([1, 2, 3, 4, 5], 50), 3)
        self.assertEqual(percentile([10], 95), 10)
        self.assertEqual(percentile([], 95), 0.0)

    def test_p95_tail(self):
        data = list(range(1, 101))          # 1..100
        self.assertAlmostEqual(percentile(data, 95), 95.05, places=2)

    def test_unsorted_input(self):
        self.assertEqual(percentile([5, 1, 3], 50), 3)


class TestLoadCases(unittest.TestCase):
    def test_parse_string_and_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cases.jsonl"
            p.write_text(
                '{"id":"a","input":"问1","expect_tool":"x","expect_contains":"单字符串"}\n'
                '{"id":"b","input":"问2","expect_tool":null,"expect_contains":["a","b"],'
                '"tags":["t1"]}\n'
                '\n// 注释行\n',
                encoding="utf-8")
            cases = load_cases(p)
            self.assertEqual(len(cases), 2)
            self.assertEqual(cases[0].expect_contains, ["单字符串"])
            self.assertEqual(cases[1].tags, ["t1"])
            self.assertIsNone(cases[1].expect_tool)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_cases("不存在的.jsonl")


class TestJudge(unittest.TestCase):
    def test_pass(self):
        case = Case(id="a", input="q", expect_tool="calculate",
                    expect_contains=["11"])
        r = make_result(["calculate"], "结果是 11")
        cr = judge(case, r)
        self.assertTrue(cr.passed)
        self.assertEqual(cr.reason(), "ok")

    def test_wrong_tool(self):
        case = Case(id="a", input="q", expect_tool="calculate")
        cr = judge(case, make_result(["search_docs"], "答案"))
        self.assertFalse(cr.tool_ok)
        self.assertIn("工具不符", cr.reason())

    def test_missing_tool_call(self):
        case = Case(id="a", input="q", expect_tool="calculate")
        cr = judge(case, make_result([], "我直接算出来了"))
        self.assertFalse(cr.tool_ok)

    def test_should_not_call_tools(self):
        case = Case(id="a", input="hi", expect_tool=None, expect_contains=[])
        self.assertTrue(judge(case, make_result([], "你好")).passed)
        # 不该调工具却调了 -> 过度调用，必须判失败
        self.assertFalse(judge(case, make_result(["search_docs"], "你好")).passed)

    def test_answer_contains_is_case_insensitive(self):
        case = Case(id="a", input="q", expect_tool="calculate",
                    expect_contains=["stop_reason"])
        self.assertTrue(judge(case, make_result(["calculate"], "看 STOP_REASON 字段")).answer_ok)

    def test_multiple_expect_contains_all_required(self):
        case = Case(id="a", input="q", expect_contains=["甲", "乙"])
        self.assertFalse(judge(case, make_result([], "只有甲")).answer_ok)
        self.assertTrue(judge(case, make_result([], "甲和乙都有")).answer_ok)

    def test_none_final(self):
        case = Case(id="a", input="q", expect_tool="calculate",
                    expect_contains=["11"])
        cr = judge(case, make_result(["calculate"], None,
                                     stop=StopReason.MAX_STEPS))
        self.assertFalse(cr.answer_ok)
        self.assertEqual(cr.stop_reason, "max_steps")


class TestReport(unittest.TestCase):
    def _report(self) -> Report:
        cases = [
            Case(id="1", input="q1", expect_tool="calculate", expect_contains=["11"]),
            Case(id="2", input="q2", expect_tool="calculate"),
            Case(id="3", input="q3", expect_tool=None),
            Case(id="4", input="q4", expect_tool="search_docs", tags=["doc"]),
        ]
        results = [
            judge(cases[0], make_result(["calculate"], "等于 11", steps=2,
                                        tokens=200, latency_ms=1000)),
            judge(cases[1], make_result(["search_docs"], "错工具")),      # 工具错
            judge(cases[2], make_result([], "你好")),                     # 通过
            judge(cases[3], make_result([], "没用工具")),                 # 漏调用
        ]
        return Report(model="m", results=results,
                      started_at="2026-01-01T00:00:00", duration_s=1.5)

    def test_metrics(self):
        m = self._report().metrics
        self.assertEqual(m["n"], 4)
        self.assertEqual(m["pass_rate"], 0.5)
        self.assertEqual(m["tool_accuracy"], 0.5)
        self.assertEqual(m["avg_steps"], 1.25)          # (2+1+1+1)/4
        self.assertEqual(m["under_call"], 2)   # 用例2工具选错、用例4漏调用
        self.assertEqual(m["over_call"], 0)
        self.assertEqual(m["total_tokens"], 500)        # 200 + 100*3

    def test_over_call_counted(self):
        case = Case(id="1", input="hi", expect_tool=None)
        r = Report(model="m", results=[judge(case, make_result(["word_count"], "hi"))])
        self.assertEqual(r.metrics["over_call"], 1)

    def test_by_tag(self):
        tags = self._report().by_tag()
        self.assertIn("doc", tags)
        self.assertEqual(tags["doc"]["n"], 1)
        self.assertEqual(tags["untagged"]["n"], 3)

    def test_markdown_contains_key_sections(self):
        md = self._report().to_markdown()
        self.assertIn("通过率", md)
        self.assertIn("工具选择准确率", md)
        self.assertIn("未通过用例", md)

    def test_json_serializable(self):
        payload = self._report().to_json()
        text = json.dumps(payload, ensure_ascii=False)     # 不能有不可序列化对象
        self.assertIn("pass_rate", text)
        self.assertEqual(len(payload["cases"]), 4)


if __name__ == "__main__":
    unittest.main()
