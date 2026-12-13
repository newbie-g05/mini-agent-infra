"""评测指标：把"感觉变好了"变成"一个能对比的数字"。

核心指标只有三个，先别贪多：
1. **工具选择准确率**：该调的调了、不该调的没调。
2. **答案包含率**：最终答案里是否包含关键事实。
3. **通过率**：上面两条同时满足。

辅助指标（用来看趋势，不用来卡线）：平均步数、P95 延迟、平均 token、停止原因分布。

为什么 `expect_tool: null` 的用例最重要：
大部分Agent只会"该调工具时调工具"，而在"不该调"时仍然强行检索/计算。
这种过度调用既浪费 token，又引入噪声，是最常见的质量问题。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from ..types import RunResult


@dataclass
class Case:
    id: str
    input: str
    expect_tool: Optional[str] = None
    expect_contains: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Case":
        contains = d.get("expect_contains") or []
        if isinstance(contains, str):        # 允许写单个字符串
            contains = [contains]
        return cls(
            id=str(d.get("id")),
            input=d["input"],
            expect_tool=d.get("expect_tool"),
            expect_contains=list(contains),
            tags=list(d.get("tags") or []),
        )


@dataclass
class CaseResult:
    case: Case
    called_tools: list[str]
    final: str
    stop_reason: str
    steps: int
    latency_ms: int
    tokens: int
    tool_ok: bool
    answer_ok: bool
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        return self.tool_ok and self.answer_ok

    def reason(self) -> str:
        if self.passed:
            return "ok"
        parts = []
        if not self.tool_ok:
            expect = self.case.expect_tool if self.case.expect_tool else "不调用工具"
            parts.append(f"工具不符（期望 {expect}，实际 {self.called_tools or '无'}）")
        if not self.answer_ok:
            parts.append(f"答案缺少 {self.case.expect_contains}")
        if self.error:
            parts.append(self.error)
        return "；".join(parts)


def load_cases(path: str | Path) -> list[Case]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"用例文件不存在：{p}")
    cases = []
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            cases.append(Case.from_dict(json.loads(line)))
        except json.JSONDecodeError as e:
            raise ValueError(f"{p} 第 {line_no} 行不是合法 JSON：{e}") from e
    return cases


def all_tools_called(result: RunResult) -> list[str]:
    return [call.name for step in result.steps for call in step.tool_calls]


def judge(case: Case, result: RunResult) -> CaseResult:
    called = all_tools_called(result)
    if case.expect_tool is None:
        tool_ok = len(called) == 0                 # 不该调用任何工具
    else:
        tool_ok = case.expect_tool in called

    final_lower = (result.final or "").lower()
    answer_ok = all(s.lower() in final_lower for s in case.expect_contains)

    return CaseResult(
        case=case,
        called_tools=called,
        final=result.final or "",
        stop_reason=result.stop_reason.value,
        steps=len(result.steps),
        latency_ms=result.latency_ms,
        tokens=result.usage.total,
        tool_ok=tool_ok,
        answer_ok=answer_ok,
        error=result.error,
    )


def percentile(values: Iterable[float], p: float) -> float:
    """线性插值分位数。P95 用来抓长尾，比平均值更能反映体验。"""
    data = sorted(values)
    if not data:
        return 0.0
    if len(data) == 1:
        return float(data[0])
    rank = (len(data) - 1) * (p / 100.0)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return float(data[int(rank)])
    return float(data[low] + (data[high] - data[low]) * (rank - low))


@dataclass
class Report:
    model: str
    results: list[CaseResult] = field(default_factory=list)
    started_at: str = ""
    duration_s: float = 0.0

    # -------------------------------------------------------------- 指标

    @property
    def metrics(self) -> dict[str, Any]:
        n = len(self.results)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "tool_accuracy": round(sum(r.tool_ok for r in self.results) / n, 4),
            "answer_accuracy": round(sum(r.answer_ok for r in self.results) / n, 4),
            "pass_rate": round(sum(r.passed for r in self.results) / n, 4),
            "avg_steps": round(sum(r.steps for r in self.results) / n, 2),
            "p95_latency_ms": round(percentile([r.latency_ms for r in self.results], 95), 1),
            "avg_latency_ms": round(sum(r.latency_ms for r in self.results) / n, 1),
            "avg_tokens": round(sum(r.tokens for r in self.results) / n, 1),
            "total_tokens": sum(r.tokens for r in self.results),
            "stop_reasons": dict(Counter(r.stop_reason for r in self.results)),
            "over_call": sum(1 for r in self.results
                             if r.case.expect_tool is None and r.called_tools),
            "under_call": sum(1 for r in self.results
                              if r.case.expect_tool and r.case.expect_tool not in r.called_tools),
        }

    def by_tag(self) -> dict[str, dict[str, float]]:
        groups: dict[str, list[CaseResult]] = {}
        for r in self.results:
            for tag in (r.case.tags or ["untagged"]):
                groups.setdefault(tag, []).append(r)
        return {
            tag: {
                "n": len(items),
                "pass_rate": round(sum(i.passed for i in items) / len(items), 4),
                "tool_accuracy": round(sum(i.tool_ok for i in items) / len(items), 4),
            }
            for tag, items in sorted(groups.items())
        }

    # -------------------------------------------------------------- 输出

    def to_json(self) -> dict:
        return {
            "model": self.model,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 2),
            "metrics": self.metrics,
            "by_tag": self.by_tag(),
            "cases": [
                {
                    "id": r.case.id,
                    "input": r.case.input,
                    "expect_tool": r.case.expect_tool,
                    "expect_contains": r.case.expect_contains,
                    "tags": r.case.tags,
                    "called_tools": r.called_tools,
                    "final": r.final,
                    "stop_reason": r.stop_reason,
                    "steps": r.steps,
                    "latency_ms": r.latency_ms,
                    "tokens": r.tokens,
                    "tool_ok": r.tool_ok,
                    "answer_ok": r.answer_ok,
                    "passed": r.passed,
                    "reason": r.reason(),
                }
                for r in self.results
            ],
        }

    def to_markdown(self) -> str:
        m = self.metrics
        lines = [
            f"# 评测报告（{self.model}）",
            "",
            f"- 时间：{self.started_at}",
            f"- 用例数：{m['n']}，总耗时：{self.duration_s:.1f}s",
            "",
            "## 总指标",
            "",
            "| 指标 | 数值 | 说明 |",
            "| --- | --- | --- |",
            f"| 通过率 | **{m['pass_rate']:.1%}** | 工具选择 + 答案都对 |",
            f"| 工具选择准确率 | {m['tool_accuracy']:.1%} | 该调调、不该调不调 |",
            f"| 答案包含率 | {m['answer_accuracy']:.1%} | 含关键事实 |",
            f"| 平均步数 | {m['avg_steps']} | 效率 |",
            f"| P95 延迟 | {m['p95_latency_ms']} ms | 长尾体验 |",
            f"| 平均 token | {m['avg_tokens']} | 成本 |",
            f"| 总计 token | {m['total_tokens']} | 本次花费 |",
            f"| 过度调用 | {m['over_call']} | 不该调却调了 |",
            f"| 漏调用 | {m['under_call']} | 该调却没调 |",
            "",
            f"停止原因分布：{m['stop_reasons']}",
            "",
        ]

        tags = self.by_tag()
        if tags:
            lines += ["## 分标签", "", "| 标签 | 用例数 | 通过率 | 工具准确率 |", "| --- | --- | --- | --- |"]
            for tag, v in tags.items():
                lines.append(f"| {tag} | {v['n']} | {v['pass_rate']:.1%} | {v['tool_accuracy']:.1%} |")
            lines.append("")

        failed = [r for r in self.results if not r.passed]
        if failed:
            lines += ["## 未通过用例", ""]
            for r in failed:
                lines.append(f"- `{r.case.id}` {r.case.input}")
                lines.append(f"  - {r.reason()}")
                lines.append(f"  - 实际回答：{r.final[:120]}")
            lines.append("")
        return "\n".join(lines)
