"""运行时内部流转的所有数据类型。

设计原则：这里的每个类都只装数据，不含业务逻辑。
Runtime / Registry / LLM 之间通过它们传递，这样任何一层都能被替换（比如测试用的假模型）。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum


class StopReason(str, Enum):
    """一轮 Run 为什么结束。显式建模它，才能统计"有多少次是被截断的"。"""

    FINAL = "final"            # 模型给出了最终答案
    MAX_STEPS = "max_steps"    # 达到步数上限（大概率是 prompt 或工具描述有问题）
    TIMEOUT = "timeout"        # 整轮总超时
    BUDGET = "budget"          # token 预算耗尽
    CANCEL = "cancel"          # 被外部取消
    ERROR = "error"            # 意外异常


@dataclass
class Usage:
    """token 用量。所有层的用量都汇总到 RunResult.usage。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


@dataclass
class ToolCall:
    """模型"想要"调用一个工具。注意 arguments 是原始 JSON 字符串，可能是非法的。"""

    id: str
    name: str
    arguments: str = ""


@dataclass
class ToolResult:
    """工具执行结果。output 永远是非空字符串——因为它要直接喂回给模型。"""

    call_id: str
    name: str
    ok: bool
    output: str
    latency_ms: int = 0
    source: str = "builtin"


@dataclass
class ModelReply:
    """模型一次回复的归一化结果（脱离 openai SDK 的对象结构）。"""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0


@dataclass
class Step:
    """一步 = 一次模型调用（+ 它要求的工具执行）。"""

    index: int
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0


@dataclass
class RunConfig:
    """一次 Run 的所有"刹车"。这些默认值是保守的，线上应当按业务调。"""

    max_steps: int = 8             # 最多几轮"思考-调用"
    run_timeout_s: float = 90.0    # 整轮总超时（秒）
    tool_timeout_s: float = 15.0   # 单个工具超时（秒）
    token_budget: int = 60_000     # 整轮 token 预算
    model_max_tokens: int = 1024   # 单次回复最大 token，避免模型话痨


@dataclass
class RunResult:
    """一轮 Run 的完整结果，是唯一对外的返回对象。"""

    run_id: str = field(default_factory=lambda: "r_" + uuid.uuid4().hex[:8])
    user_input: str = ""
    steps: list[Step] = field(default_factory=list)
    final: str | None = None
    stop_reason: StopReason = StopReason.MAX_STEPS
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        """序列化成可直接 JSON 化的结构（M6 的 HTTP 层用）。"""
        return {
            "run_id": self.run_id,
            "user_input": self.user_input,
            "final": self.final,
            "stop_reason": self.stop_reason.value,
            "steps": [
                {
                    "index": s.index,
                    "content": s.content,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in s.tool_calls
                    ],
                    "tool_results": [
                        {
                            "call_id": tr.call_id,
                            "name": tr.name,
                            "ok": tr.ok,
                            "output": tr.output,
                            "latency_ms": tr.latency_ms,
                            "source": tr.source,
                        }
                        for tr in s.tool_results
                    ],
                    "usage": {
                        "prompt_tokens": s.usage.prompt_tokens,
                        "completion_tokens": s.usage.completion_tokens,
                    },
                    "latency_ms": s.latency_ms,
                }
                for s in self.steps
            ],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total": self.usage.total,
            },
            "latency_ms": self.latency_ms,
            "error": self.error,
        }

    def summary(self) -> str:
        parts = [
            f"run_id={self.run_id}",
            f"stop_reason={self.stop_reason.value}",
            f"steps={len(self.steps)}",
            f"tokens={self.usage.total}(p{self.usage.prompt_tokens}+c{self.usage.completion_tokens})",
            f"latency={self.latency_ms}ms",
        ]
        out = " | ".join(parts)
        if self.error:
            out += f"\nerror: {self.error}"
        return out
