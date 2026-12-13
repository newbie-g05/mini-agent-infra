"""agent_infra —— 最小可用的 AI Agent Infra（M2 + M3）。

模块地图：
    types.py     数据对象（RunConfig / RunResult / Step / StopReason ...）
    registry.py  工具注册表 + 安全执行（永不抛异常）
    llm.py       模型网关（OpenAI 兼容端点，含重试）
    runtime.py   主循环 + 四道刹车 + trace 埋点
    trace.py     事件落 JSONL
    testing.py   离线假模型（写测试用）
    tools/       内置工具
    demo.py      演示入口（联网 / 离线两种模式）

历史文件保留：react0.py、main.py 是 M1 的手写 ReAct 版本，留作对比，不参与本包运行。
"""

from .llm import DeepSeekLLM, LLM
from .registry import Registry, Tool
from .runtime import DEFAULT_SYSTEM_PROMPT, Runtime
from .tools import build_registry
from .trace import NullTracer, TraceWriter
from .types import (ModelReply, RunConfig, RunResult, Step, StopReason,
                    ToolCall, ToolResult, Usage)

__all__ = [
    "DeepSeekLLM", "LLM",
    "Registry", "Tool",
    "Runtime", "DEFAULT_SYSTEM_PROMPT", "RunConfig",
    "build_registry",
    "TraceWriter", "NullTracer",
    "ModelReply", "RunResult", "Step", "StopReason",
    "ToolCall", "ToolResult", "Usage",
]
