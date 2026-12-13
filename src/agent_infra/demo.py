"""M2 + M3 演示入口。

在项目根目录 B:\\my_project\\Infra 下运行：

    $env:PYTHONPATH = "src"                     # 让 python 找到 src/agent_infra
    .venv\\Scripts\\python.exe -m agent_infra.demo --offline   # 离线：验证四道刹车
    .venv\\Scripts\\python.exe -m agent_infra.demo             # 联网：跑真实问答
    .venv\\Scripts\\python.exe -m agent_infra.demo -q "北京天气怎么样"

离线模式不联网、不花钱，且包含断言 —— 跑通即代表 M3 的停机制全部生效。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

# 允许直接 `python src/agent_infra/demo.py` 也能跑
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

load_dotenv(Path(__file__).resolve().parents[2] / ".env")   # 项目根的 .env

from agent_infra.llm import DeepSeekLLM                      # noqa: E402
from agent_infra.registry import Registry                    # noqa: E402
from agent_infra.runtime import Runtime                      # noqa: E402
from agent_infra.testing import (ScriptedLLM, SlowLLM, multi_tool_reply,  # noqa: E402
                                 text_reply, tool_reply)
from agent_infra.tools import build_registry                 # noqa: E402
from agent_infra.tools import calculator, text               # noqa: E402
from agent_infra.trace import TraceWriter                    # noqa: E402
from agent_infra.types import RunConfig, RunResult           # noqa: E402

QUESTIONS = [
    "北京现在的天气怎么样？温度换成华氏度，保留一位小数。",
    "计算 sqrt(144)+cos(pi) 的值。",
    "统计这句话有几个词：今天 天气 真 不错 今天 天气 好。",
]


def print_result(result: RunResult) -> None:
    print("-" * 70)
    for step in result.steps:
        print(f"[step {step.index}] {step.latency_ms}ms")
        for call, tr in zip(step.tool_calls, step.tool_results):
            flag = "OK  " if tr.ok else "FAIL"
            print(f"   {flag} {call.name}({call.arguments}) -> {tr.output[:110]}")
        if step.content:
            print(f"   content: {step.content[:110]}")
    print(f"FINAL: {result.final!r}")
    print(f"SUMMARY: {result.summary()}")


# ------------------------------------------------------------------ 联网模式

async def run_real(question: str, with_mcp: bool = False) -> RunResult:
    registry = build_registry()
    manager = None
    if with_mcp:
        from agent_infra.mcp import MCPManager

        manager = MCPManager()
        report = await manager.start(registry)
        print(f"[mcp] 动态发现并注册：{report}")

    tracer = TraceWriter("traces")
    runtime = Runtime(
        llm=DeepSeekLLM(max_retries=2),
        registry=registry,
        cfg=RunConfig(max_steps=8, tool_timeout_s=15.0, token_budget=60_000),
        tracer=tracer,
    )
    print(f"\nQ: {question}")
    try:
        result = await runtime.run(question)
        print_result(result)
        trace_path = tracer.path_of(result.run_id)
        print(f"trace: {trace_path}")
        return result
    finally:
        tracer.close()
        if manager is not None:
            await manager.aclose()          # 必须关，否则 server 子进程会残留


# ------------------------------------------------------------------ 离线模式

def offline_registry() -> Registry:
    """只装不联网的工具，保证离线演示 100% 可复现。

    注意这里用的是**真实的** calculate / word_count（它们纯本地计算），
    只是不装 city2latlon / get_weather（会发网络请求）。
    """
    registry = Registry()
    calculator.register(registry)
    text.register(registry)

    class Empty(BaseModel):
        pass

    @registry.tool("slow_task", "故意很慢的工具（验证工具超时）", Empty)
    async def slow_task() -> str:
        await asyncio.sleep(1.0)
        return "做完了但已经超时"

    return registry


async def run_offline() -> int:
    print("=" * 70)
    print("离线演示：不联网、不花钱，验证 M3 的停机制与并行调用")
    print("=" * 70)

    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"   [{'PASS' if cond else 'FAIL'}] {name} {detail}")
        if not cond:
            failures.append(name)

    registry = offline_registry()

    # 1) 正常完成
    llm = ScriptedLLM([
        tool_reply("calculate", '{"expr":"1+1"}', call_id="c1"),
        text_reply("结果是 2。"),
    ])
    r = await Runtime(llm, registry, RunConfig(max_steps=4)).run("算 1+1")
    print("\n[1] 正常完成")
    print_result(r)
    check("stop_reason=final", r.stop_reason.value == "final")
    check("工具被真实执行", r.steps[0].tool_results[0].ok)

    # 2) 死循环 -> max_steps
    llm = ScriptedLLM([tool_reply("calculate", '{"expr":"1+1"}', call_id="l")], repeat_last=True)
    r = await Runtime(llm, registry, RunConfig(max_steps=3)).run("1+1")
    print("\n[2] 模型反复调同一工具")
    print_result(r)
    check("stop_reason=max_steps", r.stop_reason.value == "max_steps")
    check("步数被截断在 3", len(r.steps) == 3)
    check("模型只被调用 3 次", len(llm.calls) == 3)

    # 3) 工具超时 -> 变成观察结果
    llm = ScriptedLLM([tool_reply("slow_task", "{}", call_id="c3"),
                       text_reply("工具超时，我改用估算。")])
    r = await Runtime(llm, registry, RunConfig(max_steps=4, tool_timeout_s=0.2)).run("跑慢任务")
    print("\n[3] 工具超时")
    print_result(r)
    check("工具 ok=False", r.steps[0].tool_results[0].ok is False)
    check("错误含超时信息", "超时" in r.steps[0].tool_results[0].output)
    check("整轮仍然完成", r.stop_reason.value == "final")

    # 4) token 预算
    llm = ScriptedLLM([tool_reply("calculate", '{"expr":"2+2"}', call_id="b")], repeat_last=True)
    r = await Runtime(llm, registry, RunConfig(max_steps=10, token_budget=5)).run("2+2")
    print("\n[4] token 预算耗尽")
    print_result(r)
    check("stop_reason=budget", r.stop_reason.value == "budget")

    # 5) 整轮超时
    r = await Runtime(SlowLLM(1.0), registry, RunConfig(max_steps=3, run_timeout_s=0.2)).run("随便问问")
    print("\n[5] 整轮超时")
    print_result(r)
    check("stop_reason=timeout", r.stop_reason.value == "timeout")

    # 6) 取消
    cancel = asyncio.Event()
    cancel.set()
    r = await Runtime(ScriptedLLM([text_reply("不会被调用")]), registry,
                      RunConfig()).run("hi", cancel=cancel)
    print("\n[6] 外部取消")
    print_result(r)
    check("stop_reason=cancel", r.stop_reason.value == "cancel")

    # 7) 一步内并行两个工具
    llm = ScriptedLLM([
        multi_tool_reply([("calculate", '{"expr":"1+1"}'),
                          ("calculate", '{"expr":"2*3"}')]),
        text_reply("两个结果都拿到了。"),
    ])
    r = await Runtime(llm, registry, RunConfig(max_steps=4)).run("同时算两个")
    print("\n[7] 并行工具调用")
    print_result(r)
    check("一步内执行 2 个工具", len(r.steps[0].tool_results) == 2)

    print("\n" + "=" * 70)
    if failures:
        print(f"失败项：{failures}")
        return 1
    print("全部通过：五道机制（max_steps / timeout / tool_timeout / budget / cancel）+ 并行调用")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agent Infra demo（M2-M7）")
    parser.add_argument("--offline", action="store_true", help="不联网，用假模型验证停机制")
    parser.add_argument("-q", "--question", help="只跑一个问题")
    parser.add_argument("--with-mcp", action="store_true",
                        help="启动 MCP server 子进程并动态接入它的工具")
    args = parser.parse_args(argv)

    if args.offline:
        return asyncio.run(run_offline())

    if args.question:
        asyncio.run(run_real(args.question, with_mcp=args.with_mcp))
        return 0

    async def all_questions() -> None:
        for q in QUESTIONS:
            await run_real(q, with_mcp=args.with_mcp)

    asyncio.run(all_questions())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
