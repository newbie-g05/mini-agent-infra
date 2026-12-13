"""评测运行器：跑固定用例集，输出可对比的指标。

用法（在项目根目录）：
    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe -m agent_infra.eval.runner                # 跑全部 20 条
    .venv\\Scripts\\python.exe -m agent_infra.eval.runner --limit 3       # 先跑 3 条试水
    .venv\\Scripts\\python.exe -m agent_infra.eval.runner --skip-tag network
    .venv\\Scripts\\python.exe -m agent_infra.eval.runner --min-tool-acc 0.9

为什么这件事值得做：改 prompt / 换模型 / 加工具之后，
你需要一个**不依赖感觉**的对比基准，否则永远说不清"到底变好没有"。
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from ..llm import DeepSeekLLM
from ..rag.paths import project_root
from ..runtime import Runtime
from ..tools import build_registry
from ..trace import TraceWriter
from ..types import RunConfig
from .metrics import Report, judge, load_cases

DEFAULT_CASES = project_root() / "eval" / "cases.jsonl"
DEFAULT_OUT_DIR = project_root() / "eval" / "reports"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent_infra.eval.runner", description="跑评测集")
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（试水用，省钱）")
    p.add_argument("--skip-tag", action="append", default=[],
                   help="跳过带该标签的用例，可重复，例如 --skip-tag network")
    p.add_argument("--only-tag", action="append", default=[])
    p.add_argument("--model", default=None, help="覆盖模型名")
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--min-tool-acc", type=float, default=0.0)
    p.add_argument("--min-answer-acc", type=float, default=0.0)
    p.add_argument("--quiet", action="store_true")
    return p


async def run_cases(cases, args, runtime: Runtime) -> Report:
    started = time.perf_counter()
    results = []
    total = len(cases)

    for i, case in enumerate(cases, start=1):
        t0 = time.perf_counter()
        result = await runtime.run(case.input)
        cr = judge(case, result)
        results.append(cr)

        if not args.quiet:
            flag = "PASS" if cr.passed else "FAIL"
            took = time.perf_counter() - t0
            print(f"[{i:>2}/{total}] {case.id:<5} {flag}  "
                  f"steps={cr.steps} {took:5.1f}s tok={cr.tokens:>5}  {case.input[:34]}")
            if not cr.passed:
                print(f"        -> {cr.reason()}")
                print(f"        -> final: {cr.final[:100]}")

    return Report(
        model=getattr(runtime.llm, "model", args.model or "unknown"),
        results=results,
        started_at=_dt.datetime.now().isoformat(timespec="seconds"),
        duration_s=time.perf_counter() - started,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv(project_root() / ".env")     # 读 DEEPSEEK_API_KEY

    cases = load_cases(args.cases)
    if args.only_tag:
        cases = [c for c in cases if set(c.tags) & set(args.only_tag)]
    if args.skip_tag:
        cases = [c for c in cases if not (set(c.tags) & set(args.skip_tag))]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("[error] 过滤后没有用例可跑")
        return 2

    tracer = TraceWriter(project_root() / "eval" / "traces")
    runtime = Runtime(
        llm=DeepSeekLLM(model=args.model, max_retries=2),
        registry=build_registry(),
        cfg=RunConfig(max_steps=args.max_steps, tool_timeout_s=15.0, token_budget=60_000),
        tracer=tracer,
    )

    print(f"用例 {len(cases)} 条，模型 {runtime.llm.model}\n")
    report = asyncio.run(run_cases(cases, args, runtime))
    tracer.close()

    markdown = report.to_markdown()
    print("\n" + markdown)

    out = args.out or (DEFAULT_OUT_DIR / f"{_dt.datetime.now():%Y%m%d-%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_json(), ensure_ascii=False, indent=1),
                   encoding="utf-8")
    md_path = out.with_suffix(".md")
    md_path.write_text(markdown, encoding="utf-8")
    print(f"报告已保存：{out}")
    print(f"           {md_path}")

    m = report.metrics
    failed_gate = False
    if m["tool_accuracy"] < args.min_tool_acc:
        print(f"[gate] 工具选择准确率 {m['tool_accuracy']:.1%} < 阈值 {args.min_tool_acc:.1%}")
        failed_gate = True
    if m["answer_accuracy"] < args.min_answer_acc:
        print(f"[gate] 答案包含率 {m['answer_accuracy']:.1%} < 阈值 {args.min_answer_acc:.1%}")
        failed_gate = True
    return 1 if failed_gate else 0


if __name__ == "__main__":
    sys.exit(main())
