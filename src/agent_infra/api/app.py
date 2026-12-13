"""FastAPI 服务化 + SSE 事件流（M6）。

四个接口：
    GET  /               最小前端（80 行 HTML，用来演示流式效果，不做 UI 工程）
    GET  /health         健康检查：状态、模型、已注册工具
    POST /runs           同步跑一轮，返回完整结果（含每步工具与 token）
    POST /runs/stream    SSE 流式：边跑边推进度事件，最后补一条 result
    GET  /runs/{run_id}  按 id 取回结果（刷新页面后还能查）
    GET  /runs           最近若干次运行摘要

两个刻意做的工程细节：
1. **断连即停**：SSE 生成器在 finally 里 set 取消事件，运行时会在下一步开始前退出，
   不会出现"用户已经关页面、服务端还在烧 token"。
2. **可注入依赖**：`create_app(llm=..., registry=...)` 让测试可以塞一个离线假模型进来，
   不需要 API key 也能测 HTTP 层。
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..llm import DeepSeekLLM, LLM
from ..rag.paths import project_root
from ..registry import Registry
from ..runtime import Runtime
from ..tools import build_registry
from ..trace import TraceWriter
from ..types import RunConfig
from .store import RunStore

STATIC_DIR = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    input: str = Field(min_length=1, max_length=4000, description="用户问题")
    max_steps: Optional[int] = Field(None, ge=1, le=20, description="覆盖最大步数")
    system_prompt: Optional[str] = Field(None, max_length=4000, description="覆盖系统提示词")


def create_app(
    *,
    llm: Optional[LLM] = None,
    registry: Optional[Registry] = None,
    tracer=None,
    cfg: Optional[RunConfig] = None,
    store: Optional[RunStore] = None,
) -> FastAPI:
    app = FastAPI(title="mini-agent-infra", version="0.1.0",
                  description="从零手写的 LLM Agent 运行时（HTTP + SSE）")

    state: dict[str, Any] = {
        "llm": llm,
        "registry": registry if registry is not None else build_registry(),
        "tracer": tracer,
        "cfg": cfg or RunConfig(),
    }
    runs = store or RunStore()

    def get_llm() -> LLM:
        if state["llm"] is None:
            try:
                state["llm"] = DeepSeekLLM(max_retries=2)
            except RuntimeError as e:            # 缺少 API key
                raise HTTPException(status_code=503, detail=str(e)) from e
        return state["llm"]

    def make_runtime(req: Optional[RunRequest] = None) -> Runtime:
        base = state["cfg"]
        cfg = RunConfig(
            max_steps=(req.max_steps if req and req.max_steps else base.max_steps),
            run_timeout_s=base.run_timeout_s,
            tool_timeout_s=base.tool_timeout_s,
            token_budget=base.token_budget,
        )
        return Runtime(
            llm=get_llm(),
            registry=state["registry"],
            cfg=cfg,
            tracer=state["tracer"],
            system_prompt=(req.system_prompt if req and req.system_prompt else None),
        )

    # ------------------------------------------------------------------ 基础

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        page = STATIC_DIR / "index.html"
        if not page.exists():                    # pragma: no cover
            raise HTTPException(404, "前端页面缺失")
        return FileResponse(page)

    @app.get("/health")
    async def health() -> dict:
        llm = state["llm"]
        return {
            "status": "ok",
            "model": getattr(llm, "model", os.environ.get("MODEL", "deepseek-chat")),
            "tools": sorted(state["registry"].names()),
            "runs_stored": len(runs),
        }

    # ------------------------------------------------------------------ 同步

    @app.post("/runs")
    async def create_run(req: RunRequest) -> JSONResponse:
        runtime = make_runtime(req)
        result = await runtime.run(req.input)
        record = result.to_dict()
        runs.put(record)
        return JSONResponse(record)

    # ------------------------------------------------------------------ 流式

    @app.post("/runs/stream")
    async def stream_run(req: RunRequest, request: Request) -> StreamingResponse:
        runtime = make_runtime(req)
        cancel = asyncio.Event()

        async def event_source():
            try:
                async for event in runtime.stream(req.input, cancel=cancel):
                    if await request.is_disconnected():
                        cancel.set()
                        break
                    yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                    if event.get("event") == "result" and isinstance(event.get("result"), dict):
                        runs.put(event["result"])
                yield "data: [DONE]\n\n"
            finally:
                # 断连即停：客户端走了就别再烧 token
                cancel.set()

        return StreamingResponse(
            event_source(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ 查询

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str) -> JSONResponse:
        record = runs.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"没有这个 run：{run_id}")
        return JSONResponse(record)

    @app.get("/runs")
    async def list_runs(limit: int = 20) -> dict:
        return {"items": runs.recent(limit=min(max(limit, 1), 100))}

    return app


def build_default_app() -> FastAPI:
    """给 uvicorn 用：`uvicorn agent_infra.api.app:app`。

    这里负责加载 .env —— 用 `uvicorn ...` 直接起服务时，不会走 demo.py 的 load_dotenv()，
    漏掉这一步的典型症状就是 /health 正常、一提问就 503「缺少 API key」。
    """
    from dotenv import load_dotenv

    load_dotenv(project_root() / ".env")
    tracer = TraceWriter(project_root() / "traces")
    return create_app(tracer=tracer)


app = build_default_app()
