"""Trace：把一轮 Run 里发生的每件事按时间顺序落到 JSONL。

为什么值得单独一层：
- 出问题时你能回答"第几步、哪个工具、多久、返回了什么"；
- 能统计平均步数、P95 延迟、被 max_steps 截断的比例；
- 面试里"你怎么定位线上问题"的答案就来自这里。

每个事件一行 JSON，方便 tail / grep / jq。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional


class TraceWriter:
    """把事件写入 traces/<run_id>.jsonl。"""

    def __init__(self, directory: str | Path = "traces", enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.enabled = enabled
        self._handles: dict[str, Any] = {}
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def emit(self, run_id: str, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        record = {"run_id": run_id, "ts": round(time.time(), 3), "event": event, **fields}
        handle = self._handle(run_id)
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        handle.flush()          # 本地开发直接刷盘，崩了也不丢

    def _handle(self, run_id: str):
        handle = self._handles.get(run_id)
        if handle is None:
            handle = (self.directory / f"{run_id}.jsonl").open("a", encoding="utf-8")
            self._handles[run_id] = handle
        return handle

    def close(self) -> None:
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles.clear()

    def path_of(self, run_id: str) -> Optional[Path]:
        p = self.directory / f"{run_id}.jsonl"
        return p if p.exists() else None

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class NullTracer:
    """什么都不做，用于测试或关闭 trace。"""

    def emit(self, run_id: str, event: str, **fields: Any) -> None:
        return None

    def close(self) -> None:
        return None

    def path_of(self, run_id: str) -> None:
        return None
