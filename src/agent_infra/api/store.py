"""进程内的 Run 结果存储（M6）。

为什么需要它：SSE 是单向流，客户端拿到 `result` 事件后如果还想再查一次详情
（刷新页面、排查问题），必须有一个按 run_id 取回结果的入口。

第一版刻意用内存 + LRU 上限：够用、无依赖、不会越攒越大。
真正的生产实现应该换 Redis/DB —— 这也顺便说明"为什么内存方案在多 worker 下会失效"。
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any, Optional


class RunStore:
    def __init__(self, max_items: int = 200) -> None:
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max = max_items

    def put(self, record: dict[str, Any]) -> None:
        run_id = record.get("run_id")
        if not run_id:
            return
        record = {**record, "stored_at": time.time()}
        self._items[run_id] = record
        self._items.move_to_end(run_id)
        while len(self._items) > self._max:
            self._items.popitem(last=False)        # 淘汰最旧的

    def get(self, run_id: str) -> Optional[dict[str, Any]]:
        record = self._items.get(run_id)
        if record is not None:
            self._items.move_to_end(run_id)
        return record

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """最近若干次运行的摘要，用于 /runs 列表和简易看板。"""
        items = list(self._items.values())[-limit:]
        return [
            {
                "run_id": r.get("run_id"),
                "input": (r.get("user_input") or "")[:60],
                "stop_reason": r.get("stop_reason"),
                "steps": len(r.get("steps") or []),
                "latency_ms": r.get("latency_ms"),
                "tokens": (r.get("usage") or {}).get("total"),
            }
            for r in reversed(items)
        ]

    def __len__(self) -> int:
        return len(self._items)
