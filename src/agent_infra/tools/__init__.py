"""内置工具集合。

新增一个工具只需两步：
1. 新建 `tools/xxx.py`，里面写一个 `register(registry)`；
2. 在下面的 `build_registry()` 里加一行。

运行时（runtime.py）完全不用改 —— 这就是注册表的价值。
"""

from __future__ import annotations

from ..registry import Registry
from . import calculator, rag, text, web

__all__ = ["build_registry", "calculator", "rag", "text", "web"]


def build_registry(with_rag: bool = True) -> Registry:
    """带全部内置工具的注册表。

    with_rag=False 时不注册 search_docs —— 评测里"不该调工具"的用例
    需要一个"没有检索能力"的对照，测试里也常用它来隔离。
    """
    registry = Registry()
    calculator.register(registry)   # calculate
    web.register(registry)          # city2latlon, get_weather
    text.register(registry)         # word_count
    if with_rag:
        rag.register(registry)      # search_docs
    return registry
