"""search_docs 工具：把 RAG 注册成一个**工具**，而不是硬编码流程。

这是 M4 唯一的设计决定，也是和"传统 RAG 流水线"的分水岭：

    传统做法： 用户问题 -> 一定先检索 -> 拼 prompt -> 生成
    本项目的做法：把检索交给模型决定 —— 该不该查、查什么、查几次、要不要换词重查

好处：
- "你好"这类问题不会白白检索一轮（省 token、省延迟）；
- 检索结果不理想时，模型可以自己改写 query 再查一次；
- 同一个 Agent 里可以同时有多个知识源（不同 index、不同 collection）。

关键点：工具描述必须写"**什么时候该用**"，而不只是"它是什么"——
模型选不选这个工具，几乎全靠 description。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from ..rag.index import Index
from ..rag.loader import load_documents
from ..rag.paths import DEFAULT_DOCS_DIR, DEFAULT_INDEX_PATH
from ..registry import Registry

MAX_EXCERPT_CHARS = 700        # 单条摘录上限，防止几条命中就把上下文塞满

_lock = threading.Lock()
_cache: dict[str, Index] = {}


class SearchArgs(BaseModel):
    query: str = Field(description="检索用的自然语言问题或关键词，越具体越好。不要传整个原始问题")
    k: int = Field(4, ge=1, le=10, description="返回几条最相关的片段")


def load_or_build_index(
    index_path: Path = DEFAULT_INDEX_PATH,
    docs_dir: Path = DEFAULT_DOCS_DIR,
) -> Index:
    """优先读已建好的索引；没有就从 docs/ 现场构建（并落盘）。

    这样第一次跑 demo 不需要你先执行什么命令，体验更顺；
    之后想强制重建，跑 `python -m agent_infra.rag.cli ingest`。
    """
    key = str(index_path)
    with _lock:
        if key in _cache:
            return _cache[key]

        if index_path.exists():
            index = Index.load(index_path)
        else:
            if not docs_dir.exists():
                raise FileNotFoundError(
                    f"知识库不存在：{index_path}，文档目录也不存在：{docs_dir}"
                )
            docs = load_documents(docs_dir)
            index = Index.build(docs)
            index.save(index_path)

        _cache[key] = index
        return index


def reset_cache() -> None:
    """测试用：清掉索引缓存。"""
    with _lock:
        _cache.clear()


def format_hits(index: Index, hits, max_chars: int = MAX_EXCERPT_CHARS) -> str:
    """把检索结果整理成模型好读、也方便它引用编号的格式。"""
    if not hits:
        return ("未检索到相关内容。可以换一种说法再检索一次，"
                "或直接说明知识库中没有这块信息。")
    blocks = []
    for i, hit in enumerate(hits, start=1):
        text = hit.chunk.text.strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        blocks.append(f"[{i}] 来源{hit.chunk.cite}\n{text}")
    blocks.append("请在回答中用 [1][2] 这样的编号标注引用了哪一条。")
    return "\n\n".join(blocks)


def register(registry: Registry, index: Optional[Index] = None) -> None:
    @registry.tool(
        "search_docs",
        "在项目知识库中检索资料片段。凡是问本项目怎么实现、某个概念的定义、"
        "文档里写过的内容，都必须先调用本工具；闲聊或纯计算不需要调用",
        SearchArgs,
    )
    async def search_docs(query: str, k: int = 4) -> str:
        idx = index or load_or_build_index()
        hits = idx.search(query, k=k)
        return format_hits(idx, hits)
