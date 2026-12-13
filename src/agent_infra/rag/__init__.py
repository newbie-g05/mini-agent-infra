"""RAG 子包：加载 -> 切块 -> 建索引 -> 检索。

对外只需要两个入口：
    Index.build(docs) / Index.load(path) / Index.search(query, k)
    load_documents(dir)
其余都是内部实现细节。
"""

from .chunker import Chunk, split_document
from .index import Hit, Index
from .loader import load_documents
from .paths import DEFAULT_DOCS_DIR, DEFAULT_INDEX_PATH, project_root
from .tokenizer import tokenize

__all__ = [
    "Chunk", "split_document",
    "Hit", "Index",
    "load_documents",
    "DEFAULT_DOCS_DIR", "DEFAULT_INDEX_PATH", "project_root",
    "tokenize",
]
