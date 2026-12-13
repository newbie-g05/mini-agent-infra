"""RAG 测试：分词、切块、检索、融合、持久化、工具包装。全部离线。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent_infra.rag.chunker import split_document
from agent_infra.rag.index import Index
from agent_infra.rag.tokenizer import tokenize
from agent_infra.registry import Registry
from agent_infra.tools import rag as rag_tool
from agent_infra.types import ToolCall

DOCS = [
    ("faq.md", """# 刹车机制

我们有四道刹车：max_steps 限制步数，run_timeout_s 限制整轮时间，
tool_timeout_s 限制单个工具，token_budget 限制成本。

# 停止原因

stop_reason 有六种：final、max_steps、timeout、budget、cancel、error。
"""),
    ("rag.md", """# 融合

RRF 只看名次不看分数，避免两个检索器量纲不同导致互相压制。

# 切块

每块上限 400 字符，相邻块重叠 80 字符。
"""),
]


class TestTokenizer(unittest.TestCase):
    def test_chinese_bigram(self):
        self.assertEqual(tokenize("向量检索"), ["向量", "量检", "检索"])

    def test_single_chinese_char(self):
        self.assertEqual(tokenize("好"), ["好"])

    def test_latin_lowercased(self):
        self.assertEqual(tokenize("RRF and BM25"), ["rrf", "and", "bm25"])

    def test_mixed(self):
        self.assertEqual(tokenize("用 RRF 融合"), ["用", "rrf", "融合"])

    def test_empty(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   "), [])


class TestChunker(unittest.TestCase):
    def test_heading_becomes_metadata(self):
        chunks = split_document(
            "# 标题A\n\n第一段内容。\n\n# 标题B\n\n第二段内容。", "x.md")
        headings = [c.heading for c in chunks]
        self.assertIn("标题A", headings)
        self.assertIn("标题B", headings)
        self.assertTrue(all(c.source == "x.md" for c in chunks))

    def test_chunk_size_respected(self):
        text = "\n\n".join(f"这是第{i}段内容，用来测试切块是否按大小切分。" for i in range(30))
        chunks = split_document(text, "big.md", chunk_size=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c.text), 100 + 20 + 10)

    def test_overlap_carries_context(self):
        text = "\n\n".join(f"段落{i}：" + "内容" * 40 for i in range(4))
        chunks = split_document(text, "ov.md", chunk_size=120, overlap=30)
        self.assertGreater(len(chunks), 1)
        # 第二块的开头应该包含上一块的结尾片段
        tail = chunks[0].text[-20:]
        self.assertIn(tail[:10], chunks[1].text)

    def test_no_content_lost(self):
        text = "# 标题\n\n" + "\n\n".join(f"第{i}段" + "字" * 80 for i in range(6))
        chunks = split_document(text, "loss.md", chunk_size=100, overlap=10)
        joined = "".join(c.text for c in chunks)
        for i in range(6):
            self.assertIn(f"第{i}段", joined)

    def test_chunk_ids_unique(self):
        chunks = split_document("# a\n\n" + "内容" * 200, "id.md", chunk_size=100, overlap=10)
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))


class TestIndex(unittest.TestCase):
    def setUp(self):
        self.index = Index.build(DOCS)

    def test_len(self):
        self.assertGreater(len(self.index), 2)

    def test_search_finds_right_document(self):
        hits = self.index.search("RRF 为什么要用量纲", k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.source, "rag.md")

    def test_search_finds_stop_reason(self):
        hits = self.index.search("stop_reason 有哪些取值", k=3)
        self.assertTrue(hits)
        self.assertTrue(any("stop_reason" in h.chunk.text for h in hits))

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.index.search(""), [])
        self.assertEqual(self.index.search("!!! ???"), [])

    def test_bm25_only_mode(self):
        hits = self.index.search("max_steps", k=3, use_vector=False)
        self.assertTrue(hits)
        self.assertTrue(all(h.vec_rank is None for h in hits))
        self.assertEqual(hits[0].bm25_rank, 0)

    def test_k_limit(self):
        self.assertLessEqual(len(self.index.search("刹车 400 字符", k=1)), 1)

    def test_hybrid_scores_have_both_ranks(self):
        hits = self.index.search("token_budget 成本 限制", k=3)
        self.assertTrue(hits)
        self.assertTrue(any(h.bm25_rank is not None for h in hits))
        self.assertTrue(any(h.vec_rank is not None for h in hits))

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunks.json"
            self.index.save(path)
            loaded = Index.load(path)
            self.assertEqual(len(loaded), len(self.index))
            a = [h.chunk.chunk_id for h in self.index.search("RRF 量纲", k=3)]
            b = [h.chunk.chunk_id for h in loaded.search("RRF 量纲", k=3)]
            self.assertEqual(a, b)


class TestSearchDocsTool(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.index = Index.build(DOCS)
        self.registry = Registry()
        rag_tool.register(self.registry, index=self.index)

    async def test_tool_output_has_citation(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="search_docs", arguments='{"query":"RRF 量纲","k":2}'))
        self.assertTrue(tr.ok, tr.output)
        self.assertIn("来源", tr.output)
        self.assertIn("[1]", tr.output)
        self.assertIn("标注引用", tr.output)

    async def test_tool_no_hit_message(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="search_docs", arguments='{"query":"zzzz-不存在-zzzz"}'))
        self.assertTrue(tr.ok)
        self.assertIn("未检索到相关内容", tr.output)

    async def test_k_validation(self):
        tr = await self.registry.call(
            ToolCall(id="a", name="search_docs", arguments='{"query":"刹车","k":99}'))
        self.assertFalse(tr.ok)
        self.assertIn("参数校验失败", tr.output)

    async def test_missing_index_raises_helpful_error(self):
        """索引和文档目录都不存在时，要给一条能照做的错误信息。"""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as ctx:
                rag_tool.load_or_build_index(
                    index_path=Path(tmp) / "none.json",
                    docs_dir=Path(tmp) / "no_docs",
                )
        self.assertIn("知识库", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
