"""检索索引：BM25 + TF-IDF 余弦 + RRF 融合。纯 Python，零依赖。

为什么不用向量数据库和稠密 embedding：
- DeepSeek 没有 embedding 接口，引入第三方 embedding 要多一个 key、多一个故障点；
- 这个规模（几十个 chunk）下，BM25 往往比稠密向量更准，因为它是精确的词匹配；
- 真要用稠密向量时，只要把 `_vectorize` 换成 embedding 调用、把余弦换成点积，
  对外接口 `search()` 完全不用变 —— 这就是先定接口再选实现的好处。

三个评分各自解决什么：
- **BM25**：解决"关键词命中 + 长文档惩罚"，是稀疏检索的默认最优解。
- **TF-IDF 余弦**：换一种加权方式，召回一些 BM25 漏掉的块（互补）。
- **RRF（倒数排名融合）**：把两个不同量纲的分数合成一个。**不能直接把分数相加**，
  因为它们量纲不同（BM25 分数可到 10+，余弦是 0~1），相加会让 BM25 一家独大。
  RRF 只用"名次"，天然免疫量纲问题。
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from .chunker import Chunk, split_document
from .tokenizer import tokenize

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60          # RRF 平滑常数，业界默认 60

# 标题重复计入的次数（field boost）。可用环境变量扫参：RAG_HEADING_BOOST=0/1/2
# 实测结论（33 条检索用例）：
#   0 -> 同义改写 Recall@1 = 50%，但"MCP 踩坑"这类问题会漏掉正确的块
#   1 -> 同义改写 Recall@1 = 50%，且漏检问题被救回（本项目默认）
#   2 -> 同义改写 Recall@1 = 25%（标题过度主导，正文命中被压制）
DEFAULT_HEADING_BOOST = int(os.environ.get("RAG_HEADING_BOOST", "1"))


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: Optional[int] = None
    vec_rank: Optional[int] = None
    bm25_score: float = 0.0
    vec_score: float = 0.0


class Index:
    def __init__(self, chunks: Iterable[Chunk], *, heading_boost: Optional[int] = None) -> None:
        self.chunks: list[Chunk] = list(chunks)
        boost = DEFAULT_HEADING_BOOST if heading_boost is None else heading_boost
        # 标题权重：同一块里标题的重复计入会导致"标题恰好命中"的块排名更高。
        # 这是检索里最常见的 field boosting，代价是可能压制正文命中，必须实测。
        self._tokens = [
            tokenize(c.text) + tokenize(c.heading) * boost
            for c in self.chunks
        ]
        self._tf = [Counter(t) for t in self._tokens]
        self._doc_len = [len(t) for t in self._tokens]
        n = len(self.chunks)
        self._avgdl = (sum(self._doc_len) / n) if n else 0.0

        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._df = df
        self._idf_bm25 = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._idf_tfidf = {t: math.log((1 + n) / (1 + f)) + 1.0 for t, f in df.items()}
        self._vectors = [self._vectorize(tf) for tf in self._tf]

    # ------------------------------------------------------------ 构建

    @classmethod
    def build(cls, docs: Iterable[tuple[str, str]], **chunk_kwargs) -> "Index":
        chunks: list[Chunk] = []
        for source, text in docs:
            chunks.extend(split_document(text, source, **chunk_kwargs))
        return cls(chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------ 评分

    def _vectorize(self, tf: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self._idf_tfidf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else vec

    def bm25_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self.chunks)
        if not self._avgdl:
            return scores
        for i, tf in enumerate(self._tf):
            total = 0.0
            norm = BM25_K1 * (1 - BM25_B + BM25_B * self._doc_len[i] / self._avgdl)
            for term in set(query_tokens):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = self._idf_bm25.get(term, 0.0)
                total += idf * freq * (BM25_K1 + 1) / (freq + norm)
            scores[i] = total
        return scores

    def cosine_scores(self, query_tokens: list[str]) -> list[float]:
        query_vec = self._vectorize(Counter(query_tokens))
        if not query_vec:
            return [0.0] * len(self.chunks)
        return [sum(w * vec.get(t, 0.0) for t, w in query_vec.items())
                for vec in self._vectors]

    # ------------------------------------------------------------ 检索

    def search(
        self,
        query: str,
        k: int = 4,
        *,
        use_vector: bool = True,
        weights: tuple[float, float] = (1.0, 1.0),
    ) -> list[Hit]:
        if not self.chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        bm25 = self.bm25_scores(query_tokens)
        ranked_bm25 = sorted(
            [(i, s) for i, s in enumerate(bm25) if s > 0], key=lambda x: -x[1])

        ranked_vec: list[tuple[int, float]] = []
        cos: list[float] = [0.0] * len(self.chunks)
        if use_vector:
            cos = self.cosine_scores(query_tokens)
            ranked_vec = sorted(
                [(i, s) for i, s in enumerate(cos) if s > 0.01], key=lambda x: -x[1])

        # RRF：只用名次，避免量纲不同导致某个检索器压制另一个
        fused: dict[int, float] = {}
        bm25_rank: dict[int, int] = {}
        vec_rank: dict[int, int] = {}
        for rank, (i, _s) in enumerate(ranked_bm25):
            fused[i] = fused.get(i, 0.0) + weights[0] / (RRF_K + rank + 1)
            bm25_rank[i] = rank
        for rank, (i, _s) in enumerate(ranked_vec):
            fused[i] = fused.get(i, 0.0) + weights[1] / (RRF_K + rank + 1)
            vec_rank[i] = rank

        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [
            Hit(
                chunk=self.chunks[i],
                score=round(score, 6),
                bm25_rank=bm25_rank.get(i),
                vec_rank=vec_rank.get(i),
                bm25_score=round(bm25[i], 4),
                vec_score=round(cos[i], 4),
            )
            for i, score in top
        ]

    # ------------------------------------------------------------ 持久化

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunk_size_default": True,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Index":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(Chunk.from_dict(d) for d in data.get("chunks", []))
