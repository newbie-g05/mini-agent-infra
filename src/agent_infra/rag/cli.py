"""RAG 命令行：建索引、单条检索、检索质量评估。

    python -m agent_infra.rag.cli ingest              # 重建索引
    python -m agent_infra.rag.cli query "为什么用 RRF" -k 4
    python -m agent_infra.rag.cli recall              # 算 Recall@k（混合 vs 只用 BM25）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .index import Index
from .loader import load_documents
from .paths import DEFAULT_DOCS_DIR, DEFAULT_INDEX_PATH


def cmd_ingest(args: argparse.Namespace) -> int:
    docs = load_documents(args.docs)
    if not docs:
        print(f"[error] {args.docs} 里没有可读文档（支持 .md / .txt）")
        return 1
    index = Index.build(docs)
    path = index.save(args.out)
    total_chars = sum(len(c.text) for c in index.chunks)
    print(f"文档数：{len(docs)} | 块数：{len(index)} | 总字符：{total_chars}")
    print(f"已保存：{path}")
    for source, _ in docs:
        count = sum(1 for c in index.chunks if c.source == source)
        print(f"  - {source}: {count} 块")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    index = Index.load(args.index) if args.index.exists() else Index.build(load_documents(args.docs))
    hits = index.search(args.query, k=args.k, use_vector=not args.bm25_only)
    mode = "仅 BM25" if args.bm25_only else "BM25 + TF-IDF（RRF 融合）"
    print(f"查询：{args.query}\n模式：{mode}\n" + "-" * 70)
    for i, hit in enumerate(hits, start=1):
        c = hit.chunk
        print(f"[{i}] score={hit.score:.5f} bm25_rank={hit.bm25_rank} vec_rank={hit.vec_rank}")
        print(f"    来源{ c.cite }")
        print(f"    {c.preview(120)}")
    return 0


def _recall(index: Index, cases: list[dict], k: int, use_vector: bool) -> float:
    if not cases:
        return 0.0
    hit_count = 0
    for case in cases:
        hits = index.search(case["query"], k=k, use_vector=use_vector)
        ok = any(
            hit.chunk.source == case["expect_source"]
            and case.get("expect_contains", "").lower() in hit.chunk.text.lower()
            for hit in hits
        )
        hit_count += 1 if ok else 0
    return hit_count / len(cases)


def _rank_overlap(index: Index, cases: list[dict], k: int = 4) -> float:
    """BM25 与 TF-IDF 各自 top-k 的平均 Jaccard 重合度。

    重合度越高，说明两个检索器在"看到同样东西"，RRF 融合能带来的增益就越小。
    这是解释"混合检索为什么没有提升"的量化依据。
    """
    if not cases:
        return 0.0
    values = []
    for case in cases:
        bm = {h.chunk.chunk_id for h in index.search(case["query"], k=k, weights=(1.0, 0.0))}
        vec = {h.chunk.chunk_id for h in index.search(case["query"], k=k, weights=(0.0, 1.0))}
        union = bm | vec
        values.append(len(bm & vec) / len(union) if union else 0.0)
    return sum(values) / len(values)


def cmd_recall(args: argparse.Namespace) -> int:
    index = Index.load(args.index) if args.index.exists() else Index.build(load_documents(args.docs))
    cases = [json.loads(line) for line in Path(args.cases).read_text("utf-8").splitlines() if line.strip()]

    literal = [c for c in cases if c.get("type", "literal") == "literal"]
    paraphrase = [c for c in cases if c.get("type") == "paraphrase"]

    print(f"用例数：{len(cases)}（字面 {len(literal)} / 改写 {len(paraphrase)}）"
          f" | 索引块数：{len(index)}\n")

    def table(title: str, subset: list[dict]) -> None:
        if not subset:
            return
        print(f"【{title}】n={len(subset)}")
        print(f"{'k':>3} | {'仅 BM25':>9} | {'混合(RRF)':>10} | 提升")
        print("-" * 44)
        for k in (1, 3, 4, 6):
            plain = _recall(index, subset, k, use_vector=False)
            hybrid = _recall(index, subset, k, use_vector=True)
            print(f"{k:>3} | {plain:>9.2%} | {hybrid:>10.2%} | {hybrid - plain:+.2%}")
        print()

    table("全部", cases)
    table("字面命中（查询里出现了原文的词）", literal)
    table("同义改写（查询里没有原文的词）", paraphrase)

    print(f"诊断：BM25 与 TF-IDF 的 top-4 平均重合度 = "
          f"{_rank_overlap(index, cases):.1%}")
    print("      重合度越高，说明两个检索器排序高度相关，RRF 融合能带来的增益越小。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_infra.rag.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("ingest", help="重建索引")
    p1.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    p1.add_argument("--out", type=Path, default=DEFAULT_INDEX_PATH)
    p1.set_defaults(func=cmd_ingest)

    p2 = sub.add_parser("query", help="单条检索")
    p2.add_argument("query")
    p2.add_argument("-k", type=int, default=4)
    p2.add_argument("--bm25-only", action="store_true")
    p2.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    p2.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    p2.set_defaults(func=cmd_query)

    p3 = sub.add_parser("recall", help="检索质量评估")
    p3.add_argument("--cases", type=Path, default=Path("eval/retrieval_cases.jsonl"))
    p3.add_argument("--docs", type=Path, default=DEFAULT_DOCS_DIR)
    p3.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    p3.set_defaults(func=cmd_recall)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
