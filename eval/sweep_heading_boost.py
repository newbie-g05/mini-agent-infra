"""参数扫描实验：标题权重（heading_boost）对检索质量的影响。

    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe eval\\sweep_heading_boost.py

结论（33 条检索用例，30 个块）：
    boost=0 -> 改写@1 50%，但"接 MCP 时最容易踩的坑"命中的块排第 7（漏检）
    boost=1 -> 改写@1 50%，同一问题排第 4（进入 top-4）—— 选它
    boost=2 -> 改写@1 掉到 25%，标题过度主导，正文命中被压制

这个脚本的意义：把"我觉得加权重会更好"变成"扫三个值，看指标，选一个，留下记录"。
"""
import json

from agent_infra.rag.index import Index
from agent_infra.rag.paths import DEFAULT_INDEX_PATH

chunks = Index.load(DEFAULT_INDEX_PATH).chunks
cases = [json.loads(line) for line in
         open("eval/retrieval_cases.jsonl", encoding="utf-8").read().splitlines() if line.strip()]
literal = [c for c in cases if c.get("type", "literal") == "literal"]
para = [c for c in cases if c.get("type") == "paraphrase"]


def recall(idx, subset, k):
    if not subset:
        return 0.0
    ok = 0
    for c in subset:
        hits = idx.search(c["query"], k=k)
        if any(h.chunk.source == c["expect_source"]
               and c.get("expect_contains", "").lower() in h.chunk.text.lower()
               for h in hits):
            ok += 1
    return ok / len(subset)


def d05_rank(idx):
    for i, h in enumerate(idx.search("接 MCP 时最容易踩的坑是什么？", k=10), 1):
        if h.chunk.heading.startswith("4."):
            return i
    return 99


print(f"{'boost':>5} | {'字面@1':>8} | {'改写@1':>8} | {'改写@3':>8} | {'改写@4':>8} | d05 命中排名")
print("-" * 70)
for b in (0, 1, 2):
    idx = Index(chunks, heading_boost=b)
    print(f"{b:>5} | {recall(idx, literal, 1):>8.1%} | {recall(idx, para, 1):>8.1%} | "
          f"{recall(idx, para, 3):>8.1%} | {recall(idx, para, 4):>8.1%} | {d05_rank(idx)}")
