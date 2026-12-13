"""word_count 工具：统计文本，用来演示"简单确定性工具"。"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from ..registry import Registry


class WordCountArgs(BaseModel):
    text: str = Field(description="要统计的文本")
    top_k: int = Field(5, ge=1, le=20, description="返回出现次数最多的前 K 个词")


def register(registry: Registry) -> None:
    @registry.tool(
        "word_count",
        "统计文本的字符数、词数，以及出现频率最高的若干词。问到字数/词频时使用",
        WordCountArgs,
    )
    async def word_count(text: str, top_k: int = 5) -> str:
        words = text.split()
        counter: dict[str, int] = {}
        for w in words:
            counter[w] = counter.get(w, 0) + 1
        top = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return json.dumps(
            {
                "chars": len(text),
                "chars_no_space": len("".join(text.split())),
                "words": len(words),
                "top_words": [{"word": w, "count": c} for w, c in top],
            },
            ensure_ascii=False,
        )
