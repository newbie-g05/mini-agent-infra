"""中英文混合分词（零依赖）。

为什么不用 jieba：多一个依赖、多一份模型体积，而这个项目只需要"够用的检索精度"。
策略：
- 英文/数字：按 [a-z0-9_]+ 切词，转小写；
- 中文：按相邻两字切 bigram（"向量检索" -> 向量 / 量检 / 检索）。
  单字查询保留单字。bigram 在中文检索里是最省事的折中：不用词典也能命中大部分短语。
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        piece = match.group()
        if _CJK_RE.fullmatch(piece):
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i:i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece)
    return tokens


def term_set(text: str) -> set[str]:
    return set(tokenize(text))
