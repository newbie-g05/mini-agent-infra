"""文本切块：按 Markdown 标题分块，再按段落打包，带 overlap 和来源元数据。

三个必须做对的地方（不做对，后面全白做）：
1. **带 metadata**：source / heading / offset。没有它就无法在回答里标注引用，
   出了问题也无法回溯到原文。
2. **带 overlap**：语义被切断时（一句话跨块），相邻块共享尾部 80 字符，能救回来。
3. **块大小适中**：400 字符左右。太小检索精度高但上下文不足；太大检索会失焦。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field

DEFAULT_CHUNK_SIZE = 400
DEFAULT_OVERLAP = 80

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    heading: str = ""
    offset: int = 0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)

    def preview(self, n: int = 60) -> str:
        flat = " ".join(self.text.split())
        return flat[:n] + ("..." if len(flat) > n else "")

    @property
    def cite(self) -> str:
        """给模型看的引用标签。"""
        where = f"{self.source}"
        if self.heading:
            where += f" / {self.heading}"
        return f"《{where}》"


def _make_id(source: str, index: int) -> str:
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:6]
    return f"{digest}-{index:03d}"


def _split_blocks(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题把文档拆成 (heading, body) 若干块。"""
    blocks: list[tuple[str, str]] = []
    heading = ""
    buffer: list[str] = []

    for line in text.replace("\r\n", "\n").split("\n"):
        m = _HEADING_RE.match(line.strip())
        if m:
            if "\n".join(buffer).strip():
                blocks.append((heading, "\n".join(buffer).strip()))
            heading = m.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    if "\n".join(buffer).strip():
        blocks.append((heading, "\n".join(buffer).strip()))
    return blocks


def split_document(
    text: str,
    source: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    position = 0

    def emit(body: str, heading: str, start: int) -> None:
        body = body.strip()
        if not body:
            return
        full = f"{heading}\n{body}" if heading else body
        chunks.append(Chunk(
            chunk_id=_make_id(source, len(chunks)),
            text=full,
            source=source,
            heading=heading,
            offset=start,
        ))

    for heading, body in _split_blocks(text):
        block_start = position
        units = [u.strip() for u in re.split(r"\n\s*\n", body) if u.strip()]
        buffer = ""

        for unit in units:
            unit_start = block_start + body.find(unit[:20])

            # 单段就超长：硬切（保证不丢内容）
            while len(unit) > chunk_size:
                head, unit = unit[:chunk_size], unit[chunk_size:]
                if buffer:
                    emit(f"{buffer}\n{head}", heading, unit_start)
                    buffer = ""
                else:
                    emit(head, heading, unit_start)

            if not buffer:
                buffer = unit
            elif len(buffer) + len(unit) + 1 <= chunk_size:
                buffer = f"{buffer}\n{unit}"
            else:
                emit(buffer, heading, unit_start)
                tail = buffer[-overlap:] if overlap > 0 else ""
                buffer = f"{tail}\n{unit}".strip() if tail else unit

        emit(buffer, heading, block_start)
        position = block_start + len(body)

    return chunks
