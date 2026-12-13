"""文档加载：把一个目录里的 .md / .txt（可选 .pdf）读成 (source, text)。

PDF 解析是可选依赖（pypdf）。没装就跳过并提示，不阻塞其他格式 ——
第一版不必为了 PDF 引入一堆依赖。
"""

from __future__ import annotations

from pathlib import Path

SUPPORTED = {".md", ".txt", ".markdown"}
OPTIONAL = {".pdf"}


def load_documents(directory: str | Path) -> list[tuple[str, str]]:
    """返回 [(相对文件名, 全文)]，按文件名排序保证可复现。"""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"文档目录不存在：{root}")

    docs: list[tuple[str, str]] = []
    skipped: list[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        rel = path.relative_to(root).as_posix()

        if suffix in SUPPORTED:
            docs.append((rel, path.read_text(encoding="utf-8", errors="replace")))
        elif suffix in OPTIONAL:
            text = _read_pdf(path)
            if text is None:
                skipped.append(rel)
            else:
                docs.append((rel, text))

    if skipped:
        print(f"[warn] 以下 PDF 被跳过（未安装 pypdf：pip install pypdf）：{skipped}")
    return docs


def _read_pdf(path: Path) -> str | None:
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return None
