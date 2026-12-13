"""项目内路径。集中放在这里，避免每个文件都写一遍 parents[3]。"""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """B:\\my_project\\Infra（src 的上一级）。"""
    return Path(__file__).resolve().parents[3]


DEFAULT_DOCS_DIR = project_root() / "docs"
DEFAULT_INDEX_PATH = project_root() / "index" / "chunks.json"
