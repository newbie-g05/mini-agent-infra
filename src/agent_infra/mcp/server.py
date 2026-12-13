"""MCP server：把几个工具暴露在**独立进程**里，供宿主动态发现（M5）。

为什么要独立进程：
- 工具实现和宿主解耦，换一套 server 就换一套工具，宿主代码不用改；
- 工具崩溃不会拖垮宿主（进程隔离）；
- 权限可以收窄（这里把文件访问限制在 ./sandbox 内）。

注意：本项目用的是 mcp 2.x，`FastMCP` 已改名为 `MCPServer`。
启动方式（stdio 传输）：
    .venv\\Scripts\\python.exe -m agent_infra.mcp.server
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

# 沙箱根目录：所有文件类工具都只能在这里面活动
SANDBOX = (Path(__file__).resolve().parents[3] / "sandbox").resolve()

server = MCPServer(
    name="mini-agent-infra-tools",
    instructions="本 server 提供文件读取、目录列举和当前时间查询，文件操作限制在 sandbox 目录内。",
)


def _safe_path(relative: str) -> Path:
    """把用户给的相对路径解析成沙箱内的绝对路径。

    三道防线，缺一不可：
    1. 拒绝绝对路径（`C:\\Windows\\...`、`/etc/passwd`）；
    2. 解析后必须仍在沙箱内（挡住 `../..` 逃逸和符号链接）；
    3. 只允许读文件，不提供写/删接口。
    """
    if not relative or relative.strip() in ("", "."):
        return SANDBOX
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError(f"只接受相对路径，收到绝对路径：{relative}")

    resolved = (SANDBOX / candidate).resolve()
    if not str(resolved).startswith(str(SANDBOX)):
        raise ValueError(f"路径越界，只允许访问 sandbox 目录内的文件：{relative}")
    return resolved


@server.tool(description="列出 sandbox 目录下的文件（可指定子目录），返回文件名与大小")
def file_list(subdir: str = ".") -> str:
    try:
        target = _safe_path(subdir)
        if not target.exists():
            raise ValueError(f"目录不存在：{subdir}")
        if not target.is_dir():
            raise ValueError(f"不是目录：{subdir}")

        entries = []
        for path in sorted(target.iterdir()):
            kind = "dir" if path.is_dir() else "file"
            size = "" if path.is_dir() else f" {path.stat().st_size}B"
            entries.append(f"{path.name} ({kind}{size})")
        return "\n".join(entries) if entries else "(空目录)"
    except Exception as e:
        # 必须抛 ToolError 而不是普通异常：
        # mcp 2.x 会把 ToolError 的消息原样带进 CallToolResult(isError=True)，
        # 而普通异常会被替换成没有信息量的 "Error executing tool xxx"，
        # 真实原因只留在 server 的 stderr 里，模型永远看不到 —— 等于白报错。
        raise ToolError(f"{type(e).__name__}: {e}") from e


@server.tool(description="读取 sandbox 目录内的文本文件内容，路径必须是相对路径")
def file_read(path: str, max_chars: int = 2000) -> str:
    try:
        target = _safe_path(path)
        if not target.is_file():
            raise ValueError(f"文件不存在：{path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n...[已截断，原文 {len(text)} 字符]"
        return text
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}") from e


@server.tool(description="获取当前日期和时间（本地时区），格式为 ISO 8601")
def system_time() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
