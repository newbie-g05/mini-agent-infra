"""MCP 子包：工具进程外接入（M5）。

    server.py  —— 用 mcp 2.x 的 MCPServer 暴露工具（stdio 传输）
    client.py  —— 动态发现 + 注册进 Registry，长连接方案

对外只需要 MCPManager 和 attach_tools。
"""

from .client import AttachReport, MCPManager, attach_tools

__all__ = ["AttachReport", "MCPManager", "attach_tools"]
