<#
.NOTES
    本文件必须保存为 UTF-8 with BOM。
    原因：Windows PowerShell 5.1（powershell.exe）在没有 BOM 时按系统 ANSI 代码页（简体中文下是 GBK）
    解析脚本，文件里的中文会被读成乱码，连字符串的结束引号都会被吞掉，报
    "字符串缺少终止符" / "缺少右 }"。PowerShell 7（pwsh）默认按 UTF-8 读，所以只在 5.1 下复现。
    如果以后用编辑器改这个文件，请确认它没有把 BOM 去掉。

.SYNOPSIS
    mini-agent-infra 一键运行脚本。

.EXAMPLE
    .\run.ps1                 # 联网跑 3 个示例问题
    .\run.ps1 -Offline        # 离线验证四道刹车（不联网、不花钱）
    .\run.ps1 -Test           # 跑全部单测（106 个）
    .\run.ps1 -Ask "为什么用 RRF 融合？"
    .\run.ps1 -Mcp            # 启动 MCP server 子进程并接入它的工具
    .\run.ps1 -Serve          # 起 FastAPI 服务（含 SSE 与最小前端）
    .\run.ps1 -Ingest         # 重建知识库索引
    .\run.ps1 -Recall         # 检索质量 Recall@k
    .\run.ps1 -Eval           # 跑 20 条评测集并出报表
#>
param(
    [switch]$Offline,
    [switch]$Test,
    [switch]$Ingest,
    [switch]$Recall,
    [switch]$Eval,
    [switch]$Mcp,
    [switch]$Serve,
    [string]$Ask = "",
    [int]$Limit = 0,
    [int]$Port = 8000,
    [string[]]$SkipTag = @()
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# 1) 让 python 找到 src/agent_infra（因为不是 pip install -e 安装）
$env:PYTHONPATH = Join-Path $root "src"
# 2) 中文输出不乱码
$env:PYTHONIOENCODING = "utf-8"

$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "找不到 .venv，请先在项目根目录执行：uv sync" -ForegroundColor Red
    exit 1
}

if ($Test) {
    & $py -m unittest discover -s tests -t . -v
    exit $LASTEXITCODE
}

if ($Offline) {
    & $py -m agent_infra.demo --offline
    exit $LASTEXITCODE
}

if ($Ingest) {
    & $py -m agent_infra.rag.cli ingest
    exit $LASTEXITCODE
}

if ($Recall) {
    & $py -m agent_infra.rag.cli recall
    exit $LASTEXITCODE
}

if ($Eval) {
    $evalArgs = @("-m", "agent_infra.eval.runner")
    if ($Limit -gt 0) { $evalArgs += @("--limit", "$Limit") }
    foreach ($tag in $SkipTag) { $evalArgs += @("--skip-tag", $tag) }
    & $py @evalArgs
    exit $LASTEXITCODE
}

if ($Serve) {
    Write-Host "API 文档: http://127.0.0.1:$Port/docs    前端: http://127.0.0.1:$Port/" -ForegroundColor Cyan
    & $py -m uvicorn agent_infra.api.app:app --host 127.0.0.1 --port $Port
    exit $LASTEXITCODE
}

if ($Ask -ne "") {
    $demoArgs = @("-m", "agent_infra.demo", "-q", $Ask)
    if ($Mcp) { $demoArgs += "--with-mcp" }
    & $py @demoArgs
    exit $LASTEXITCODE
}

if ($Mcp) {
    & $py -m agent_infra.demo --with-mcp -q "看一下 sandbox 目录里有哪些文件，再告诉我现在几点"
    exit $LASTEXITCODE
}

& $py -m agent_infra.demo
exit $LASTEXITCODE
