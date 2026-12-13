<#
.SYNOPSIS
    Infra 项目一键运行脚本。

.EXAMPLE
    .\run.ps1                 # 联网跑 3 个示例问题
    .\run.ps1 -Offline        # 离线验证四道刹车（不联网、不花钱）
    .\run.ps1 -Test           # 跑 85 个单测
    .\run.ps1 -Ask "为什么用 RRF 融合？"
    .\run.ps1 -Ingest         # 重建知识库索引
    .\run.ps1 -Recall         # 检索质量 Recall@k
    .\run.ps1 -Eval           # 跑 20 条评测集并出报表
    .\run.ps1 -Eval -Limit 3  # 只跑前 3 条（试水省钱）
#>
param(
    [switch]$Offline,
    [switch]$Test,
    [switch]$Ingest,
    [switch]$Recall,
    [switch]$Eval,
    [string]$Ask = "",
    [int]$Limit = 0,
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

if ($Ask -ne "") {
    & $py -m agent_infra.demo -q $Ask
    exit $LASTEXITCODE
}

& $py -m agent_infra.demo
exit $LASTEXITCODE
