param(
    [switch]$WithExplainability,
    [switch]$WithTraining
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

function Run {
    param([string]$Executable, [Parameter(ValueFromRemainingArguments)][string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable exited with code $LASTEXITCODE" }
}

if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    Run py.exe -3.11 -m venv .venv
} else {
    Run python.exe -m venv .venv
}
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
Run $python -m pip install -r backend/requirements.txt
if ($WithExplainability -or $WithTraining) {
    Run $python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
}
if ($WithTraining) {
    Run $python -m pip install -r ml/requirements.txt
}
Push-Location frontend
try { Run npm.cmd ci } finally { Pop-Location }

