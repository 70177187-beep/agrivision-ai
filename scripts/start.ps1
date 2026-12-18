param(
    [Parameter(Mandatory)]
    [ValidateSet('frontend', 'backend')]
    [string]$Service,
    [string]$Model
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if ($Service -eq 'backend') {
    if ($Model) { $env:AGRIVISION_MODEL = $Model }
    $python = '.venv/Scripts/python.exe'
    if (-not (Test-Path $python) -and (Test-Path '.runtime/python/tools/python.exe')) {
        $python = '.runtime/python/tools/python.exe'
        $torch = @('.runtime/cpu', '.runtime/torch') | Where-Object { Test-Path (Join-Path $_ 'torch') } | Select-Object -First 1
        if ($torch) { $env:PYTHONPATH = (Resolve-Path $torch).Path + [IO.Path]::PathSeparator + $env:PYTHONPATH }
    }
    & $python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
} else {
    if ((-not (Get-Command node.exe -ErrorAction SilentlyContinue)) -and (Test-Path '.runtime/node-v22.16.0-win-x64/node.exe')) {
        $env:Path = (Resolve-Path '.runtime/node-v22.16.0-win-x64').Path + [IO.Path]::PathSeparator + $env:Path
    }
    Set-Location frontend
    & npm.cmd run dev -- --host localhost
}
exit $LASTEXITCODE

