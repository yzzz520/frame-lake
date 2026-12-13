<#
.SYNOPSIS
    One-command frame-lake demo: build the venv if needed, run the whole pipeline
    on synthetic camera material, print the structured report.

.DESCRIPTION
    Everything runs locally against SQLite. No Docker, no database server, no
    network beyond the initial dependency install.

.PARAMETER N
    Number of synthetic assets for the baseline batch (default 500).

.PARAMETER Seed
    Generator seed; the same seed reproduces the same corpus and the same split.

.PARAMETER Out
    Output directory (default: var/demo).

.PARAMETER SkipInstall
    Skip `uv pip install -e ".[dev]"` (use when the venv is already prepared).

.EXAMPLE
    .\scripts\demo.ps1 -N 500
.EXAMPLE
    .\scripts\demo.ps1 -N 200 -Seed 7 -Out var\demo200 -SkipInstall
#>
[CmdletBinding()]
param(
    [int]$N = 500,
    [int]$Seed = 7,
    [string]$Out = "",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root ".venv\Scripts\python.exe"

    if (-not (Test-Path $python)) {
        Write-Host "creating virtual environment (.venv) ..."
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw "uv is required: https://docs.astral.sh/uv/  (or create .venv manually with python -m venv)"
        }
        uv venv --python 3.12 .venv
    }

    if (-not $SkipInstall) {
        Write-Host "installing frame-lake (editable) ..."
        uv pip install -q -e ".[dev]"
    }

    $demoArgs = @("-m", "framelake.cli", "demo", "--n", "$N", "--seed", "$Seed")
    if ($Out) { $demoArgs += @("--out", $Out) }

    Write-Host ""
    Write-Host "running: $python $($demoArgs -join ' ')"
    Write-Host ""
    & $python @demoArgs
    if ($LASTEXITCODE -ne 0) { throw "demo failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
