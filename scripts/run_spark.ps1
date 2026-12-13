<#
.SYNOPSIS
    Run the frame-lake PySpark jobs (feature extraction + warehouse statistics).

.DESCRIPTION
    Wraps the two environment variables a PySpark job needs on Windows:

      * JAVA_HOME          - a JDK; Spark 4.x supports Java 17/21
      * PYSPARK_PYTHON     - the venv interpreter, so workers can import framelake

    Then it either drives `python -m framelake.cli spark` (one command, one session,
    dataset prepared automatically) or the standalone scripts under jobs/.

.PARAMETER Mode
    "cli" (default) runs both jobs through the CLI; "jobs" runs the two scripts
    separately against an existing frame index.

.PARAMETER N
    Assets to generate when the catalog has no frozen version yet.

.PARAMETER Master
    Spark master URL; local[2] by default (laptop friendly).

.PARAMETER OutputRoot
    Directory for the frame index, feature Parquet and statistics Parquet.

.PARAMETER JavaHome
    JDK to use. Defaults to $env:JAVA_HOME, then to the Oracle JDK 21 path.

.EXAMPLE
    .\scripts\run_spark.ps1 -N 200
.EXAMPLE
    .\scripts\run_spark.ps1 -Mode jobs -Frames var\spark\frames.jsonl
#>
[CmdletBinding()]
param(
    [ValidateSet("cli", "jobs")]
    [string]$Mode = "cli",
    [int]$N = 200,
    [int]$Seed = 7,
    [string]$Master = "local[2]",
    [string]$OutputRoot = "data/parquet",
    [string]$JavaHome = "",
    [string]$Frames = "",
    [string]$DatabaseUrl = "",
    [switch]$Fresh
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        throw "venv not found at .venv; run scripts\demo.ps1 once or create it with: uv venv --python 3.12 .venv"
    }

    if (-not $JavaHome) {
        if ($env:JAVA_HOME -and (Test-Path (Join-Path $env:JAVA_HOME "bin\java.exe"))) {
            $JavaHome = $env:JAVA_HOME
        }
        elseif (Test-Path "D:\soft\Orcalejdk\jdk-21.0.7\bin\java.exe") {
            $JavaHome = "D:\soft\Orcalejdk\jdk-21.0.7"
        }
        else {
            throw "no JDK found: pass -JavaHome <path> or set JAVA_HOME (Spark 4.x needs Java 17/21)"
        }
    }
    $env:JAVA_HOME = $JavaHome
    $env:PYSPARK_PYTHON = $python
    $env:PYSPARK_DRIVER_PYTHON = $python

    $javaVersion = & (Join-Path $JavaHome "bin\java.exe") -version 2>&1 | Select-Object -First 1
    $sparkVersion = & $python -c "import pyspark; print(pyspark.__version__)" 2>$null
    Write-Host "JAVA_HOME : $JavaHome"
    Write-Host "java      : $javaVersion"
    Write-Host "pyspark   : $sparkVersion"
    Write-Host "python    : $python"
    Write-Host ""

    if ($Mode -eq "cli") {
        $cliArgs = @(
            "-m", "framelake.cli", "spark",
            "--n", "$N", "--seed", "$Seed",
            "--master", $Master,
            "--output-root", $OutputRoot
        )
        if ($DatabaseUrl) { $cliArgs += @("--database-url", $DatabaseUrl) }
        if ($Fresh) { $cliArgs += "--fresh" }
        Write-Host "running: $python $($cliArgs -join ' ')"
        & $python @cliArgs
        if ($LASTEXITCODE -ne 0) { throw "spark cli failed with exit code $LASTEXITCODE" }
    }
    else {
        if (-not $Frames) { throw "-Mode jobs requires -Frames <frame index jsonl>" }
        $features = Join-Path $OutputRoot "features"
        $stats = Join-Path $OutputRoot "warehouse_stats"
        Write-Host "extracting features -> $features"
        & $python "jobs/extract_features.py" --frames $Frames --output $features --master $Master
        if ($LASTEXITCODE -ne 0) { throw "extract_features failed with exit code $LASTEXITCODE" }
        Write-Host ""
        Write-Host "whole-batch statistics -> $stats"
        & $python "jobs/warehouse_stats.py" --features $features --output $stats --master $Master
        if ($LASTEXITCODE -ne 0) { throw "warehouse_stats failed with exit code $LASTEXITCODE" }
    }
}
finally {
    Pop-Location
}
