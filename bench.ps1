param(
    [Parameter(ValueFromRemainingArguments=$true)]
    [string[]]$BenchmarkArgs
)

$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'benchmark.ps1'
if (-not (Test-Path $target)) { throw "benchmark.ps1 not found: $target" }
& $target @BenchmarkArgs
