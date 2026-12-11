param(
    [string]$TargetModel,
    [string]$DraftModel,
    [string]$Mmproj,
    [string]$ProfilePath = "$PSScriptRoot/runtime/boom_final/ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [string]$WeightsRoot = "$env:USERPROFILE\qwen4-boom-models",
    [string]$OutputDir = '.\qwen4-boom-final-benchmark',
    [int]$Runs = 3,
    [int]$MaxTokens = 128,
    [int]$ContextSize = 8192,
    [int]$Threads = 6,
    [string]$GpuLayers = '99',
    [int]$PromptRepeat = 1,
    [bool]$CpuMoe = $true,
    [int]$MoeCacheMiB = 1536,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$LazyMode = 'on',
    [string]$ReasoningEffort = 'off',
    [string]$Modes = 'baseline',
    [switch]$SkipHashCheck
)

$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'benchmark.ps1'
if (-not (Test-Path $target)) { throw "benchmark.ps1 not found: $target" }
& $target @PSBoundParameters
if ($LASTEXITCODE -ne 0) { throw "benchmark.ps1 failed with exit code $LASTEXITCODE" }
