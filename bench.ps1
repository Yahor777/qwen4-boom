param(
    [Parameter(Mandatory=$true)][string]$TargetModel,
    [string]$DraftModel,
    [string]$LlamaServer,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [string]$Mmproj,
    [string]$OutputDir = '.\qwen4-boom-benchmark',
    [int]$Runs = 3,
    [int]$MaxTokens = 128,
    [int]$ContextSize = 8192,
    [int]$Threads = 6,
    [string]$GpuLayers = '99',
    [string]$DraftGpuLayers = '99',
    [int]$DraftWidth = 8,
    [int]$PromptRepeat = 1,
    [bool]$CpuMoe = $true,
    [int]$MoeCacheMiB = 2048,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$LazyMode = 'on',
    [string]$ReasoningEffort = 'xhigh',
    [string]$Modes = 'baseline,speculative',
    [switch]$SkipHashCheck
)

$ErrorActionPreference = 'Stop'
$target = Join-Path $PSScriptRoot 'benchmark.ps1'
if (-not (Test-Path $target)) { throw "benchmark.ps1 not found: $target" }
& $target @PSBoundParameters
