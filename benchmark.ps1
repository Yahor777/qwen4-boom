param(
    [string]$TargetModel,
    [string]$DraftModel,
    [string]$Mmproj,
    [string]$ProfilePath = "$PSScriptRoot\runtime\boom_final\ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [string]$WeightsRoot = "$env:USERPROFILE\qwen4-boom-models",
    [string]$OutputDir = '.\qwen4-boom-final-benchmark',
    [int]$Runs = 3,
    [int]$MaxTokens = 128,
    [int]$ContextSize = 8192,
    [int]$Threads = 6,
    [string]$GpuLayers = '99',
    [string]$DraftGpuLayers = '0',
    [int]$DraftWidth = 1,
    [int]$PromptRepeat = 1,
    [bool]$CpuMoe = $true,
    [int]$MoeCacheMiB = 1536,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$LazyMode = 'on',
    [string]$ReasoningEffort = 'off',
    [string]$Modes = 'baseline',
    [string]$ApiKey,
    [switch]$SkipHashCheck
)

$ErrorActionPreference = 'Stop'

function Test-FileSha256 {
    param([string]$Path, [string]$Expected, [string]$Label)
    $actual = (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
    if ($actual -ne $Expected.ToLowerInvariant()) {
        throw "$Label sha256 mismatch: expected $Expected, got $actual"
    }
}

if (-not (Test-Path $ProfilePath)) { throw "Final profile not found: $ProfilePath" }
$profile = Get-Content -Raw -Encoding UTF8 $ProfilePath | ConvertFrom-Json
if (-not $TargetModel) {
    $TargetModel = Join-Path $WeightsRoot ($profile.target_model -replace '/', [System.IO.Path]::DirectorySeparatorChar)
}
if (-not $Mmproj -and $profile.mmproj) {
    $Mmproj = Join-Path $WeightsRoot ($profile.mmproj -replace '/', [System.IO.Path]::DirectorySeparatorChar)
}
if (-not (Test-Path $TargetModel)) { throw "Target model missing: $TargetModel. Run .\download.ps1 first." }
if (-not $SkipHashCheck) {
    Test-FileSha256 -Path $TargetModel -Expected $profile.target_sha256 -Label 'target model'
    if ($Mmproj -and (Test-Path $Mmproj)) { Test-FileSha256 -Path $Mmproj -Expected $profile.mmproj_sha256 -Label 'Q8 vision projector' }
}

if (-not $LlamaServer) {
    $exe = if ($IsWindows -or $env:OS -eq 'Windows_NT') { 'llama-server.exe' } else { 'llama-server' }
    $candidates = @(
        (Join-Path $BuildDir "bin\Release\$exe"),
        (Join-Path $BuildDir "bin\$exe"),
        (Join-Path $BuildDir "Release\$exe"),
        (Join-Path $BuildDir $exe)
    )
    $LlamaServer = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaServer -or -not (Test-Path $LlamaServer)) { throw 'llama-server not found; run .\build.ps1 first or pass -LlamaServer' }

$python = $null
$pythonArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) { $python = 'py'; $pythonArgs = @('-3') }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $python = 'python' }
else { throw 'Python 3 not found in PATH' }

$script = Join-Path $PSScriptRoot 'runtime\rc1\tools\benchmark_server.py'
$cmdArgs = $pythonArgs + @(
    $script,
    '--server-exe', $LlamaServer,
    '--target-model', $TargetModel,
    '--output-dir', $OutputDir,
    '--context', "$ContextSize",
    '--threads', "$Threads",
    '--gpu-layers', $GpuLayers,
    '--draft-gpu-layers', $DraftGpuLayers,
    '--draft-width', "$DraftWidth",
    '--moe-cache-mib', "$MoeCacheMiB",
    '--moe-cache-cpu-share', "$MoeCacheCpuShare",
    '--lazy-mode', $LazyMode,
    '--reasoning-effort', $ReasoningEffort,
    '--max-tokens', "$MaxTokens",
    '--runs', "$Runs",
    '--prompt-repeat', "$PromptRepeat",
    '--modes', $Modes
)
if ($CpuMoe) { $cmdArgs += '--cpu-moe' } else { $cmdArgs += '--no-cpu-moe' }
if ($Mmproj -and (Test-Path $Mmproj)) { $cmdArgs += @('--mmproj', $Mmproj) }
if ($DraftModel) { $cmdArgs += @('--draft-model', $DraftModel) }
if ($Modes -match 'speculative' -and -not $DraftModel) { throw 'Speculative mode requested, but this final candidate has no MTP draft model' }

& $python @cmdArgs
if ($LASTEXITCODE -ne 0) { throw "benchmark_server.py failed with exit code $LASTEXITCODE; inspect $OutputDir" }
Write-Output "BENCHMARK_COMPLETE artifacts=$OutputDir"
