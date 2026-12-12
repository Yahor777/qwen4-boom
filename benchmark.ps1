param(
    [string]$TargetModel,
    [string]$DraftModel,
    [string]$Mmproj,
    [string]$ProfilePath = "$PSScriptRoot/runtime/boom_final/ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "E:\qwen4-boom-llama.cpp-build-stream-avx2",
    [string]$WeightsRoot = "E:\qwen4-boom-models",
    [string]$OutputDir = '.\qwen4-boom-final-benchmark',
    [int]$Runs = 3,
    [int]$MaxTokens = 128,
    [int]$ContextSize = 8192,
    [int]$Threads = 4,
    [string]$GpuLayers = '99',
    [string]$DraftGpuLayers = '0',
    [int]$DraftWidth = 1,
    [int]$PromptRepeat = 1,
    [bool]$CpuMoe = $true,
    [int]$MoeCacheMiB = 0,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$LazyMode = 'on',
    [string]$ReasoningEffort = 'off',
    [string]$Modes = 'baseline',
    [string]$ApiKey,
    [switch]$SkipHashCheck,
    [switch]$NoGuard,
    [int64]$EstimatedRssBytes = 6442450944,
    [int64]$MaxRssBytes = 6442450944,
    [int64]$MinSystemAvailableBytes = 5368709120,
    [int64]$MinDiskFreeBytes = 42949672960,
    [double]$MaxReadBps = 0,
    [double]$MaxPhysicalDiskBps = 0
)

function Get-BoomPhysicalDiskInstance([string]$Path) {
    try {
        $full = [System.IO.Path]::GetFullPath($Path)
        $root = [System.IO.Path]::GetPathRoot($full)
        $letter = $root.TrimEnd("\").TrimEnd(":")
        if (-not $letter) { return $null }
        $part = Get-Partition -DriveLetter $letter -ErrorAction Stop | Select-Object -First 1
        return "$($part.DiskNumber) $($letter):"
    } catch {
        return $null
    }
}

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
        (Join-Path $BuildDir "bin/Release/$exe"),
        (Join-Path $BuildDir "bin/$exe"),
        (Join-Path $BuildDir "Release/$exe"),
        (Join-Path $BuildDir $exe)
    )
    $LlamaServer = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaServer -or -not (Test-Path $LlamaServer)) { throw 'llama-server not found; run .\build.ps1 first or pass -LlamaServer' }

$python = $null
$pythonArgs = @()
if (Get-Command python -ErrorAction SilentlyContinue) { $python = 'python' }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $python = 'py'; $pythonArgs = @('-3') }
else { throw 'Python 3 not found in PATH' }

$script = Join-Path $PSScriptRoot 'runtime/rc1/tools/benchmark_server.py'
if (-not [System.IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path $OutputDir))
}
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

if (-not $NoGuard) {
    $guardScript = Join-Path $PSScriptRoot 'runtime/boom_final/tools/windows_resource_guard.py'
    if (-not (Test-Path $guardScript)) { throw "Resource guard not found: $guardScript" }
    $guardOut = Join-Path $OutputDir 'resource-guard'
    $physicalDiskInstance = Get-BoomPhysicalDiskInstance $OutputDir
    $baseGuardArgs = $pythonArgs + @(
        $guardScript,
        '--output-dir', $guardOut,
        '--label', 'benchmark',
        '--estimated-rss-bytes', "$EstimatedRssBytes",
        '--max-rss-bytes', "$MaxRssBytes",
        '--min-system-available-bytes', "$MinSystemAvailableBytes",
        '--min-disk-free-bytes', "$MinDiskFreeBytes",
        '--use-windows-job',
        '--sample-ms', '100'
    )
    if ($MaxReadBps -gt 0) { $baseGuardArgs += @('--max-read-bps', "$MaxReadBps") }
    if ($physicalDiskInstance) { $baseGuardArgs += @('--physical-disk-instance', $physicalDiskInstance) }
    if ($MaxPhysicalDiskBps -gt 0) { $baseGuardArgs += @('--max-physical-disk-bps', "$MaxPhysicalDiskBps") }
    $guardArgs = $baseGuardArgs + @('--') + @($python) + $cmdArgs
    Write-Output "Starting guarded benchmark. Guard uses a Windows Job Object private-memory hard cap plus RSS/system-memory/disk-free polling and system-wide physical disk telemetry; file-backed cache, per-process physical sectors, VRAM and PCIe remain separate unproven attribution."
    & $python @guardArgs
} else {
    Write-Output 'WARNING: running benchmark without the resource guard. This is not allowed for full-model experiments under the owner development envelope.'
    & $python @cmdArgs
}
if ($LASTEXITCODE -ne 0) { throw "benchmark_server.py failed or was stopped with exit code $LASTEXITCODE; inspect $OutputDir" }
Write-Output "BENCHMARK_COMPLETE artifacts=$OutputDir"
