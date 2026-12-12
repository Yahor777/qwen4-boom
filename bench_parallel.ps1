param(
    [string]$ProfilePath = "$PSScriptRoot/runtime/boom_final/ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "E:\qwen4-boom-llama.cpp-build-stream-avx2",
    [string]$WeightsRoot = "E:\qwen4-boom-models",
    [string]$OutputDir = ".\qwen4-boom-final-parallel-benchmark",
    [string]$ParallelLevels = '1,2,4,8,10',
    [int]$ContextPerSlot = 2048,
    [int]$Port = 9941,
    [int]$Threads = 4,
    [int]$MaxTokens = 24,
    [int]$Repeats = 3,
    [string]$GpuLayers = '0',
    [string]$ApiKey,
    [switch]$EnableSpec,
    [switch]$CpuOnly,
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

if (-not (Test-Path $ProfilePath)) { throw "Ready profile not found: $ProfilePath" }
$profile = Get-Content -Raw -Encoding UTF8 $ProfilePath | ConvertFrom-Json
if (-not $LlamaServer) {
    $candidates = @(
        (Join-Path $BuildDir 'bin/Release/llama-server.exe'),
        (Join-Path $BuildDir 'bin/llama-server.exe'),
        (Join-Path $BuildDir 'llama-server.exe')
    )
    $LlamaServer = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaServer -or -not (Test-Path $LlamaServer)) { throw "llama-server not found; run .\build.ps1 first or pass -LlamaServer" }

$target = Join-Path $WeightsRoot ($profile.target_model -replace '/', [System.IO.Path]::DirectorySeparatorChar)
$draft = if ($profile.mtp -and $profile.mtp.draft_model) { Join-Path $WeightsRoot ($profile.mtp.draft_model -replace '/', [System.IO.Path]::DirectorySeparatorChar) } elseif ($profile.draft_model) { Join-Path $WeightsRoot ($profile.draft_model -replace '/', [System.IO.Path]::DirectorySeparatorChar) } else { $null }
$mmproj = if ($profile.mmproj) { Join-Path $WeightsRoot ($profile.mmproj -replace '/', [System.IO.Path]::DirectorySeparatorChar) } else { $null }
if (-not (Test-Path $target)) { throw "Target model missing: $target. Run .\download.ps1 first." }

$python = $null
$pythonArgs = @()
if (Get-Command python -ErrorAction SilentlyContinue) { $python = 'python' }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $python = 'py'; $pythonArgs = @('-3') }
else { throw 'Python 3 not found in PATH' }

$script = Join-Path $PSScriptRoot 'runtime/rc1/tools/benchmark_concurrent.py'
if (-not [System.IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path $OutputDir))
}
$cmdArgs = $pythonArgs + @(
    $script,
    '--server-exe', $LlamaServer,
    '--target-model', $target,
    '--output-dir', $OutputDir,
    '--parallel-levels', $ParallelLevels,
    '--context-per-slot', "$ContextPerSlot",
    '--port', "$Port",
    '--threads', "$Threads",
    '--gpu-layers', $(if ($CpuOnly) { '0' } else { $GpuLayers }),
    '--max-tokens', "$MaxTokens",
    '--repeats', "$Repeats",
    '--reasoning', 'off'
)
if (-not $CpuOnly) {
    $cmdArgs += @('--cpu-moe', '--moe-cache-mib', '0', '--moe-cache-cpu-share', '0')
} else {
    $cmdArgs += @('--no-cpu-moe', '--moe-cache-mib', '0')
}
if ($mmproj -and (Test-Path $mmproj)) { $cmdArgs += @('--mmproj', $mmproj) }
if ($ApiKey) { $cmdArgs += @('--api-key', $ApiKey) }
if ($EnableSpec) {
    $mtpMode = if ($profile.mtp -and $profile.mtp.mode) { [string]$profile.mtp.mode } else { 'none' }
    if ($mtpMode -eq 'external') {
        if (-not $draft -or -not (Test-Path $draft)) { throw 'External MTP draft missing; run .\download.ps1 first' }
        $cmdArgs += @('--draft-model', $draft)
    } elseif ($mtpMode -ne 'integrated') {
        throw "Speculation requested, but profile MTP mode is $mtpMode"
    }
    $cmdArgs += @('--enable-spec', '--spec-type', 'draft-mtp')
}

if (-not $NoGuard) {
    $guardScript = Join-Path $PSScriptRoot 'runtime/boom_final/tools/windows_resource_guard.py'
    if (-not (Test-Path $guardScript)) { throw "Resource guard not found: $guardScript" }
    $guardOut = Join-Path $OutputDir 'resource-guard'
    $baseGuardArgs = $pythonArgs + @(
        $guardScript,
        '--output-dir', $guardOut,
        '--label', 'parallel-benchmark',
        '--estimated-rss-bytes', "$EstimatedRssBytes",
        '--max-rss-bytes', "$MaxRssBytes",
        '--min-system-available-bytes', "$MinSystemAvailableBytes",
        '--min-disk-free-bytes', "$MinDiskFreeBytes",
        '--use-windows-job',
        '--sample-ms', '100'
    )
    if ($MaxReadBps -gt 0) { $baseGuardArgs += @('--max-read-bps', "$MaxReadBps") }
    $physicalDiskInstance = Get-BoomPhysicalDiskInstance $OutputDir
    if ($physicalDiskInstance) { $baseGuardArgs += @('--physical-disk-instance', $physicalDiskInstance) }
    if ($MaxPhysicalDiskBps -gt 0) { $baseGuardArgs += @('--max-physical-disk-bps', "$MaxPhysicalDiskBps") }
    $guardArgs = $baseGuardArgs + @('--') + @($python) + $cmdArgs
    Write-Output "Starting guarded parallel benchmark. Guard uses a Windows Job Object private-memory hard cap plus RSS/system-memory/disk-free polling; file-backed cache, per-process physical sectors, VRAM and PCIe remain separate unproven attribution."
    & $python @guardArgs
} else {
    Write-Output 'WARNING: running parallel benchmark without the resource guard. This is not allowed for full-model experiments under the owner development envelope.'
    & $python @cmdArgs
}
if ($LASTEXITCODE -ne 0) { throw "benchmark_concurrent.py failed, was stopped, or reported incomplete isolation; inspect $OutputDir" }
Write-Output "PARALLEL_BENCHMARK_PASS artifacts=$OutputDir"
