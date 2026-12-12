param(
    [string]$ProfilePath = "$PSScriptRoot/runtime/boom_final/ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [string]$WeightsRoot = "$env:USERPROFILE\qwen4-boom-models",
    [int]$Port = 9940,
    [int]$Parallel = 10,
    [int]$ContextPerSlot = 2048,
    [int]$Threads = 4,
    [string]$GpuLayers = '99',
    [int]$MoeCacheMiB = 0,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$ApiKey,
    [switch]$CpuOnly,
    [switch]$NoVision,
    [switch]$EnableMtp,
    [switch]$DisableAdaptiveMtp,
    [int]$SpecDraftNMax = 3,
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
if (-not $LlamaServer -or -not (Test-Path $LlamaServer)) {
    throw 'llama-server not found; run .\build.ps1 first or pass -LlamaServer'
}

$target = Join-Path $WeightsRoot ($profile.target_model -replace '/', [System.IO.Path]::DirectorySeparatorChar)
$mmproj = Join-Path $WeightsRoot ($profile.mmproj -replace '/', [System.IO.Path]::DirectorySeparatorChar)
if (-not (Test-Path $target)) { throw "Target model missing: $target. Run .\download.ps1 first." }
if (-not $NoVision -and -not (Test-Path $mmproj)) { throw "Vision projector missing: $mmproj. Run .\download.ps1 first or pass -NoVision." }
if (-not $SkipHashCheck) {
    Test-FileSha256 -Path $target -Expected $profile.target_sha256 -Label 'target model'
    if (-not $NoVision) { Test-FileSha256 -Path $mmproj -Expected $profile.mmproj_sha256 -Label 'Q8 vision projector' }
}

if ($CpuOnly) { $GpuLayers = '0' }
if ($Parallel -lt 1) { throw 'Parallel must be at least 1' }
if ($ContextPerSlot -lt 256) { throw 'ContextPerSlot must be at least 256' }
$totalContext = $Parallel * $ContextPerSlot

$serverArgs = @(
    '-m', $target,
    '-c', "$totalContext",
    '--host', '127.0.0.1',
    '--port', "$Port",
    '--parallel', "$Parallel",
    '--cont-batching',
    '--metrics',
    '--jinja',
    '-t', "$Threads",
    '-ngl', $GpuLayers,
    '--lazy-mode', 'on',
    '--load-mode', 'mmap',
    '--reasoning', 'off'
)
if (-not $CpuOnly) {
    $serverArgs += @('-cmoe', '--moe-cache-mib', "$MoeCacheMiB", '--moe-cache-cpu-share', "$MoeCacheCpuShare")
}
if (-not $NoVision) { $serverArgs += @('--mmproj', $mmproj) }
if ($ApiKey) { $serverArgs += @('--api-key', $ApiKey) }

$mtpMode = 'none'
if ($profile.mtp -and $profile.mtp.mode) { $mtpMode = [string]$profile.mtp.mode }
if ($EnableMtp -and $mtpMode -ne 'none') {
    if ($mtpMode -eq 'external') {
        if (-not $profile.mtp.draft_model) { throw 'Profile MTP mode is external but draft_model is missing' }
        $draft = Join-Path $WeightsRoot ($profile.mtp.draft_model -replace '/', [System.IO.Path]::DirectorySeparatorChar)
        if (-not (Test-Path $draft)) { throw "MTP draft missing: $draft. Run .\download.ps1 first." }
        if (-not $SkipHashCheck) { Test-FileSha256 -Path $draft -Expected $profile.mtp.draft_sha256 -Label 'MTP draft model' }
        $serverArgs += @('-md', $draft)
    } elseif ($mtpMode -ne 'integrated') {
        throw "Unsupported MTP mode in profile: $mtpMode"
    }
    $serverArgs += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$SpecDraftNMax")
    if ($DisableAdaptiveMtp) { $env:LLAMA_SERVER_SPEC_ADAPTIVE = '0' } else { $env:LLAMA_SERVER_SPEC_ADAPTIVE = '1' }
}

Write-Output "STARTING_QWEN4_BOOM_FINAL_CANDIDATE profile=$($profile.profile_id) status=$($profile.status)"
Write-Output "parallel=$Parallel context_per_slot=$ContextPerSlot total_context=$totalContext gpu_layers=$GpuLayers port=$Port threads=$Threads"
Write-Output "mtp_mode=$(if ($EnableMtp) { $mtpMode } else { 'disabled' }) spec_n_max=$SpecDraftNMax adaptive=$(-not $DisableAdaptiveMtp)"
Write-Output 'Accepted-token speed is the only valid generation speed measure; rejected speculative drafts are not output.'
Write-Output 'Press Ctrl+C for graceful shutdown.'
& $LlamaServer @serverArgs
if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE" }
