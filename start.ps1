param(
    [string]$ProfilePath = "$PSScriptRoot/runtime/boom_final/ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "E:\qwen4-boom-llama.cpp-build-stream-avx2",
    [string]$WeightsRoot = "E:\qwen4-boom-models",
    [int]$Port = 9940,
    [int]$Parallel = 1,
    [int]$ContextPerSlot = 512,
    [int]$Threads = 4,
    [string]$GpuLayers = '99',
    [int]$MoeCacheMiB = 1024,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$ApiKey,
    [switch]$CpuOnly,
    [switch]$NoVision,
    [switch]$EnableMtp,
    [switch]$DisableAdaptiveMtp,
    [int]$SpecDraftNMax = 3,
    [switch]$SkipHashCheck,
    [int]$Batch = 2,
    [int]$MicroBatch = 2,
    [string]$CacheTypeK = 'q8_0',
    [string]$CacheTypeV = 'f16',
    [string]$LoadMode = 'dio',
    [long]$IoMaxBps = 800000000,
    [long]$PhysicalDiskMaxBps = 1400000000,
    [long]$IoStageBytes = 8388608,
    [long]$MaxGpuDedicatedUsageBytes = 8053063680,
    [switch]$DisableStreamExperts,
    [switch]$ExpertStreamPipeline,
    [switch]$ExpertStreamParallelRead,
    [switch]$AllowUnguarded,
    [string]$GuardOutputDir = 'E:\qwen4-boom-assistant\start_guard',
    [string]$ExpectedAdditionalPatchSha256 = 'f232f697561eab2f94d77c2c5983e7fc70e742335fee02a689ab053fc146ad37',
    [string]$PhysicalDiskInstance = '2 E:'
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

$buildInfoPath = Join-Path $BuildDir 'qwen4-boom-build-info.json'
if (-not (Test-Path $buildInfoPath)) {
    throw "Canonical build-info manifest missing: $buildInfoPath. Run .\build.ps1; existing unversioned binaries are diagnostic-only and are not accepted."
}
$buildInfo = Get-Content -Raw -Encoding UTF8 $buildInfoPath | ConvertFrom-Json
$expectedPatchSha256 = '783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71'
if ($buildInfo.pinned_sha -ne '59b716523f1ba73be12a9f0f51eb4c072b7fa523') { throw "Build-info pinned_sha mismatch: $($buildInfo.pinned_sha)" }
$patchShaOk = ($null -ne $buildInfo.patch_sha256) -and ($buildInfo.patch_sha256.ToLowerInvariant() -eq $expectedPatchSha256)
if (-not $patchShaOk) { throw "Build-info patch sha256 mismatch: $($buildInfo.patch_sha256)" }
if (-not $buildInfo.tree_exact_match -and -not $buildInfo.additional_tree_exact_match) { throw 'Build-info does not certify exact canonical or additive runtime tree match; refusing to start an unversioned diagnostic binary.' }
if ($ExpectedAdditionalPatchSha256) {
    if (-not $buildInfo.additional_patch_sha256 -or $buildInfo.additional_patch_sha256.ToLowerInvariant() -ne $ExpectedAdditionalPatchSha256.ToLowerInvariant()) { throw "Build-info additional patch sha256 mismatch: $($buildInfo.additional_patch_sha256)" }
    if (-not $buildInfo.additional_tree_exact_match) { throw 'Build-info does not certify exact additional runtime tree match; refusing to start an unversioned diagnostic binary.' }
} elseif ($buildInfo.additional_patch_sha256) {
    throw "Build-info contains additional runtime patch $($buildInfo.additional_patch_sha256), but no -ExpectedAdditionalPatchSha256 was supplied; refusing unversioned additive provenance."
}
if (-not $buildInfo.llama_server_sha256) { throw 'Build-info missing llama_server_sha256.' }
Test-FileSha256 -Path $LlamaServer -Expected $buildInfo.llama_server_sha256 -Label 'llama-server binary vs build-info'
Write-Output "Canonical runtime source/binary provenance PASS (diagnostic only): patch=$expectedPatchSha256 server_sha256=$($buildInfo.llama_server_sha256)"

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
    '-b', "$Batch",
    '-ub', "$MicroBatch",
    '-ctk', "$CacheTypeK",
    '-ctv', "$CacheTypeV",
    '--fit', 'off',
    '--load-mode', $LoadMode,
    '--reasoning', 'off'
)
if (-not $CpuOnly) {
    $serverArgs += @('--moe-cache-mib', "$MoeCacheMiB", '--moe-cache-cpu-share', "$MoeCacheCpuShare")
}
if (-not $NoVision) { $serverArgs += @('--mmproj', $mmproj) }
$serverArgs += @('--no-webui')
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

$streamExperts = -not $DisableStreamExperts
if ($CpuOnly -and $streamExperts) {
    throw 'Streamed experts require the GPU/external-backend path. Use GPU mode, or explicitly pass -DisableStreamExperts for the old mmap diagnostic.'
}
if ($streamExperts -and $LoadMode -ne 'dio') {
    throw 'Streamed experts require -LoadMode dio; buffered or mmap expert streaming is disallowed.'
}
if ($streamExperts -and $MoeCacheMiB -le 0) {
    throw 'Streamed experts require a nonzero -MoeCacheMiB.'
}
if ($streamExperts) {
    $env:LLAMA_BOOM_STREAM_EXPERTS = '1'
    $env:LLAMA_BOOM_IO_FAIL_CLOSED = '1'
} else {
    Remove-Item Env:LLAMA_BOOM_STREAM_EXPERTS -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_BOOM_IO_FAIL_CLOSED -ErrorAction SilentlyContinue
    if ($LoadMode -eq 'dio' -and -not $AllowUnguarded) {
        Write-Output 'WARNING: direct-I/O load without streamed experts is unusual; guard remains enabled.'
    }
}

if ($ExpertStreamPipeline) {
    if (-not $streamExperts) { throw '-ExpertStreamPipeline requires streamed experts.' }
    $env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE = '1'
} else {
    Remove-Item Env:LLAMA_BOOM_EXPERT_STREAM_PIPELINE -ErrorAction SilentlyContinue
}
if ($ExpertStreamParallelRead) {
    if (-not $ExpertStreamPipeline) { throw '-ExpertStreamParallelRead requires -ExpertStreamPipeline.' }
    $env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ = '1'
} else {
    Remove-Item Env:LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ -ErrorAction SilentlyContinue
}

if ($IoMaxBps -gt 0) {
    $env:LLAMA_BOOM_IO_MAX_BPS = "$IoMaxBps"
} else {
    Remove-Item Env:LLAMA_BOOM_IO_MAX_BPS -ErrorAction SilentlyContinue
}
if ($IoStageBytes -gt 0) {
    $env:LLAMA_BOOM_IO_STAGE_BYTES = "$IoStageBytes"
} else {
    Remove-Item Env:LLAMA_BOOM_IO_STAGE_BYTES -ErrorAction SilentlyContinue
}

Write-Output "STARTING_QWEN4_BOOM_FINAL_CANDIDATE profile=$($profile.profile_id) status=$($profile.status)"
Write-Output "parallel=$Parallel context_per_slot=$ContextPerSlot total_context=$totalContext gpu_layers=$GpuLayers port=$Port threads=$Threads batch=$Batch ubatch=$MicroBatch"
Write-Output "load_mode=$LoadMode stream_experts=$streamExperts expert_stream_pipeline=$ExpertStreamPipeline expert_stream_parallel_read=$ExpertStreamParallelRead moe_cache_mib=$MoeCacheMiB io_max_bps=$IoMaxBps physical_disk_max_bps=$PhysicalDiskMaxBps io_stage_bytes=$IoStageBytes cache_k=$CacheTypeK cache_v=$CacheTypeV guarded=$(-not $AllowUnguarded)"
if ($CacheTypeK -ne 'f16' -or $CacheTypeV -ne 'f16') {
    Write-Output 'cache quantization reduces memory but has nonzero production distribution change and unproven quality ranking; it is not production-lossless or RELEASE_GO evidence'
}
Write-Output "mtp_mode=$(if ($EnableMtp) { $mtpMode } else { 'disabled' }) spec_n_max=$SpecDraftNMax adaptive=$(-not $DisableAdaptiveMtp)"
Write-Output 'Accepted-token speed is the only valid generation speed measure; rejected speculative drafts are not output.'
Write-Output 'This is a guarded diagnostic fallback, not RELEASE_GO. Acceptance profile v1 diagnostic: model VRAM cap 6 GiB, system-wide GPU safety stop 7.5 GiB (512MiB device headroom on an 8GiB RX570), and provisional physical SSD cap 1,400,000,000 B/s. Press Ctrl+C for graceful shutdown.'

if ($AllowUnguarded) {
    Write-Output 'WARNING: running llama-server without the resource guard because -AllowUnguarded was explicitly passed.'
    & $LlamaServer @serverArgs
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE" }
    return
}

$guardScript = Join-Path $PSScriptRoot 'runtime/boom_final/tools/windows_resource_guard.py'
if (-not (Test-Path $guardScript)) { throw "Resource guard not found: $guardScript" }
$pythonCmd = Get-Command python.exe -ErrorAction SilentlyContinue
if (-not $pythonCmd) { $pythonCmd = Get-Command python -ErrorAction SilentlyContinue }
if (-not $pythonCmd) { throw 'python not found in PATH; required for the resource guard. Pass -AllowUnguarded only if you intentionally accept the risk.' }
New-Item -ItemType Directory -Force $GuardOutputDir | Out-Null
$env:LLAMA_BOOM_IO_RATE_LEDGER = Join-Path $GuardOutputDir 'io_rate_ledger.json'
$env:LLAMA_BOOM_EXPERT_STREAM_STATS_JSON = Join-Path $GuardOutputDir 'expert_stream_stats.json'
$env:GGML_VK_ALLOC_LEDGER = Join-Path $GuardOutputDir 'vk_alloc_ledger.jsonl'
$env:GGML_VK_MEMORY_LOGGER = '1'

$guardArgs = @(
    $guardScript,
    '--output-dir', $GuardOutputDir,
    '--label', 'qwen4boom_start_guarded',
    '--estimated-rss-bytes', '2147483648',
    '--max-rss-bytes', '2147483648',
    '--use-windows-job',
    '--windows-job-memory-bytes', '5905580032',
    '--min-system-available-bytes', '5368709120',
    '--min-disk-free-bytes', '42949672960',
    '--max-gpu-dedicated-usage-bytes', "$MaxGpuDedicatedUsageBytes",
    '--affinity', '0,1,2,3',
    '--sample-ms', '250'
)
if ($PhysicalDiskInstance) {
    $guardArgs += @('--physical-disk-instance', $PhysicalDiskInstance, '--max-physical-disk-bps', "$PhysicalDiskMaxBps")
}
$guardArgs += @('--keep-created-files', '--', $LlamaServer)
$guardArgs += $serverArgs

$pythonExe = $pythonCmd.Source
& $pythonExe @guardArgs
if ($LASTEXITCODE -ne 0) { throw "guarded llama-server exited with code $LASTEXITCODE" }
