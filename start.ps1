param(
    [string]$ProfilePath = "$PSScriptRoot\runtime\rc1\ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [string]$WeightsRoot = "$env:USERPROFILE\qwen4-boom-models",
    [string]$TargetModel,
    [string]$DraftModel,
    [string]$Mmproj,
    [int]$Parallel = 0,
    [int]$ContextPerSlot = 0,
    [int]$Port = 0,
    [int]$Threads = 0,
    [string]$GpuLayers,
    [string]$DraftGpuLayers,
    [int]$DraftWidth = 0,
    [string]$ApiKey,
    [switch]$EnableSpec,
    [switch]$Cpu,
    [switch]$SkipHashCheck
)

$ErrorActionPreference = 'Stop'

function Test-FileSha256 {
    param([string]$Path, [string]$Expected, [string]$Label)
    $actual = (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
    if ($actual -ne $Expected.ToLowerInvariant()) { throw "$Label sha256 mismatch: $actual != $Expected" }
}

if (-not (Test-Path $ProfilePath)) { throw "Ready profile not found: $ProfilePath" }
$profile = Get-Content -Raw -Encoding UTF8 $ProfilePath | ConvertFrom-Json
$defaults = $profile.server_defaults

if (-not $LlamaServer) {
    $candidates = @(
        (Join-Path $BuildDir 'bin\Release\llama-server.exe'),
        (Join-Path $BuildDir 'bin\llama-server.exe'),
        (Join-Path $BuildDir 'llama-server.exe')
    )
    $LlamaServer = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaServer -or -not (Test-Path $LlamaServer)) { throw "llama-server not found; run .\build.ps1 first or pass -LlamaServer" }

if (-not $TargetModel) { $TargetModel = Join-Path $WeightsRoot ($profile.target_model -replace '/', [System.IO.Path]::DirectorySeparatorChar) }
if (-not $DraftModel) { $DraftModel = Join-Path $WeightsRoot ($profile.draft_model -replace '/', [System.IO.Path]::DirectorySeparatorChar) }
if (-not $Mmproj) { $Mmproj = Join-Path $WeightsRoot ($profile.mmproj -replace '/', [System.IO.Path]::DirectorySeparatorChar) }
if (-not (Test-Path $TargetModel)) { throw "Target model missing: $TargetModel. Run .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2 first." }
$second = $TargetModel -replace '00001-of-00002\.gguf$', '00002-of-00002.gguf'
if ($TargetModel -ne $second -and -not (Test-Path $second)) { throw "Required second target shard missing: $second" }
if ($EnableSpec -and -not (Test-Path $DraftModel)) { throw "Draft model missing: $DraftModel" }
if (-not $Mmproj -or -not (Test-Path $Mmproj)) { $Mmproj = $null }

if (-not $SkipHashCheck) {
    Test-FileSha256 -Path $TargetModel -Expected $profile.target_sha256 -Label 'target shard1'
    if ($TargetModel -ne $second) { Test-FileSha256 -Path $second -Expected $profile.target_second_sha256 -Label 'target shard2' }
    if ($Mmproj) { Test-FileSha256 -Path $Mmproj -Expected $profile.mmproj_sha256 -Label 'mmproj' }
    if ($EnableSpec) { Test-FileSha256 -Path $DraftModel -Expected $profile.draft_sha256 -Label 'draft' }
}

if ($Parallel -le 0) { $Parallel = [int]$defaults.parallel }
if ($ContextPerSlot -le 0) { $ContextPerSlot = [int]$defaults.context_per_slot }
if ($Port -le 0) { $Port = [int]$defaults.port }
if ($Threads -le 0) { $Threads = [int]$defaults.threads }
if (-not $GpuLayers) { $GpuLayers = if ($Cpu) { '0' } else { [string]$defaults.gpu_layers } }
if (-not $DraftGpuLayers) { $DraftGpuLayers = [string]$defaults.draft_gpu_layers }
if ($DraftWidth -le 0) { $DraftWidth = [int]$defaults.draft_width }
$totalContext = $Parallel * $ContextPerSlot

if (Test-Path $WeightsRoot) {
    $driveName = (Split-Path -Qualifier (Resolve-Path $WeightsRoot).Path).TrimEnd(':')
    $drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
    if ($drive -and $drive.Free -lt 5GB) { Write-Warning "Less than 5GB free disk remains near weights root; model files are verified but scratch space is limited." }
}

$serverArgs = @(
    '-m', $TargetModel,
    '-c', "$totalContext",
    '--host', '127.0.0.1',
    '--port', "$Port",
    '--parallel', "$Parallel",
    '--cont-batching',
    '--metrics',
    '-t', "$Threads",
    '-ngl', $GpuLayers,
    '--lazy-mode', [string]$defaults.lazy_mode,
    '--load-mode', 'mmap',
    '--reasoning-effort', [string]$defaults.reasoning_effort
)
if ($Mmproj) { $serverArgs += @('--mmproj', $Mmproj) }
if ($ApiKey) { $serverArgs += @('--api-key', $ApiKey) }
if ($EnableSpec) {
    $serverArgs += @('-md', $DraftModel, '--spec-type', 'draft-dflash2', '--spec-draft-n-max', "$DraftWidth", '-ngld', $DraftGpuLayers)
}

Write-Output "STARTING_READY_SERVER profile=$($profile.profile_id) parallel=$Parallel context_per_slot=$ContextPerSlot total_context=$totalContext port=$Port"
Write-Output "SPECULATIVE_DEFAULT_DISABLED because Phase13 strict exactness failed; use -EnableSpec only for diagnostics."
Write-Output "Press Ctrl+C for graceful shutdown."
& $LlamaServer @serverArgs
if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE" }
