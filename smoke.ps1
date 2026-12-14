param(
    [string]$ProfilePath = "$PSScriptRoot/runtime/boom_final/ready_profile.json",
    [string]$LlamaServer,
    [string]$BuildDir = "E:\qwen4-boom-llama.cpp-build-stream-avx2",
    [string]$WeightsRoot = "E:\qwen4-boom-models",
    [string]$OutputDir = "E:\qwen4-boom-final-smoke",
    [string]$Image = "$PSScriptRoot/research/phase13/integration/raw/vision-test.png",
    [int]$Port = 9940,
    [int]$Threads = 4,
    [int]$Parallel = 0,
    [int]$Context = 0,
    [int]$MaxTokens = 24,
    [string]$ApiKey,
    [switch]$EnableSpec,
    [switch]$CpuOnly,
    [switch]$SkipHashCheck,
    [switch]$AllowUnguardedLegacySmoke
)

$ErrorActionPreference = 'Stop'

if (-not $AllowUnguardedLegacySmoke) {
    throw "smoke.ps1 is a legacy unguarded mmap/API smoke harness and is not safe as a default full-model launcher. Use .\start.ps1 for the guarded direct-I/O streamed-expert diagnostic, or pass -AllowUnguardedLegacySmoke only for an explicitly bounded legacy experiment."
}

if (-not $LlamaServer) {
    $candidates = @(
        (Join-Path $BuildDir 'bin/Release/llama-server.exe'),
        (Join-Path $BuildDir 'bin/llama-server.exe'),
        (Join-Path $BuildDir 'llama-server.exe')
    )
    $LlamaServer = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaServer -or -not (Test-Path $LlamaServer)) { throw "llama-server not found; run .\build.ps1 first or pass -LlamaServer" }

$python = $null
$pythonArgs = @()
if (Get-Command python -ErrorAction SilentlyContinue) { $python = 'python' }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $python = 'py'; $pythonArgs = @('-3') }
else { throw 'Python 3 not found in PATH' }

$script = Join-Path $PSScriptRoot 'runtime/rc1/tools/smoke_ready.py'
$cmdArgs = $pythonArgs + @(
    $script,
    '--profile', $ProfilePath,
    '--server-exe', $LlamaServer,
    '--weights-root', $WeightsRoot,
    '--output-dir', $OutputDir,
    '--port', "$Port",
    '--threads', "$Threads",
    '--max-tokens', "$MaxTokens"
)
if ($Parallel -gt 0) { $cmdArgs += @('--parallel', "$Parallel") }
if ($Context -gt 0) { $cmdArgs += @('--context', "$Context") }
if (Test-Path $Image) { $cmdArgs += @('--image', $Image) }
if ($ApiKey) { $cmdArgs += @('--api-key', $ApiKey) }
if ($EnableSpec) { $cmdArgs += '--enable-spec' }
if ($CpuOnly) { $cmdArgs += '--cpu-backend' }
if ($SkipHashCheck) { $cmdArgs += '--skip-hash-check' }

& $python @cmdArgs
if ($LASTEXITCODE -ne 0) { throw "smoke_ready.py failed with exit code $LASTEXITCODE; inspect $OutputDir" }
Write-Output "READY_SMOKE_PASS artifacts=$OutputDir"
