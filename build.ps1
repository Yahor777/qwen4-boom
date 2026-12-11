param(
    [string]$LlamaCppDir = "$env:USERPROFILE\qwen4-boom-llama.cpp",
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [int]$Jobs = 6,
    [switch]$CpuOnly,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$UpstreamSha = '39e0748777b8a47d1cf513f5f094fe7fc27f62df'
$ExpectedPatchSha256 = '82c9a69dbddff890bc8c5f0443cde547d86238acec4ee38a6c16aba256141839'
$DflashPatch = Join-Path $PSScriptRoot 'experiments\phase12\integration\patches\llama-master-39e074877-dflash2-backport.patch'

function Invoke-Checked {
    param(
        [string]$File,
        [string[]]$CommandArgs
    )
    & $File @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' ')"
    }
}

if ($PSVersionTable.PSVersion.Major -lt 5) {
    throw "PowerShell 5 or newer is required; detected $($PSVersionTable.PSVersion)"
}
foreach ($tool in @('git', 'cmake')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool not found in PATH: $tool"
    }
}
if ($IsWindows -or $env:OS -eq 'Windows_NT') {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if ((Test-Path $vswhere) -eq $false -and -not (Get-Command cl -ErrorAction SilentlyContinue)) {
        Write-Warning 'MSVC compiler was not detected. CMake will fail unless a Visual Studio C++ workload or another supported compiler is configured.'
    }
}
if (-not $CpuOnly -and -not (Get-Command glslc -ErrorAction SilentlyContinue)) {
    Write-Warning 'glslc/Vulkan SDK was not detected in PATH. CMake may still use a bundled shader compiler, but install the Vulkan SDK if configuration fails.'
}

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

if (-not (Test-Path $LlamaCppDir)) {
    Invoke-Checked git @('clone', '--filter=blob:none', 'https://github.com/ggml-org/llama.cpp.git', $LlamaCppDir)
}

if (-not (Test-Path $DflashPatch)) {
    throw "Required Qwen4 DFlash2 backport patch missing: $DflashPatch"
}
function Get-TextFileSha256LfNormalized {
    param([string]$Path)
    $text = [System.IO.File]::ReadAllText($Path)
    $normalized = $text.Replace("`r`n", "`n").Replace("`r", "`n")
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($normalized)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

$patchSha = Get-TextFileSha256LfNormalized -Path $DflashPatch
if ($patchSha -ne $ExpectedPatchSha256) {
    throw "DFlash2 backport patch sha256 mismatch after LF normalization: $patchSha != $ExpectedPatchSha256"
}

# If this script previously applied the integration patch, remove it before the
# cleanliness check so reruns are deterministic. The reverse application is
# expected to fail on a fresh checkout, so do not use Invoke-Checked here.
$patchAlreadyApplied = $false
try {
    [void](& git -C $LlamaCppDir apply --reverse --check $DflashPatch 2>&1)
    $patchAlreadyApplied = ($LASTEXITCODE -eq 0)
} catch {
    $patchAlreadyApplied = $false
}
if ($patchAlreadyApplied) {
    Invoke-Checked git @('-C', $LlamaCppDir, 'apply', '--reverse', $DflashPatch)
}

$dirty = (& git -C $LlamaCppDir status --porcelain)
if ($dirty) {
    throw "llama.cpp checkout has local changes; refusing to modify it: $LlamaCppDir"
}

Invoke-Checked git @('-C', $LlamaCppDir, 'fetch', 'origin', 'master')
Invoke-Checked git @('-C', $LlamaCppDir, 'checkout', '--detach', $UpstreamSha)
Invoke-Checked git @('-C', $LlamaCppDir, 'apply', '--whitespace=nowarn', $DflashPatch)
$actualSha = (& git -C $LlamaCppDir rev-parse HEAD).Trim()
if ($actualSha -ne $UpstreamSha) {
    throw "Unexpected llama.cpp revision: $actualSha"
}

$vulkanSetting = if ($CpuOnly) { 'OFF' } else { 'ON' }
Invoke-Checked cmake @('-S', $LlamaCppDir, '-B', $BuildDir, "-DGGML_VULKAN=$vulkanSetting", '-DCMAKE_BUILD_TYPE=Release')
Invoke-Checked cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', "$Jobs", '--target', 'llama-cli', 'llama-server')

$cliCandidates = @(
    (Join-Path $BuildDir 'bin\Release\llama-cli.exe'),
    (Join-Path $BuildDir 'bin\llama-cli.exe'),
    (Join-Path $BuildDir 'llama-cli.exe')
)
$serverCandidates = @(
    (Join-Path $BuildDir 'bin\Release\llama-server.exe'),
    (Join-Path $BuildDir 'bin\llama-server.exe'),
    (Join-Path $BuildDir 'llama-server.exe')
)
$cli = $cliCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
$server = $serverCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $cli -or -not $server) {
    throw "Build finished but llama-cli/llama-server were not found in $BuildDir"
}

$info = [ordered]@{
    schema_version = 'qwen4-boom.phase12-build-info.v1'
    upstream = 'https://github.com/ggml-org/llama.cpp master + local qwen4exp DFlash2 backport integration patch'
    pinned_sha = $UpstreamSha
    actual_sha = $actualSha
    dflash2_backport_patch = $DflashPatch
    llama_cpp_dir = $LlamaCppDir
    build_dir = $BuildDir
    llama_cli = $cli
    llama_server = $server
    vulkan_requested = (-not $CpuOnly)
    cpu_only = [bool]$CpuOnly
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$infoPath = Join-Path $BuildDir 'qwen4-boom-build-info.json'
$info | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $infoPath
Write-Output "BUILD_READY_UPSTREAM_REFERENCE $infoPath"
Write-Output "llama-cli: $cli"
Write-Output "llama-server: $server"
