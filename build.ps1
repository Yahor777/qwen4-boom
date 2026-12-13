param(
    [string]$LlamaCppDir = "E:\qwen4-boom-llama.cpp-stream-worktree",
    [string]$BuildDir = "E:\qwen4-boom-llama.cpp-build-stream-avx2",
    [string]$PatchPath = "$PSScriptRoot/runtime/boom_final/patches/llama_cpp_full_local_diff_59b7165.patch",
    [string]$ExpectedPatchSha256 = '783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71',
    [int]$Jobs = 4,
    [switch]$CpuOnly,
    [switch]$StockRuntime,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

# Keep compiler/build temporary files on E: with the rest of the project artifacts.
$BuildTemp = 'E:\qwen4-boom-temp'
New-Item -ItemType Directory -Force $BuildTemp | Out-Null
$env:TEMP = $BuildTemp
$env:TMP = $BuildTemp

$PinnedSha = '59b716523f1ba73be12a9f0f51eb4c072b7fa523'

$patchSha256 = $null
if (Test-Path $PatchPath) {
    $patchSha256 = (Get-FileHash -Algorithm SHA256 $PatchPath).Hash.ToLowerInvariant()
    if (-not $StockRuntime -and $patchSha256 -ne $ExpectedPatchSha256.ToLowerInvariant()) {
        throw "Runtime patch sha256 mismatch: expected $ExpectedPatchSha256, got $patchSha256. Refusing to build an unverified runtime patch."
    }
}

function Invoke-Checked {
    param([string]$File, [string[]]$CommandArgs)
    & $File @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' ')"
    }
}

function Test-GitApply {
    param([string]$Dir, [string]$Patch, [switch]$Reverse)
    $gitArgs = @('-C', $Dir, 'apply', '--check')
    if ($Reverse) { $gitArgs += '--reverse' }
    $gitArgs += $Patch
    & git @gitArgs 2>$null
    return ($LASTEXITCODE -eq 0)
}

foreach ($tool in @('git', 'cmake')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required tool not found in PATH: $tool"
    }
}
if (($IsWindows -or $env:OS -eq 'Windows_NT') -and -not $CpuOnly) {
    Write-Output 'Vulkan build requested. Install the Vulkan SDK if CMake cannot find glslc/shaderc.'
}

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}
if (-not (Test-Path $LlamaCppDir)) {
    Invoke-Checked git @('clone', '--filter=blob:none', 'https://github.com/ggml-org/llama.cpp.git', $LlamaCppDir)
}

$dirty = (& git -C $LlamaCppDir status --porcelain)
$patchApplied = $false
if ($dirty) {
    if (-not $StockRuntime -and (Test-Path $PatchPath) -and (Test-GitApply -Dir $LlamaCppDir -Patch $PatchPath -Reverse)) {
        $patchApplied = $true
        Write-Output 'Existing llama.cpp checkout already has the Qwen4-Boom runtime patch; reusing it.'
    } else {
        throw "llama.cpp checkout has local changes that do not exactly match the canonical Qwen4-Boom patch; refusing to modify it. Use a clean separate -LlamaCppDir or restore the streaming worktree manually: $LlamaCppDir"
    }
} else {
    Invoke-Checked git @('-C', $LlamaCppDir, 'fetch', 'origin', 'master')
    Invoke-Checked git @('-C', $LlamaCppDir, 'checkout', '--detach', $PinnedSha)
}
$actualSha = (& git -C $LlamaCppDir rev-parse HEAD).Trim()
if ($actualSha -ne $PinnedSha) {
    throw "Unexpected llama.cpp revision: $actualSha"
}
if (-not $patchApplied -and -not $StockRuntime) {
    if (-not (Test-Path $PatchPath)) { throw "Runtime patch not found: $PatchPath" }
    Invoke-Checked git @('-C', $LlamaCppDir, 'apply', $PatchPath)
    $patchApplied = $true
}

$vulkanSetting = if ($CpuOnly) { 'OFF' } else { 'ON' }
Invoke-Checked cmake @('-S', $LlamaCppDir, '-B', $BuildDir, "-DGGML_VULKAN=$vulkanSetting", '-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=OFF', '-DGGML_AVX2=ON', '-DGGML_BMI2=ON')
Invoke-Checked cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', "$Jobs", '--target', 'llama-cli', 'llama-server', 'llama-quantize', 'llama-speculative-simple', 'llama-mtmd-cli', 'llama-completion')

function Find-BuiltExe {
    param([string]$Name)
    $exe = if ($IsWindows -or $env:OS -eq 'Windows_NT') { "$Name.exe" } else { $Name }
    $candidates = @(
        (Join-Path $BuildDir "bin/Release/$exe"),
        (Join-Path $BuildDir "bin/$exe"),
        (Join-Path $BuildDir "Release/$exe"),
        (Join-Path $BuildDir $exe)
    )
    return $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

$cli = Find-BuiltExe 'llama-cli'
$server = Find-BuiltExe 'llama-server'
$quantize = Find-BuiltExe 'llama-quantize'
$specsimple = Find-BuiltExe 'llama-speculative-simple'
if (-not $cli -or -not $server -or -not $quantize) {
    throw "Build finished but llama-cli/llama-server/llama-quantize were not all found in $BuildDir"
}

$info = [ordered]@{
    schema_version = 'qwen4-boom.final-build-info.v1'
    upstream = 'https://github.com/ggml-org/llama.cpp'
    pinned_sha = $PinnedSha
    actual_sha = $actualSha
    patched = [bool]$patchApplied
    patch_path = if ($patchApplied) { $PatchPath } else { $null }
    patch_sha256 = if ($patchApplied) { $patchSha256 } else { $null }
    llama_cpp_dir = $LlamaCppDir
    build_dir = $BuildDir
    llama_cli = $cli
    llama_server = $server
    llama_server_sha256 = (Get-FileHash -Algorithm SHA256 $server).Hash.ToLowerInvariant()
    llama_quantize = $quantize
    llama_speculative_simple = $specsimple
    vulkan_requested = (-not $CpuOnly)
    cpu_only = [bool]$CpuOnly
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$infoPath = Join-Path $BuildDir 'qwen4-boom-build-info.json'
$info | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $infoPath
Write-Output "BUILD_READY_QWEN4_BOOM_RUNTIME $infoPath"
Write-Output "llama-cli: $cli"
Write-Output "llama-server: $server"
Write-Output "llama-quantize: $quantize"
if ($specsimple) { Write-Output "llama-speculative-simple: $specsimple" }
