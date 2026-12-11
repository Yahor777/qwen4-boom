param(
    [string]$LlamaCppDir = "$env:USERPROFILE\qwen4-boom-llama.cpp",
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [int]$Jobs = 6,
    [switch]$CpuOnly,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'
$PinnedSha = '59b716523f1ba73be12a9f0f51eb4c072b7fa523'

function Invoke-Checked {
    param([string]$File, [string[]]$CommandArgs)
    & $File @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' ')"
    }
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
if ($dirty) {
    throw "llama.cpp checkout has local changes; refusing to modify it: $LlamaCppDir"
}
Invoke-Checked git @('-C', $LlamaCppDir, 'fetch', 'origin', 'master')
Invoke-Checked git @('-C', $LlamaCppDir, 'checkout', '--detach', $PinnedSha)
$actualSha = (& git -C $LlamaCppDir rev-parse HEAD).Trim()
if ($actualSha -ne $PinnedSha) {
    throw "Unexpected llama.cpp revision: $actualSha"
}

$vulkanSetting = if ($CpuOnly) { 'OFF' } else { 'ON' }
Invoke-Checked cmake @('-S', $LlamaCppDir, '-B', $BuildDir, "-DGGML_VULKAN=$vulkanSetting", '-DCMAKE_BUILD_TYPE=Release')
Invoke-Checked cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', "$Jobs", '--target', 'llama-cli', 'llama-server', 'llama-quantize')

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
if (-not $cli -or -not $server -or -not $quantize) {
    throw "Build finished but llama-cli/llama-server/llama-quantize were not all found in $BuildDir"
}

$info = [ordered]@{
    schema_version = 'qwen4-boom.final-build-info.v1'
    upstream = 'https://github.com/ggml-org/llama.cpp'
    pinned_sha = $PinnedSha
    actual_sha = $actualSha
    patched = $false
    llama_cpp_dir = $LlamaCppDir
    build_dir = $BuildDir
    llama_cli = $cli
    llama_server = $server
    llama_quantize = $quantize
    vulkan_requested = (-not $CpuOnly)
    cpu_only = [bool]$CpuOnly
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$infoPath = Join-Path $BuildDir 'qwen4-boom-build-info.json'
$info | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $infoPath
Write-Output "BUILD_READY_STOCK_LLAMACPP $infoPath"
Write-Output "llama-cli: $cli"
Write-Output "llama-server: $server"
Write-Output "llama-quantize: $quantize"
