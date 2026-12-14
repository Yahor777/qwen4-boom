param(
    [string]$LlamaCppDir = "E:\qwen4-boom-llama.cpp-stream-worktree",
    [string]$BuildDir = "E:\qwen4-boom-llama.cpp-build-stream-avx2",
    [string]$PatchPath = "$PSScriptRoot/runtime/boom_final/patches/llama_cpp_full_local_diff_59b7165.patch",
    [string]$ExpectedPatchSha256 = '783f5c1c6b755c6f8a3ccdfeb07497c02d198091ee2f260934b8173b9f851e71',
    [string]$TreeManifestPath = "$PSScriptRoot/runtime/boom_final/patches/CANONICAL_RUNTIME_TREE_MANIFEST.json",
    [string]$ExpectedTreeManifestSha256 = '61844c02db89013d455b552a6d588fe095a1fccc835a69fad673821275200cc9',
    [string]$AdditionalPatchPath = "$PSScriptRoot/runtime/boom_final/patches/llama-pr65-io-vkalloc-expertpipe-qd2-splithead-vulkanexact-mtpub-parout-mtpres-rollup-v134-dflash2attntap-splithead-groupedmm.patch",
    [string]$ExpectedAdditionalPatchSha256 = 'f232f697561eab2f94d77c2c5983e7fc70e742335fee02a689ab053fc146ad37',
    [string]$AdditionalTreeManifestPath = "$PSScriptRoot/runtime/boom_final/patches/IO_VKALLOC_EXPERTPIPE_QD2_SPLITHEAD_VULKANEXACT_MTPUB_PAROUT_MTPRES_RUNTIME_TREE_MANIFEST_V134_DFLASH2ATTNTAP_SPLITHEAD_GROUPEDMM.json",
    [string]$ExpectedAdditionalTreeManifestSha256 = '3c540ee6b781ebc0534b4b38fcfaadd75b42310abc3658bec1fcc430fe94b568',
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

$useAdditionalPatch = -not [string]::IsNullOrWhiteSpace($AdditionalPatchPath)
$additionalPatchSha256 = $null
if ($useAdditionalPatch) {
    if (-not (Test-Path $AdditionalPatchPath)) { throw "Additional runtime patch not found: $AdditionalPatchPath" }
    if ([string]::IsNullOrWhiteSpace($ExpectedAdditionalPatchSha256)) { throw 'ExpectedAdditionalPatchSha256 is required when AdditionalPatchPath is used.' }
    $additionalPatchSha256 = (Get-FileHash -Algorithm SHA256 $AdditionalPatchPath).Hash.ToLowerInvariant()
    if ($additionalPatchSha256 -ne $ExpectedAdditionalPatchSha256.ToLowerInvariant()) {
        throw "Additional runtime patch sha256 mismatch: expected $ExpectedAdditionalPatchSha256, got $additionalPatchSha256. Refusing to build an unverified runtime patch."
    }
    if ([string]::IsNullOrWhiteSpace($AdditionalTreeManifestPath) -or [string]::IsNullOrWhiteSpace($ExpectedAdditionalTreeManifestSha256)) {
        throw 'AdditionalTreeManifestPath and ExpectedAdditionalTreeManifestSha256 are required when AdditionalPatchPath is used.'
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

function Test-CanonicalRuntimeTree {
    param([string]$Dir, [string]$ManifestPath, [string]$ExpectedManifestSha256, [string]$ExpectedPatchSha256)
    if (-not (Test-Path $ManifestPath)) { throw "Canonical runtime tree manifest not found: $ManifestPath" }
    $manifestSha256 = (Get-FileHash -Algorithm SHA256 $ManifestPath).Hash.ToLowerInvariant()
    if ($manifestSha256 -ne $ExpectedManifestSha256.ToLowerInvariant()) {
        throw "Canonical runtime tree manifest sha256 mismatch: expected $ExpectedManifestSha256, got $manifestSha256"
    }
    $manifest = Get-Content -Raw -Encoding UTF8 $ManifestPath | ConvertFrom-Json
    if ($manifest.pinned_sha -ne $PinnedSha -or $manifest.patch_sha256.ToLowerInvariant() -ne $ExpectedPatchSha256.ToLowerInvariant()) {
        throw 'Runtime tree manifest does not match the pinned upstream revision or expected patch hash.'
    }
    $statusLines = @(& git -C $Dir status --porcelain)
    $actualEntries = @{}
    foreach ($line in $statusLines) {
        if ($line.Length -lt 4) { continue }
        $status = $line.Substring(0, 2).Trim()
        $path = $line.Substring(3)
        if ($path.Contains(' -> ')) { throw "Unsupported renamed path in llama.cpp worktree status: $path" }
        $actualEntries[$path] = $status
    }
    $expectedEntries = @{}
    foreach ($file in $manifest.files) { $expectedEntries[$file.path] = [string]$file.worktree_status }
    $actualPaths = @($actualEntries.Keys | Sort-Object)
    $expectedPaths = @($expectedEntries.Keys | Sort-Object)
    if (($actualPaths -join "`n") -ne ($expectedPaths -join "`n")) {
        throw "llama.cpp worktree file set does not exactly match the canonical runtime manifest. Actual count=$($actualPaths.Count), expected count=$($expectedPaths.Count). Refusing diagnostic build."
    }
    foreach ($file in $manifest.files) {
        $path = [string]$file.path
        if ($actualEntries[$path] -ne [string]$file.worktree_status) {
            throw "llama.cpp worktree status mismatch for ${path}: actual $($actualEntries[$path]), expected $($file.worktree_status)"
        }
        $fullPath = Join-Path $Dir ($path -replace '/', [System.IO.Path]::DirectorySeparatorChar)
        if (-not (Test-Path $fullPath)) { throw "Canonical runtime file missing: $fullPath" }
        $actualHash = (Get-FileHash -Algorithm SHA256 $fullPath).Hash.ToLowerInvariant()
        if ($actualHash -ne ([string]$file.sha256).ToLowerInvariant()) {
            throw "Canonical runtime file sha256 mismatch for ${path}: expected $($file.sha256), got $actualHash"
        }
        $actualBytes = (Get-Item $fullPath).Length
        if ($actualBytes -ne [int64]$file.bytes) {
            throw "Canonical runtime file size mismatch for ${path}: expected $($file.bytes), got $actualBytes"
        }
    }
    return $true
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
$additionalPatchApplied = $false
$treeExactMatch = $false
$additionalTreeExactMatch = $false
if ($dirty) {
    if ($useAdditionalPatch -and (Test-GitApply -Dir $LlamaCppDir -Patch $AdditionalPatchPath -Reverse)) {
        $patchApplied = $true
        $additionalPatchApplied = $true
        $additionalTreeExactMatch = Test-CanonicalRuntimeTree -Dir $LlamaCppDir -ManifestPath $AdditionalTreeManifestPath -ExpectedManifestSha256 $ExpectedAdditionalTreeManifestSha256 -ExpectedPatchSha256 $ExpectedAdditionalPatchSha256
        Write-Output 'Existing llama.cpp checkout already has the canonical plus additional runtime patches; final exact tree manifest validation PASS.'
    } elseif (-not $StockRuntime -and (Test-Path $PatchPath) -and (Test-GitApply -Dir $LlamaCppDir -Patch $PatchPath -Reverse)) {
        if ($useAdditionalPatch) {
            throw "llama.cpp checkout has only the canonical Qwen4-Boom patch, but an additional runtime patch was requested. Use -Clean with a separate build directory, or reset the source worktree and rerun."
        }
        $patchApplied = $true
        Write-Output 'Existing llama.cpp checkout already has the Qwen4-Boom runtime patch; reusing it.'
    } else {
        throw "llama.cpp checkout has local changes that do not exactly match the requested runtime provenance; refusing to modify it. Use a clean separate -LlamaCppDir or restore the streaming worktree manually: $LlamaCppDir"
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

if (-not $StockRuntime -and -not $additionalTreeExactMatch) {
    $treeExactMatch = Test-CanonicalRuntimeTree -Dir $LlamaCppDir -ManifestPath $TreeManifestPath -ExpectedManifestSha256 $ExpectedTreeManifestSha256 -ExpectedPatchSha256 $ExpectedPatchSha256
    Write-Output 'Canonical llama.cpp worktree exact manifest validation PASS; this is diagnostic source provenance only, not RELEASE_GO evidence.'
}

if ($useAdditionalPatch -and -not $additionalPatchApplied) {
    Invoke-Checked git @('-C', $LlamaCppDir, 'apply', '--check', $AdditionalPatchPath)
    Invoke-Checked git @('-C', $LlamaCppDir, 'apply', $AdditionalPatchPath)
    $additionalPatchApplied = $true
}
if ($useAdditionalPatch -and -not $additionalTreeExactMatch) {
    $additionalTreeExactMatch = Test-CanonicalRuntimeTree -Dir $LlamaCppDir -ManifestPath $AdditionalTreeManifestPath -ExpectedManifestSha256 $ExpectedAdditionalTreeManifestSha256 -ExpectedPatchSha256 $ExpectedAdditionalPatchSha256
    Write-Output 'Additional llama.cpp worktree exact manifest validation PASS; this is diagnostic source provenance only, not RELEASE_GO evidence.'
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
    tree_manifest_path = if (-not $StockRuntime) { $TreeManifestPath } else { $null }
    tree_manifest_sha256 = if (-not $StockRuntime) { $ExpectedTreeManifestSha256.ToLowerInvariant() } else { $null }
    tree_exact_match = [bool]$treeExactMatch
    llama_cpp_dir = $LlamaCppDir
    build_dir = $BuildDir
    llama_cli = $cli
    llama_server = $server
    llama_server_sha256 = (Get-FileHash -Algorithm SHA256 $server).Hash.ToLowerInvariant()
    llama_quantize = $quantize
    llama_speculative_simple = $specsimple
    vulkan_requested = (-not $CpuOnly)
    cpu_only = [bool]$CpuOnly
    additional_patch_path = if ($additionalPatchApplied) { $AdditionalPatchPath } else { $null }
    additional_patch_sha256 = if ($additionalPatchApplied) { $additionalPatchSha256 } else { $null }
    additional_tree_manifest_path = if ($additionalPatchApplied) { $AdditionalTreeManifestPath } else { $null }
    additional_tree_manifest_sha256 = if ($additionalPatchApplied) { $ExpectedAdditionalTreeManifestSha256.ToLowerInvariant() } else { $null }
    additional_tree_exact_match = [bool]$additionalTreeExactMatch
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$infoPath = Join-Path $BuildDir 'qwen4-boom-build-info.json'
$info | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $infoPath
Write-Output "BUILD_READY_QWEN4_BOOM_RUNTIME_DIAGNOSTIC $infoPath"
Write-Output "llama-cli: $cli"
Write-Output "llama-server: $server"
Write-Output "llama-quantize: $quantize"
if ($specsimple) { Write-Output "llama-speculative-simple: $specsimple" }
