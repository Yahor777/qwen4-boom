param(
    [string]$Destination = "$env:USERPROFILE\qwen4-boom-models",
    [string]$LlamaQuantize,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [switch]$KeepSourceMmproj,
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'

$Repo = 'KarLexAI/Qwen4-35B-A3B-GGUF'
$Revision = 'd92d79d5bcbe5028d3f296d3abb23cb4aaa572dd'
$RepoDirName = 'KarLexAI__Qwen4-35B-A3B-GGUF'
$TargetName = 'Qwen4-35B-A3B-KLX-IQ1_S.gguf'
$TargetSha = 'ab5ce4cde336e368eb4f28ee9193cc45b2f0c542ea15120e9429e93c660a8794'
$TargetSize = [int64]19293410912
$SourceMmprojName = 'mmproj-Qwen4-35B-A3B-BF16.gguf'
$SourceMmprojSha = '1beaf1fe78ba5a6adfbcf3dd58e40997562f015bb1c126253d55fd11f4d186ab'
$SourceMmprojSize = [int64]902822368
$Q8MmprojName = 'mmproj-Qwen4-35B-A3B-Q8_0.gguf'
$Q8MmprojSha = 'c9fef59704ee06d4dfdc462515f7553377c2e49a8ff771b0a6f5d63d3b6ffb21'
$Q8MmprojSize = [int64]614194528

function Invoke-Checked {
    param([string]$File, [string[]]$CommandArgs)
    & $File @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' ')"
    }
}

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
}

function Verify-File {
    param([string]$Path, [string]$ExpectedSha, [int64]$ExpectedSize, [string]$Label)
    if (-not (Test-Path $Path)) { throw "$Label missing: $Path" }
    $item = Get-Item $Path
    if ([int64]$item.Length -ne $ExpectedSize) {
        throw "$Label size mismatch: expected $ExpectedSize bytes, got $($item.Length)"
    }
    $actual = Get-Sha256 $item.FullName
    if ($actual -ne $ExpectedSha.ToLowerInvariant()) {
        throw "$Label sha256 mismatch: expected $ExpectedSha, got $actual"
    }
    return [ordered]@{
        path = $item.FullName
        size_bytes = [int64]$item.Length
        sha256 = $actual
        status = 'VERIFIED'
    }
}

function Resolve-QuantizeExe {
    if ($LlamaQuantize) {
        if (-not (Test-Path $LlamaQuantize)) { throw "llama-quantize not found: $LlamaQuantize" }
        return (Resolve-Path $LlamaQuantize).Path
    }
    $exe = if ($IsWindows -or $env:OS -eq 'Windows_NT') { 'llama-quantize.exe' } else { 'llama-quantize' }
    $candidates = @(
        (Join-Path $BuildDir "bin/Release/$exe"),
        (Join-Path $BuildDir "bin/$exe"),
        (Join-Path $BuildDir "Release/$exe"),
        (Join-Path $BuildDir $exe)
    )
    $found = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $found) { throw 'llama-quantize not found; run .\build.ps1 first or pass -LlamaQuantize' }
    return $found
}

function Ensure-HfFile {
    param([string]$FileName, [string]$ExpectedSha, [int64]$ExpectedSize, [string]$Label)
    $path = Join-Path $repoDir $FileName
    if (Test-Path $path) {
        $item = Get-Item $path
        if ([int64]$item.Length -eq $ExpectedSize -and (Get-Sha256 $path) -eq $ExpectedSha.ToLowerInvariant()) {
            return Verify-File -Path $path -ExpectedSha $ExpectedSha -ExpectedSize $ExpectedSize -Label $Label
        }
        Remove-Item -Force $path
    }
    if ($VerifyOnly) { throw "$Label missing or unverified: $path" }
    Invoke-Checked $hfExe @('download', $Repo, $FileName, '--revision', $Revision, '--local-dir', $repoDir)
    return Verify-File -Path $path -ExpectedSha $ExpectedSha -ExpectedSize $ExpectedSize -Label $Label
}

$hfExe = $null
if (Get-Command hf -ErrorAction SilentlyContinue) {
    $hfExe = 'hf'
} elseif (Get-Command huggingface-cli -ErrorAction SilentlyContinue) {
    $hfExe = 'huggingface-cli'
} elseif (-not $VerifyOnly) {
    throw 'Neither hf nor huggingface-cli is installed. Install huggingface_hub[cli].'
}

New-Item -ItemType Directory -Force $Destination | Out-Null
$repoDir = Join-Path $Destination $RepoDirName
New-Item -ItemType Directory -Force $repoDir | Out-Null

if (-not $VerifyOnly) {
    $probe = $Destination
    while (-not (Test-Path $probe)) {
        $parent = Split-Path -Parent $probe
        if (-not $parent -or $parent -eq $probe) { break }
        $probe = $parent
    }
    if (Test-Path $probe) {
        $driveName = (Split-Path -Qualifier (Resolve-Path $probe).Path).TrimEnd(':')
        $drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
        $required = [int64]($TargetSize + $SourceMmprojSize + $Q8MmprojSize + 2GB)
        if ($drive -and [int64]$drive.Free -lt $required) {
            throw "Insufficient free disk for verified download plus local vision quantization: need at least $required bytes, have $($drive.Free)"
        }
    }
}

$targetPath = Join-Path $repoDir $TargetName
$sourceMmprojPath = Join-Path $repoDir $SourceMmprojName
$q8MmprojPath = Join-Path $repoDir $Q8MmprojName

$target = Ensure-HfFile -FileName $TargetName -ExpectedSha $TargetSha -ExpectedSize $TargetSize -Label 'KLX-IQ1_S text model'

if ((Test-Path $q8MmprojPath) -and (Get-Sha256 $q8MmprojPath) -ne $Q8MmprojSha) {
    Remove-Item -Force $q8MmprojPath
}
if (-not (Test-Path $q8MmprojPath)) {
    if ($VerifyOnly) { throw "Q8 vision projector missing: $q8MmprojPath" }
    $sourceMmproj = Ensure-HfFile -FileName $SourceMmprojName -ExpectedSha $SourceMmprojSha -ExpectedSize $SourceMmprojSize -Label 'BF16 vision projector source'
    $quantizeExe = Resolve-QuantizeExe
    Invoke-Checked $quantizeExe @($sourceMmprojPath, $q8MmprojPath, 'Q8_0', '6')
}
$q8Mmproj = Verify-File -Path $q8MmprojPath -ExpectedSha $Q8MmprojSha -ExpectedSize $Q8MmprojSize -Label 'Q8 vision projector'

if ((-not $KeepSourceMmproj) -and (Test-Path $sourceMmprojPath)) {
    Remove-Item -Force $sourceMmprojPath
}

$payloadBytes = [int64]$target.size_bytes + [int64]$q8Mmproj.size_bytes
$manifest = [ordered]@{
    schema_version = 'qwen4-boom.final-download-manifest.v1'
    status = 'VERIFIED_MODEL_PAYLOAD'
    model_payload_bytes = $payloadBytes
    strict_decimal_cap_bytes = [int64]20000000000
    size_headroom_bytes = [int64]20000000000 - $payloadBytes
    source_repo = $Repo
    source_revision = $Revision
    target = $target
    mmproj_q8 = $q8Mmproj
    mmproj_source_sha256 = $SourceMmprojSha
    mmproj_source_kept = [bool]$KeepSourceMmproj
    runtime_requirement = 'stock llama.cpp commit 59b716523f1ba73be12a9f0f51eb4c072b7fa523 or compatible newer build with Qwen4 support'
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$manifestPath = Join-Path $Destination 'qwen4-boom-final-manifest.json'
$manifest | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 $manifestPath
Write-Output "DOWNLOAD_VERIFIED payload_bytes=$payloadBytes headroom_bytes=$($manifest.size_headroom_bytes) manifest=$manifestPath"
Write-Output "target=$($target.path)"
Write-Output "mmproj_q8=$($q8Mmproj.path)"
