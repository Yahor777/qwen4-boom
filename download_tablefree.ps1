param(
    [string]$WeightsRoot = 'E:\qwen4-boom-tablefree',
    [string]$ManifestPath = "$PSScriptRoot/runtime/boom_final/manifests/tablefree_q3_download_manifest.json",
    [string]$ExpectedManifestSha256 = 'db6eb86cfc1af53c53732629b8c391f6d6750f7bad7f74fc1411068f17a52073',
    [switch]$VerifyOnly,
    [switch]$SkipHashCheck
)

$ErrorActionPreference = 'Stop'

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
}

function Test-ExactFile {
    param([string]$Path, [int64]$ExpectedSize, [string]$ExpectedSha256)
    if (-not (Test-Path $Path)) { return $false }
    if ((Get-Item $Path).Length -ne $ExpectedSize) { return $false }
    if ($SkipHashCheck) { return $true }
    return ((Get-Sha256 $Path) -eq $ExpectedSha256.ToLowerInvariant())
}

function Save-ExactFile {
    param([string]$Url, [string]$Destination)
    $tmp = "$Destination.download"
    if (Test-Path $tmp) { Remove-Item -Force $tmp }
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & curl.exe -fL --retry 3 --retry-delay 5 --connect-timeout 30 -o $tmp $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed ($LASTEXITCODE): $Url" }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $tmp
    }
    Move-Item -Force $tmp $Destination
}

if (-not (Test-Path $ManifestPath)) { throw "Manifest not found: $ManifestPath" }
if ($ExpectedManifestSha256 -ne 'db6eb86cfc1af53c53732629b8c391f6d6750f7bad7f74fc1411068f17a52073' -and -not $SkipHashCheck) {
    $manifestHash = Get-Sha256 $ManifestPath
    if ($manifestHash -ne $ExpectedManifestSha256.ToLowerInvariant()) {
        throw "Manifest sha256 mismatch: expected $ExpectedManifestSha256, got $manifestHash"
    }
}
$manifest = Get-Content -Raw -Encoding UTF8 $ManifestPath | ConvertFrom-Json
if ($manifest.schema -ne 'qwen4boom.tablefree-download-manifest.v1') { throw "Unsupported manifest schema: $($manifest.schema)" }
New-Item -ItemType Directory -Force $WeightsRoot | Out-Null

foreach ($file in $manifest.files) {
    $dest = Join-Path $WeightsRoot $file.name
    if (Test-ExactFile -Path $dest -ExpectedSize ([int64]$file.size_bytes) -ExpectedSha256 ([string]$file.sha256)) {
        Write-Output "OK exact $($file.kind): $($file.name) size=$($file.size_bytes)"
        continue
    }
    if ($VerifyOnly) { throw "Missing or incorrect file in verify-only mode: $dest" }
    if (Test-Path $dest) {
        throw "Refusing to overwrite existing non-matching file: $dest. Move it aside manually, then rerun download_tablefree.ps1."
    }
    Write-Output "Downloading exact $($file.kind): $($file.name) size=$($file.size_bytes)"
    Save-ExactFile -Url ([string]$file.url) -Destination $dest
    if (-not (Test-ExactFile -Path $dest -ExpectedSize ([int64]$file.size_bytes) -ExpectedSha256 ([string]$file.sha256))) {
        throw "Downloaded file failed exact size/sha256 verification: $dest"
    }
    Write-Output "OK exact $($file.kind): $($file.name) sha256=$($file.sha256)"
}
Write-Output "DOWNLOAD_TABLEFREE_COMPLETE package_model_bytes=$($manifest.package_total_bytes) limit=$($manifest.package_limit_bytes) revision=$($manifest.source.revision)"
Write-Output 'Default diagnostic inference should use nospec even though MTP tensors are present.'
