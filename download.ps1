param(
    [string]$WeightsRoot = 'E:\qwen4-boom-models',
    [string]$ReleaseTag = 'boom-final-20261212-c',
    [string]$ManifestSha256 = '62f99d00682bdc89ab34dac8c4332d2d86bc1704e975778941b2e0ae7d0a309a',
    [string]$ManifestAssetName = 'manifest.json',
    [string]$Repo = 'Yahor777/qwen4-boom',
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
    $item = Get-Item $Path
    if ($item.Length -ne $ExpectedSize) { return $false }
    if ($SkipHashCheck) { return $true }
    return ((Get-Sha256 $Path) -eq $ExpectedSha256.ToLowerInvariant())
}

function Save-ReleaseAsset {
    param([string]$Name, [string]$Destination)
    $encoded = [uri]::EscapeDataString($Name)
    $url = "https://github.com/$Repo/releases/download/$ReleaseTag/$encoded"
    $tmp = "$Destination.download"
    if (Test-Path $tmp) { Remove-Item -Force $tmp }
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & curl.exe -fL --retry 3 --retry-delay 5 --connect-timeout 30 -o $tmp $url
        if ($LASTEXITCODE -ne 0) { throw "Download failed ($LASTEXITCODE): $url" }
    } else {
        Invoke-WebRequest -Uri $url -OutFile $tmp
    }
    Move-Item -Force $tmp $Destination
}

function Get-ReleaseBytes {
    param([object]$FileEntry)
    if ($FileEntry.parts) {
        return [int64]$FileEntry.size_bytes + [int64](($FileEntry.parts | Measure-Object size_bytes -Maximum).Maximum)
    }
    return [int64]$FileEntry.size_bytes * 2
}

New-Item -ItemType Directory -Force $WeightsRoot | Out-Null
$manifestPath = Join-Path $WeightsRoot $ManifestAssetName
if ($VerifyOnly -and (Test-Path $manifestPath)) {
    Write-Output "Using existing manifest: $manifestPath"
} else {
    Write-Output "Downloading release manifest $ManifestAssetName for $ReleaseTag"
    Save-ReleaseAsset -Name $ManifestAssetName -Destination $manifestPath
}
if ($ManifestSha256 -and -not $SkipHashCheck) {
    $actualManifestHash = Get-Sha256 $manifestPath
    if ($actualManifestHash -ne $ManifestSha256.ToLowerInvariant()) {
        throw "$ManifestAssetName sha256 mismatch: expected $ManifestSha256, got $actualManifestHash"
    }
}
$manifest = Get-Content -Raw -Encoding UTF8 $manifestPath | ConvertFrom-Json
if ($manifest.schema -ne 'qwen4boom.release-manifest.v1') { throw "Unsupported manifest schema: $($manifest.schema)" }
if ($manifest.release_tag -ne $ReleaseTag) { throw "Manifest release tag mismatch: expected $ReleaseTag, got $($manifest.release_tag)" }

$requiredPeak = [int64]0
foreach ($file in $manifest.files) {
    $destProbe = Join-Path $WeightsRoot $file.name
    if (-not (Test-ExactFile -Path $destProbe -ExpectedSize $file.size_bytes -ExpectedSha256 $file.sha256)) {
        $requiredPeak += (Get-ReleaseBytes $file)
    }
}
$requiredPeak += 512 * 1024 * 1024
$driveRoot = [System.IO.Path]::GetPathRoot((Resolve-Path $WeightsRoot).Path)
$drive = $null
if ($driveRoot -match '^([A-Za-z]):') { $drive = Get-PSDrive -Name $Matches[1] -ErrorAction SilentlyContinue }
if (-not $VerifyOnly -and $drive -and $drive.Free -lt $requiredPeak) {
    throw "Not enough free space on $driveRoot. Required worst-case peak about $requiredPeak bytes; free $($drive.Free) bytes."
}
Write-Output "Verified/download destination: $WeightsRoot"
Write-Output "Worst-case transient disk requirement for missing files: $requiredPeak bytes"

foreach ($file in $manifest.files) {
    $dest = Join-Path $WeightsRoot $file.name
    if (Test-ExactFile -Path $dest -ExpectedSize $file.size_bytes -ExpectedSha256 $file.sha256) {
        Write-Output "OK exact $($file.kind): $($file.name) size=$($file.size_bytes)"
        continue
    }
    if ($VerifyOnly) { throw "Missing or incorrect file in verify-only mode: $dest" }
    if ((Test-Path $dest) -and -not (Test-ExactFile -Path $dest -ExpectedSize $file.size_bytes -ExpectedSha256 $file.sha256)) {
        throw "Refusing to overwrite existing non-matching file: $dest. Move it aside manually, then rerun download.ps1."
    }

    if ($file.parts) {
        Write-Output "Downloading and assembling $($file.name) from $($file.parts.Count) verified parts"
        $partial = "$dest.partial"
        if (Test-Path $partial) { Remove-Item -Force $partial }
        $out = [System.IO.File]::Create($partial)
        try {
            foreach ($part in $file.parts) {
                $partPath = Join-Path $WeightsRoot $part.name
                Save-ReleaseAsset -Name $part.name -Destination $partPath
                $partItem = Get-Item $partPath
                if ($partItem.Length -ne [int64]$part.size_bytes) { throw "Part size mismatch: $($part.name)" }
                if (-not $SkipHashCheck -and (Get-Sha256 $partPath) -ne $part.sha256.ToLowerInvariant()) {
                    throw "Part sha256 mismatch: $($part.name)"
                }
                $in = [System.IO.File]::OpenRead($partPath)
                try { $in.CopyTo($out, 1024 * 1024) } finally { $in.Dispose() }
                Remove-Item -Force $partPath
                Write-Output "  verified+appended $($part.name)"
            }
        } finally {
            $out.Dispose()
        }
        $partialItem = Get-Item $partial
        if ($partialItem.Length -ne [int64]$file.size_bytes) { throw "Assembled size mismatch for $($file.name)" }
        if (-not $SkipHashCheck -and (Get-Sha256 $partial) -ne $file.sha256.ToLowerInvariant()) {
            throw "Assembled sha256 mismatch for $($file.name)"
        }
        Move-Item $partial $dest
    } else {
        Write-Output "Downloading exact $($file.kind): $($file.name)"
        $partial = "$dest.partial"
        Save-ReleaseAsset -Name $file.name -Destination $partial
        $partialItem = Get-Item $partial
        if ($partialItem.Length -ne [int64]$file.size_bytes) { throw "Downloaded size mismatch for $($file.name)" }
        if (-not $SkipHashCheck -and (Get-Sha256 $partial) -ne $file.sha256.ToLowerInvariant()) {
            throw "Downloaded sha256 mismatch for $($file.name)"
        }
        Move-Item $partial $dest
    }
    Write-Output "OK exact $($file.kind): $($file.name) sha256=$($file.sha256)"
}

Write-Output "DOWNLOAD_QWEN4_BOOM_COMPLETE package_model_bytes=$($manifest.package_model_bytes) limit=$($manifest.package_limit_bytes)"
Write-Output 'Next: run .\build.ps1 once, then .\start.ps1. Legacy smoke.ps1 is fail-closed by default.'
