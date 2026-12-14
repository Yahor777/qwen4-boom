param(
    [string]$WeightsRoot = 'E:\qwen4-boom-nonextn-models',
    [string]$FileName = 'qwen4-mtp-rv64europlus-q2k-outiq1-embq2k-draft.gguf',
    [string]$ExpectedSha256 = '83845ca1760d14ee8e32fa7e12fabc40d99d6168b5281351c595b255382137d1',
    [int64]$ExpectedSize = 510283552,
    [string]$ReleaseTag = 'boom-reap66-experimental-20261214',
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $WeightsRoot | Out-Null
$dest = Join-Path $WeightsRoot $FileName

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
}

function Test-ExactDraft {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $false }
    $item = Get-Item $Path
    if ($item.Length -ne $ExpectedSize) { return $false }
    return ((Get-Sha256 $Path) -eq $ExpectedSha256.ToLowerInvariant())
}

if (Test-ExactDraft $dest) {
    Write-Output "OK exact official-mtp-draft: $dest sha256=$ExpectedSha256"
    exit 0
}
if ($VerifyOnly) { throw "Missing or incorrect official MTP draft in verify-only mode: $dest" }
if (Test-Path $dest) {
    throw "Refusing to overwrite existing non-matching file: $dest. Move it aside manually, then rerun download_mtp.ps1."
}

$encoded = [uri]::EscapeDataString($FileName)
$url = "https://github.com/Yahor777/qwen4-boom/releases/download/$ReleaseTag/$encoded"
$tmp = "$dest.download"
if (Test-Path $tmp) { Remove-Item -Force $tmp }
Write-Output "Downloading official Qwen4 reduced-vocab MTP draft from pinned release $ReleaseTag"
Write-Output "Source: $url"
$curl = Get-Command curl.exe -ErrorAction SilentlyContinue
if ($curl) {
    & curl.exe -fL --retry 3 --retry-delay 5 --connect-timeout 30 -o $tmp $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed ($LASTEXITCODE): $url" }
} else {
    Invoke-WebRequest -Uri $url -OutFile $tmp
}
$item = Get-Item $tmp
if ($item.Length -ne $ExpectedSize) { throw "Official MTP draft size mismatch: expected $ExpectedSize, got $($item.Length)" }
$actual = Get-Sha256 $tmp
if ($actual -ne $ExpectedSha256.ToLowerInvariant()) { throw "Official MTP draft sha256 mismatch: expected $ExpectedSha256, got $actual" }
Move-Item -Force $tmp $dest
Write-Output "OK exact official-mtp-draft: $dest sha256=$actual"
Write-Output 'License/provenance: derived from Qwen/Qwen4-35B-A3B revision c93e56b88723044caa5fb44d752795e41f7a0cc8, Apache-2.0; draft tokens are only proposals and are target-verified.'
