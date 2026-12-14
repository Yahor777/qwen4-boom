param(
    [string]$WeightsRoot = 'E:\qwen4-boom-nonextn-models',
    [string]$FileName = 'Qwen4-35B-A3B-DFlash2-MXFP4.gguf',
    [string]$ExpectedSha256 = '98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68',
    [int64]$ExpectedSize = 221253280,
    [string]$Revision = '94f939c574afbe8c33aee717997969d8315371c0',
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
    Write-Output "OK exact dflash2-draft: $dest sha256=$ExpectedSha256"
    exit 0
}
if ($VerifyOnly) { throw "Missing or incorrect DFlash2 draft in verify-only mode: $dest" }
if (Test-Path $dest) {
    throw "Refusing to overwrite existing non-matching file: $dest. Move it aside manually, then rerun download_dflash2.ps1."
}

$encoded = [uri]::EscapeDataString($FileName)
$url = "https://huggingface.co/Betelgeuse-AI/sagittarius-a/resolve/$Revision/$encoded"
$tmp = "$dest.download"
if (Test-Path $tmp) { Remove-Item -Force $tmp }
Write-Output "Downloading Sagittarius-A DFlash2 draft revision $Revision"
Write-Output "Source: $url"
$curl = Get-Command curl.exe -ErrorAction SilentlyContinue
if ($curl) {
    & curl.exe -fL --retry 3 --retry-delay 5 --connect-timeout 30 -o $tmp $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed ($LASTEXITCODE): $url" }
} else {
    Invoke-WebRequest -Uri $url -OutFile $tmp
}
$item = Get-Item $tmp
if ($item.Length -ne $ExpectedSize) { throw "DFlash2 draft size mismatch: expected $ExpectedSize, got $($item.Length)" }
$actual = Get-Sha256 $tmp
if ($actual -ne $ExpectedSha256.ToLowerInvariant()) { throw "DFlash2 draft sha256 mismatch: expected $ExpectedSha256, got $actual" }
Move-Item -Force $tmp $dest
Write-Output "OK exact dflash2-draft: $dest sha256=$actual"
Write-Output 'License/provenance: Betelgeuse-AI/sagittarius-a, Apache-2.0, pinned revision; draft tokens are only proposals and are target-verified.'
