param(
    [string]$WeightsRoot = 'E:\qwen4-boom-nonextn-models',
    [string]$FileName = 'TableFree-REAP128-noNextn.gguf',
    [string]$ExpectedSha256 = '17b26a7b9fa62d7ca475e8c95fd14db9532849801f3eda1173537a2ce2440e19',
    [int64]$ExpectedSize = 8801749184,
    [string]$ReleaseTag = 'boom-reap66-experimental-20261214',
    [switch]$VerifyOnly,
    [switch]$KeepParts
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $WeightsRoot | Out-Null
$dest = Join-Path $WeightsRoot $FileName
$parts = @(
    @{ Name = 'TableFree-REAP128-noNextn.gguf.part01'; Size = 1500000000; Sha256 = '281f10e2f05506d358ecf2f4bab7a2fe51fe3a581fcadcbd87a6ede9becf6aaa' },
    @{ Name = 'TableFree-REAP128-noNextn.gguf.part02'; Size = 1500000000; Sha256 = 'b124441d4615e5e521bf6eb0b29eea4eca230196674bf646eb79a0d24f855d6f' },
    @{ Name = 'TableFree-REAP128-noNextn.gguf.part03'; Size = 1500000000; Sha256 = '7d042a074ebb2627ca4ac5e24e38751564238515287c4a529065c1245931c5fd' },
    @{ Name = 'TableFree-REAP128-noNextn.gguf.part04'; Size = 1500000000; Sha256 = '1e15cb68bcb45eb54ee98d5ff81845bce854cdb7c313a9ae687bdeee2fc81bf3' },
    @{ Name = 'TableFree-REAP128-noNextn.gguf.part05'; Size = 1500000000; Sha256 = '11fec50c490e160f7444e754f90a5bfe3caffe60db2086dc5a6a322e30dc1428' },
    @{ Name = 'TableFree-REAP128-noNextn.gguf.part06'; Size = 1301749184; Sha256 = 'ad2900a094032421f826b8337027b4e6f7e0ba05c578f5e9742e8bb61058a550' }
)

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
}

function Test-ExactModel {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $false }
    $item = Get-Item $Path
    if ($item.Length -ne $ExpectedSize) { return $false }
    return ((Get-Sha256 $Path) -eq $ExpectedSha256.ToLowerInvariant())
}

if (Test-ExactModel $dest) {
    Write-Output "OK exact TableFree-REAP128-noNextn: $dest sha256=$ExpectedSha256"
    exit 0
}
if ($VerifyOnly) { throw "Missing or incorrect TableFree-REAP128-noNextn in verify-only mode: $dest" }
if (Test-Path $dest) {
    throw "Refusing to overwrite existing non-matching file: $dest. Move it aside manually, then rerun download_reap128.ps1."
}

$totalBytes = 0L
foreach ($part in $parts) { $totalBytes += [int64]$part.Size }
if ($totalBytes -ne $ExpectedSize) { throw "Internal part-size mismatch: parts sum to $totalBytes, expected $ExpectedSize" }

Write-Output "WARNING: TableFree-REAP128-noNextn is experimental: coherent in bounded tests but multilingual/factual quality is damaged and SSD traffic fails strict gates. It is not the quality-validated denseC practical artifact."

foreach ($part in $parts) {
    $name = [string]$part.Name
    $partDest = Join-Path $WeightsRoot $name
    $expected = ([string]$part.Sha256).ToLowerInvariant()
    $ok = $false
    if (Test-Path $partDest) {
        $item = Get-Item $partDest
        if ($item.Length -eq [int64]$part.Size -and (Get-Sha256 $partDest) -eq $expected) {
            $ok = $true
            Write-Output "Reusing exact part: $name"
        } else {
            throw "Refusing to overwrite existing non-matching part: $partDest. Move it aside manually, then rerun download_reap128.ps1."
        }
    }
    if (-not $ok) {
        $encoded = [uri]::EscapeDataString($name)
        $url = "https://github.com/Yahor777/qwen4-boom/releases/download/$ReleaseTag/$encoded"
        $tmp = "$partDest.download"
        if (Test-Path $tmp) { Remove-Item -Force $tmp }
        Write-Output "Downloading $name from pinned release $ReleaseTag"
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($curl) {
            & curl.exe -fL --retry 3 --retry-delay 5 --connect-timeout 30 -o $tmp $url
            if ($LASTEXITCODE -ne 0) { throw "Download failed ($LASTEXITCODE): $url" }
        } else {
            Invoke-WebRequest -Uri $url -OutFile $tmp
        }
        $item = Get-Item $tmp
        if ($item.Length -ne [int64]$part.Size) { throw "Part size mismatch for ${name}: expected $($part.Size), got $($item.Length)" }
        $actual = Get-Sha256 $tmp
        if ($actual -ne $expected) { throw "Part sha256 mismatch for ${name}: expected $expected, got $actual" }
        Move-Item -Force $tmp $partDest
    }
}

$tmpDest = "$dest.combine"
if (Test-Path $tmpDest) { Remove-Item -Force $tmpDest }
Write-Output "Concatenating six verified parts in order"
$out = [System.IO.File]::Open($tmpDest, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
try {
    foreach ($part in $parts) {
        $partDest = Join-Path $WeightsRoot ([string]$part.Name)
        $inp = [System.IO.File]::OpenRead($partDest)
        try { $inp.CopyTo($out, 16MB) } finally { $inp.Dispose() }
    }
} finally { $out.Dispose() }

$item = Get-Item $tmpDest
if ($item.Length -ne $ExpectedSize) { throw "Combined size mismatch: expected $ExpectedSize, got $($item.Length)" }
$actual = Get-Sha256 $tmpDest
if ($actual -ne $ExpectedSha256.ToLowerInvariant()) { throw "Combined sha256 mismatch: expected $ExpectedSha256, got $actual" }
Move-Item -Force $tmpDest $dest
if (-not $KeepParts) {
    foreach ($part in $parts) {
        Remove-Item -Force (Join-Path $WeightsRoot ([string]$part.Name))
    }
}
Write-Output "OK exact TableFree-REAP128-noNextn: $dest sha256=$actual"
Write-Output 'Experimental quality warning: use denseC-splithead-noNextn for practical owner A/B; REAP128 is a research fallback pending native-selection recovery.'
