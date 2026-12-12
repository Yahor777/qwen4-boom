param(
    [string]$ModelRoot = "$env:USERPROFILE\qwen4-boom-models",
    [string]$OutDir = "$env:USERPROFILE\qwen4-boom-packed-rc1",
    [int]$PleMaxRows = 1024,
    [string[]]$MoeLayers = @('10'),
    [string[]]$MoeExperts = @('0,7'),
    [int]$MoeBits = 4,
    [switch]$SkipCustomDiagnostics
)
$ErrorActionPreference = 'Stop'

function ConvertTo-IntList {
    param([string[]]$Values, [string]$Name)
    $result = @()
    foreach ($value in @($Values)) {
        foreach ($piece in (("$value" -split '[,\s]+') | Where-Object { $_ -ne '' })) {
            $parsed = 0
            if (-not [int]::TryParse($piece, [ref]$parsed)) { throw "Invalid integer in ${Name}: $piece" }
            $result += $parsed
        }
    }
    if ($result.Count -eq 0) { throw "$Name must contain at least one integer" }
    return $result
}

$MoeLayerList = @(ConvertTo-IntList -Values $MoeLayers -Name 'MoeLayers')
$MoeExpertList = @(ConvertTo-IntList -Values $MoeExperts -Name 'MoeExperts')

$repo = $PSScriptRoot
$target1 = Join-Path $ModelRoot 'unsloth__Qwen4-35B-A3B-GGUF\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'
$target2 = Join-Path $ModelRoot 'unsloth__Qwen4-35B-A3B-GGUF\UD-IQ1_S\Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf'
$mmproj = Join-Path $ModelRoot 'unsloth__Qwen4-35B-A3B-GGUF\mmproj-BF16.gguf'
$draft = Join-Path $ModelRoot 'gufo-org__Qwen4-35B-A3B-DFlash2-GGUF\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf'
$expected = @{
    $target1 = '4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee'
    $target2 = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'
    $mmproj = 'db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e'
    $draft = 'a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac'
}

function Require-Hash([string]$Path, [string]$Sha) {
    if (-not (Test-Path $Path)) { throw "missing required file: $Path" }
    $actual = (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
    if ($actual -ne $Sha) { throw "sha256 mismatch for ${Path}: $actual != $Sha" }
}

New-Item -ItemType Directory -Force $OutDir | Out-Null
foreach ($k in $expected.Keys) { Require-Hash $k $expected[$k] }

$layout = Join-Path $OutDir 'runtime-layout'
New-Item -ItemType Directory -Force $layout | Out-Null
$links = @(
    @($target1, (Join-Path $layout 'Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf')),
    @($target2, (Join-Path $layout 'Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf')),
    @($mmproj, (Join-Path $layout 'mmproj.gguf')),
    @($draft, (Join-Path $layout 'dflash2-draft.gguf'))
)
foreach ($pair in $links) {
    $dst = $pair[1]
    if (Test-Path $dst) { Remove-Item -Force $dst }
    try { New-Item -ItemType HardLink -Path $dst -Target $pair[0] | Out-Null }
    catch { Copy-Item $pair[0] $dst }
}

$custom = @{
    status = 'SKIPPED'
    ple = $null
    moe = $null
}
if (-not $SkipCustomDiagnostics) {
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) { $python = Get-Command python3 -ErrorAction SilentlyContinue }
    if (-not $python) { throw 'python/python3 is required for compact diagnostic conversion' }
    $py = $python.Source
    $pleOut = Join-Path $OutDir 'ple-diagnostic.plenc1'
    & $py (Join-Path $repo 'runtime\rc1\compact_codecs\convert_gguf_ple_to_plenc1.py') --gguf-shard $target2 --output $pleOut --max-rows $PleMaxRows --chunk-rows ([Math]::Min(256, $PleMaxRows)) --skip-source-hash | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'PLE diagnostic conversion failed' }
    $moeOut = Join-Path $OutDir 'mqe1-diagnostic'
    $layerArgs = @($MoeLayerList | ForEach-Object { "$_" })
    $expertArgs = @($MoeExpertList | ForEach-Object { "$_" })
    & $py (Join-Path $repo 'runtime\rc1\compact_codecs\convert_gguf_experts_to_mqe1.py') --gguf-shard $target1 --output-dir $moeOut --layers @layerArgs --experts @expertArgs --bits $MoeBits --skip-source-hash | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'MQE1 diagnostic conversion failed' }
    $custom.status = 'DIAGNOSTIC_CONVERTED_QUALITY_NO_GO'
    $custom.ple = @{ path = $pleOut; rows = $PleMaxRows; format = 'PLENC1 record stream; not a runtime replacement' }
    $custom.moe = @{ path = $moeOut; layers = $MoeLayerList; experts = $MoeExpertList; bits = $MoeBits; format = 'MQE1 concatenated experts; not a runtime replacement' }
}

$files = @()
Get-ChildItem -Recurse -File $OutDir | ForEach-Object {
    $files += @{
        path = $_.FullName.Substring($OutDir.Length).TrimStart('\','/')
        bytes = $_.Length
        sha256 = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLowerInvariant()
    }
}
$manifest = @{
    schema = 'qwen4boom.phase13.pack.v1'
    status = 'DIAGNOSTIC_REAL_WEIGHT_LAYOUT_NOT_FINAL_RELEASE'
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
    source_model_root = $ModelRoot
    runtime_layout = $layout
    custom_diagnostics = $custom
    quality_status = 'NO_QUALITY_APPROVAL; compact custom formats are diagnostic only'
    files = $files
}
$manifestPath = Join-Path $OutDir 'PACK_MANIFEST.json'
$manifest | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 $manifestPath
Write-Host "packed diagnostic layout: $OutDir"
Write-Host "manifest: $manifestPath"
