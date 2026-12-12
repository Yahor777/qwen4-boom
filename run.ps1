param(
    [Parameter(Mandatory=$true)][string]$TargetModel,
    [Parameter(Mandatory=$true)][string]$DraftModel,
    [string]$LlamaCli,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [string]$Mmproj,
    [string]$Image,
    [string]$Prompt = 'Explain in detail how a mixture-of-experts model can be compressed without losing quality.',
    [int]$MaxTokens = 128,
    [int]$ContextSize = 8192,
    [int]$Threads = 6,
    [string]$GpuLayers = '99',
    [string]$DraftGpuLayers = '99',
    [int]$DraftWidth = 8,
    [bool]$CpuMoe = $true,
    [int]$MoeCacheMiB = 2048,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$LazyMode = 'on',
    [string]$ReasoningEffort = 'xhigh',
    [string]$LogPath = '.\qwen4-boom-generation.log',
    [string]$TargetExpectedSha256,
    [string]$DraftExpectedSha256,
    [switch]$SkipHashCheck
)

$ErrorActionPreference = 'Stop'

throw "run.ps1 is a legacy speculative/reference launcher, not the Qwen4-Boom final path. Use .\start.ps1 for the guarded direct-I/O streamed-expert diagnostic; do not run this legacy mmap/speculative path."

function Invoke-CheckedToLog {
    param(
        [string]$File,
        [string[]]$CommandArgs,
        [string]$Log
    )
    & $File @CommandArgs *> $Log
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' '); log: $Log"
    }
}

function Test-FileSha256 {
    param(
        [string]$Path,
        [string]$Expected,
        [string]$Label
    )
    if (-not $Expected) { return }
    $actual = (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
    if ($actual -ne $Expected.ToLowerInvariant()) {
        throw "$Label sha256 mismatch: $actual != $Expected"
    }
}

function Test-FileSha256Any {
    param([string]$Path, [string[]]$Expected, [string]$Label)
    $actual = (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
    if ($Expected -notcontains $actual) {
        throw "$Label SHA256 mismatch: $actual (expected one of: $($Expected -join ', '))"
    }
}

$KnownSecondShardSha256 = @(
    '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4',
    '7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49',
    '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e'
)

$KnownMmprojSha256 = @(
    'db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e',
    '93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a'
)

if (-not $LlamaCli) {
    $candidates = @(
        (Join-Path $BuildDir 'bin\Release\llama-cli.exe'),
        (Join-Path $BuildDir 'bin\llama-cli.exe'),
        (Join-Path $BuildDir 'llama-cli.exe')
    )
    $LlamaCli = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaCli -or -not (Test-Path $LlamaCli)) { throw "llama-cli not found; run .\build.ps1 first or pass -LlamaCli" }
if (-not (Test-Path $TargetModel)) { throw "Target model not found: $TargetModel" }
if (-not (Test-Path $DraftModel)) { throw "Draft model not found: $DraftModel" }
if ($Mmproj -and -not (Test-Path $Mmproj)) { throw "mmproj not found: $Mmproj" }

if ($TargetModel -match '00001-of-00002\.gguf$') {
    $second = $TargetModel -replace '00001-of-00002\.gguf$', '00002-of-00002.gguf'
    if (-not (Test-Path $second)) { throw "Required second target shard missing: $second" }
}

if (-not $TargetExpectedSha256) {
    if ($TargetModel.EndsWith('Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf')) { $TargetExpectedSha256 = '4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee' }
    elseif ($TargetModel.EndsWith('Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')) { $TargetExpectedSha256 = '6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033' }
    elseif ($TargetModel.EndsWith('Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf')) { $TargetExpectedSha256 = 'd7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11' }
}
if (-not $DraftExpectedSha256) {
    if ($DraftModel.EndsWith('Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf')) { $DraftExpectedSha256 = 'a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac' }
    elseif ($DraftModel.EndsWith('dflash2-Qwen4-35B-A3B-Q8_0.gguf')) { $DraftExpectedSha256 = '1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a' }
    elseif ($DraftModel.EndsWith('Qwen4-35B-A3B-DFlash2-BF16.gguf')) { $DraftExpectedSha256 = 'f06ee2892f8fb7c7124eb8487c1c36a7739dce41fb295cc6e29f3fe4941b7d5b' }
}

if (-not $SkipHashCheck) {
    Test-FileSha256 -Path $TargetModel -Expected $TargetExpectedSha256 -Label 'target first shard'
    Test-FileSha256 -Path $DraftModel -Expected $DraftExpectedSha256 -Label 'draft'
    if ($TargetModel -match '00001-of-00002\.gguf$') {
        Test-FileSha256Any -Path $second -Expected $KnownSecondShardSha256 -Label 'target second shard'
    }
    if ($Mmproj) {
        Test-FileSha256Any -Path $Mmproj -Expected $KnownMmprojSha256 -Label 'mmproj'
    }
}

$MoeCacheCpuShareText = $MoeCacheCpuShare.ToString([System.Globalization.CultureInfo]::InvariantCulture)

$cliArgs = @(
    '-m', $TargetModel,
    '-md', $DraftModel,
    '--spec-type', 'draft-dflash2',
    '--spec-draft-n-max', "$DraftWidth",
    '-c', "$ContextSize",
    '-n', "$MaxTokens",
    '-t', "$Threads",
    '-ngl', $GpuLayers,
    '-ngld', $DraftGpuLayers,
    '--lazy-mode', $LazyMode,
    '--load-mode', 'mmap',
    '--reasoning-effort', $ReasoningEffort,
    '--temp', '0',
    '--seed', '1',
    '--jinja',
    '--single-turn',
    '-p', $Prompt
)
if ($CpuMoe) { $cliArgs += '-cmoe' }
if ($MoeCacheMiB -gt 0) {
    $cliArgs += @('--moe-cache-mib', "$MoeCacheMiB", '--moe-cache-cpu-share', $MoeCacheCpuShareText)
}
if ($Mmproj) { $cliArgs += @('--mmproj', $Mmproj) }
if ($Image) {
    if (-not (Test-Path $Image)) { throw "Image not found: $Image" }
    $imageArg = $Image
    if ($imageArg.Contains(',')) {
        $imageItem = Get-Item $Image
        $imageArg = Join-Path ([System.IO.Path]::GetTempPath()) ("qwen4-image-" + [guid]::NewGuid().ToString('N') + $imageItem.Extension)
        Copy-Item $Image $imageArg
    }
    $cliArgs += @('--image', $imageArg)
}

$logParent = Split-Path -Parent $LogPath
if ($logParent) { New-Item -ItemType Directory -Force $logParent | Out-Null }
Invoke-CheckedToLog -File $LlamaCli -CommandArgs $cliArgs -Log $LogPath
Write-Output "MODEL_GENERATES_REFERENCE_RUNTIME_LOG $LogPath"
Write-Output 'NOTE: this validates the upstream reference runtime with real external GGUF files; it is not proof that the final compressed <=10GB RC1 exists.'
