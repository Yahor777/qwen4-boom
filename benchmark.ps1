param(
    [Parameter(Mandatory=$true)][string]$TargetModel,
    [string]$DraftModel,
    [string]$LlamaServer,
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build",
    [string]$Mmproj,
    [string]$OutputDir = '.\qwen4-boom-benchmark',
    [int]$Runs = 3,
    [int]$MaxTokens = 128,
    [int]$ContextSize = 8192,
    [int]$Threads = 6,
    [string]$GpuLayers = '99',
    [string]$DraftGpuLayers = '99',
    [int]$DraftWidth = 8,
    [int]$PromptRepeat = 1,
    [bool]$CpuMoe = $true,
    [int]$MoeCacheMiB = 2048,
    [double]$MoeCacheCpuShare = 0.0,
    [string]$LazyMode = 'on',
    [string]$ReasoningEffort = 'xhigh',
    [string]$Modes = 'baseline,speculative',
    [switch]$SkipHashCheck
)

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param(
        [string]$File,
        [string[]]$CommandArgs
    )
    & $File @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' ')"
    }
}

function Test-FileSha256 {
    param([string]$Path, [string]$Expected, [string]$Label)
    if (-not $Expected) { return }
    $actual = (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLowerInvariant()
    if ($actual -ne $Expected.ToLowerInvariant()) { throw "$Label sha256 mismatch: $actual != $Expected" }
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

if (-not $LlamaServer) {
    $candidates = @(
        (Join-Path $BuildDir 'bin\Release\llama-server.exe'),
        (Join-Path $BuildDir 'bin\llama-server.exe'),
        (Join-Path $BuildDir 'llama-server.exe')
    )
    $LlamaServer = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $LlamaServer -or -not (Test-Path $LlamaServer)) { throw "llama-server not found; run .\build.ps1 first or pass -LlamaServer" }
if (-not (Test-Path $TargetModel)) { throw "Target model not found: $TargetModel" }
if ($Modes -match 'speculative') {
    if (-not $DraftModel) { throw '-DraftModel is required when Modes includes speculative' }
    if (-not (Test-Path $DraftModel)) { throw "Draft model not found: $DraftModel" }
}
if ($Mmproj -and -not (Test-Path $Mmproj)) { throw "mmproj not found: $Mmproj" }
if ($TargetModel -match '00001-of-00002\.gguf$') {
    $second = $TargetModel -replace '00001-of-00002\.gguf$', '00002-of-00002.gguf'
    if (-not (Test-Path $second)) { throw "Required second target shard missing: $second" }
}

if (-not $SkipHashCheck) {
    if ($TargetModel.EndsWith('Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf')) {
        Test-FileSha256 -Path $TargetModel -Expected '4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee' -Label 'target first shard'
    } elseif ($TargetModel.EndsWith('Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')) {
        Test-FileSha256 -Path $TargetModel -Expected '6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033' -Label 'target first shard'
    } elseif ($TargetModel.EndsWith('Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf')) {
        Test-FileSha256 -Path $TargetModel -Expected 'd7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11' -Label 'target first shard'
    }
    if ($TargetModel -match '00001-of-00002\.gguf$') {
        Test-FileSha256Any -Path $second -Expected $KnownSecondShardSha256 -Label 'target second shard'
    }
    if ($Mmproj) {
        Test-FileSha256Any -Path $Mmproj -Expected $KnownMmprojSha256 -Label 'mmproj'
    }
    if ($DraftModel) {
        if ($DraftModel.EndsWith('Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf')) { Test-FileSha256 -Path $DraftModel -Expected 'a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac' -Label 'draft' }
        elseif ($DraftModel.EndsWith('dflash2-Qwen4-35B-A3B-Q8_0.gguf')) { Test-FileSha256 -Path $DraftModel -Expected '1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a' -Label 'draft' }
        elseif ($DraftModel.EndsWith('Qwen4-35B-A3B-DFlash2-BF16.gguf')) { Test-FileSha256 -Path $DraftModel -Expected 'f06ee2892f8fb7c7124eb8487c1c36a7739dce41fb295cc6e29f3fe4941b7d5b' -Label 'draft' }
    }
}

$python = $null
if (Get-Command py -ErrorAction SilentlyContinue) { $python = 'py'; $pythonArgs = @('-3') }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $python = 'python'; $pythonArgs = @() }
else { throw 'Python 3 not found in PATH' }

$script = Join-Path $PSScriptRoot 'runtime\rc1\tools\benchmark_server.py'
$MoeCacheCpuShareText = $MoeCacheCpuShare.ToString([System.Globalization.CultureInfo]::InvariantCulture)

$benchArgs = $pythonArgs + @(
    $script,
    '--server-exe', $LlamaServer,
    '--target-model', $TargetModel,
    '--output-dir', $OutputDir,
    '--runs', "$Runs",
    '--max-tokens', "$MaxTokens",
    '--context', "$ContextSize",
    '--threads', "$Threads",
    '--gpu-layers', $GpuLayers,
    '--draft-gpu-layers', $DraftGpuLayers,
    '--draft-width', "$DraftWidth",
    '--prompt-repeat', "$PromptRepeat",
    '--moe-cache-mib', "$MoeCacheMiB",
    '--moe-cache-cpu-share', $MoeCacheCpuShareText,
    '--lazy-mode', $LazyMode,
    '--reasoning-effort', $ReasoningEffort,
    '--modes', $Modes
)
if ($CpuMoe) { $benchArgs += '--cpu-moe' } else { $benchArgs += '--no-cpu-moe' }
if ($DraftModel) { $benchArgs += @('--draft-model', $DraftModel) }
if ($Mmproj) { $benchArgs += @('--mmproj', $Mmproj) }

Invoke-Checked -File $python -CommandArgs $benchArgs
Write-Output "BENCHMARK_WRITTEN $OutputDir"
Write-Output 'The CSV counts completion/accepted output tokens only; rejected draft tokens are separately diagnostic and never output throughput.'
