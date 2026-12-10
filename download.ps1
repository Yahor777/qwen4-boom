param(
    [ValidateSet('alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16', 'alpha_standard_gsq_iq3xxs_q8ple_dflash2', 'alpha_standard_gsq_iq3xxs_dflash2', 'alpha_compact_reference_ud_iq1s_dflash2', 'flash2_engine_diagnostic')]
    [string]$Profile = 'alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16',
    [string]$Destination = "$env:USERPROFILE\qwen4-boom-models",
    [string]$ContractPath = "$PSScriptRoot\research\phase12\integration\PHASE12_CONTRACT.json",
    [switch]$VerifyOnly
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


function Ensure-IstaSecondShard {
    param(
        [string]$Destination,
        [string]$SourceRelativePath,
        [string]$ExpectedSha256,
        [string]$Label
    )
    $repoDir = Join-Path $Destination 'ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF'
    $source = Join-Path $repoDir ($SourceRelativePath -replace '/', [System.IO.Path]::DirectorySeparatorChar)
    $dest = Join-Path $repoDir 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf'
    if (-not (Test-Path $source)) { throw "PLE source missing for split layout: $source" }
    $method = 'existing'
    if (Test-Path $dest) {
        $existingSha = (Get-FileHash -Algorithm SHA256 $dest).Hash.ToLowerInvariant()
        if ($existingSha -ne $ExpectedSha256.ToLowerInvariant()) {
            Remove-Item -Force $dest
        }
    }
    if (-not (Test-Path $dest)) {
        try {
            New-Item -ItemType HardLink -Path $dest -Target $source -ErrorAction Stop | Out-Null
            $method = 'hardlink'
        } catch {
            Copy-Item $source $dest
            $method = 'copy'
        }
    }
    $item = Get-Item $dest
    $actualSha = (Get-FileHash -Algorithm SHA256 $item.FullName).Hash.ToLowerInvariant()
    if ($actualSha -ne $ExpectedSha256.ToLowerInvariant()) {
        throw "Runtime split shard verification failed for ${Label}: expected $ExpectedSha256, got $actualSha"
    }
    return [ordered]@{
        repo = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
        revision = '5ad37d0645bfce69cab202c1077fad1243e25bed'
        path = $SourceRelativePath
        role = "runtime split shard2 layout for $Label"
        local_path = $item.FullName
        layout_method = $method
        expected_size_bytes = [int64]$item.Length
        actual_size_bytes = [int64]$item.Length
        expected_sha256 = $ExpectedSha256
        actual_sha256 = $actualSha
        status = 'VERIFIED_RUNTIME_LAYOUT'
    }
}

if (-not (Test-Path $ContractPath)) {
    throw "Phase12 contract not found: $ContractPath"
}
$contract = Get-Content -Raw -Encoding UTF8 $ContractPath | ConvertFrom-Json
$candidateProperty = $contract.candidates.PSObject.Properties | Where-Object { $_.Name -eq $Profile } | Select-Object -First 1
$candidate = if ($candidateProperty) { $candidateProperty.Value } else { $null }
if (-not $candidate) {
    throw "Candidate profile missing from contract: $Profile"
}

$hfExe = $null
if (Get-Command hf -ErrorAction SilentlyContinue) {
    $hfExe = 'hf'
} elseif (Get-Command huggingface-cli -ErrorAction SilentlyContinue) {
    $hfExe = 'huggingface-cli'
} elseif (-not $VerifyOnly) {
    throw "Neither hf nor huggingface-cli is installed. Install huggingface_hub[cli]."
}

New-Item -ItemType Directory -Force $Destination | Out-Null
$results = @()
foreach ($ref in $candidate.file_refs) {
    $repoDir = Join-Path $Destination ($ref.repo -replace '/', '__')
    $localPath = Join-Path $repoDir ($ref.path -replace '/', [System.IO.Path]::DirectorySeparatorChar)
    $localParent = Split-Path -Parent $localPath
    New-Item -ItemType Directory -Force $localParent | Out-Null

    if (-not $VerifyOnly) {
        Invoke-Checked $hfExe @('download', $ref.repo, $ref.path, '--revision', $ref.revision, '--local-dir', $repoDir)
    }
    if (-not (Test-Path $localPath)) {
        throw "Downloaded file missing: $localPath"
    }
    $item = Get-Item $localPath
    $actualSha = (Get-FileHash -Algorithm SHA256 $item.FullName).Hash.ToLowerInvariant()
    $sizeOk = ($item.Length -eq [int64]$ref.size_bytes)
    $shaOk = ($actualSha -eq $ref.sha256.ToLowerInvariant())
    $status = if ($sizeOk -and $shaOk) { 'VERIFIED' } else { 'HASH_OR_SIZE_MISMATCH' }
    $results += [ordered]@{
        repo = $ref.repo
        revision = $ref.revision
        path = $ref.path
        role = $ref.role
        local_path = $item.FullName
        expected_size_bytes = [int64]$ref.size_bytes
        actual_size_bytes = [int64]$item.Length
        expected_sha256 = $ref.sha256
        actual_sha256 = $actualSha
        status = $status
    }
    if ($status -ne 'VERIFIED') {
        throw "Verification failed for $($ref.path): expected $($ref.sha256), got $actualSha"
    }
    Write-Output "VERIFIED $($ref.path)"
}

if ($Profile -eq 'alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16') {
    $results += Ensure-IstaSecondShard -Destination $Destination -SourceRelativePath 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf' -ExpectedSha256 '7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49' -Label 'BF16 PLE'
    Write-Output 'VERIFIED runtime split shard2 layout (BF16 PLE)'
} elseif ($Profile -eq 'alpha_standard_gsq_iq3xxs_q8ple_dflash2') {
    $results += Ensure-IstaSecondShard -Destination $Destination -SourceRelativePath 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf' -ExpectedSha256 '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e' -Label 'Q8 PLE'
    Write-Output 'VERIFIED runtime split shard2 layout (Q8 PLE)'
}

$report = [ordered]@{
    schema_version = 'qwen4-boom.phase12-download-report.v1'
    profile = $Profile
    candidate_status = $candidate.status
    total_storage_bytes = [int64]$candidate.storage_bytes
    warning = 'ALPHA diagnostic real-weight candidate; not a final <=10GB Qwen4-Boom compression release'
    files = $results
    created_utc = (Get-Date).ToUniversalTime().ToString('o')
}
$reportPath = Join-Path $Destination "download-report-$Profile.json"
$report | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 $reportPath
Write-Output "DOWNLOAD_READY $reportPath"
