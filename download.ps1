param(
    [ValidateSet('alpha_standard_gsq_iq3xxs_dflash2', 'alpha_compact_reference_ud_iq1s_dflash2', 'flash2_engine_diagnostic')]
    [string]$Profile = 'alpha_standard_gsq_iq3xxs_dflash2',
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
