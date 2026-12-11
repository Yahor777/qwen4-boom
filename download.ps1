param(
    [ValidateSet('alpha_quality_reference_gsq_iq3xxs_bf16ple_dflash2bf16', 'alpha_standard_gsq_iq3xxs_q8ple_dflash2', 'alpha_standard_gsq_iq3xxs_dflash2', 'alpha_compact_reference_ud_iq1s_dflash2', 'flash2_engine_diagnostic')]
    [string]$Profile = 'alpha_compact_reference_ud_iq1s_dflash2',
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


function Ensure-HardLinkedOrCopied {
    param(
        [string]$Source,
        [string]$Destination,
        [string]$ExpectedSha256,
        [string]$Label
    )
    if (-not (Test-Path $Source)) { throw "$Label source missing: $Source" }
    $method = 'existing'
    if (Test-Path $Destination) {
        $existingSha = (Get-FileHash -Algorithm SHA256 $Destination).Hash.ToLowerInvariant()
        if ($existingSha -ne $ExpectedSha256.ToLowerInvariant()) {
            Remove-Item -Force $Destination
        }
    }
    if (-not (Test-Path $Destination)) {
        try {
            New-Item -ItemType HardLink -Path $Destination -Target $Source -ErrorAction Stop | Out-Null
            $method = 'hardlink'
        } catch {
            Copy-Item $Source $Destination
            $method = 'copy'
        }
    }
    $item = Get-Item $Destination
    $actualSha = (Get-FileHash -Algorithm SHA256 $item.FullName).Hash.ToLowerInvariant()
    if ($actualSha -ne $ExpectedSha256.ToLowerInvariant()) {
        throw "$Label verification failed: expected $ExpectedSha256, got $actualSha"
    }
    return [ordered]@{
        local_path = $item.FullName
        layout_method = $method
        expected_size_bytes = [int64]$item.Length
        actual_size_bytes = [int64]$item.Length
        expected_sha256 = $ExpectedSha256
        actual_sha256 = $actualSha
        status = 'VERIFIED_RUNTIME_LAYOUT'
    }
}

function Ensure-IstaRuntimeSplit {
    param(
        [string]$Destination,
        [string]$SourceRelativePath,
        [string]$ExpectedSha256,
        [string]$VariantName,
        [string]$Label
    )
    $repoDir = Join-Path $Destination 'ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF'
    $variantDir = Join-Path $repoDir $VariantName
    New-Item -ItemType Directory -Force $variantDir | Out-Null

    $firstName = 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
    $secondName = 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf'
    $firstSha = '6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033'
    $firstSource = Join-Path $repoDir $firstName
    $secondSource = Join-Path $repoDir ($SourceRelativePath -replace '/', [System.IO.Path]::DirectorySeparatorChar)

    $first = Ensure-HardLinkedOrCopied -Source $firstSource -Destination (Join-Path $variantDir $firstName) -ExpectedSha256 $firstSha -Label 'runtime split shard1 layout'
    $second = Ensure-HardLinkedOrCopied -Source $secondSource -Destination (Join-Path $variantDir $secondName) -ExpectedSha256 $ExpectedSha256 -Label "runtime split shard2 layout for $Label"
    foreach ($entry in @($first, $second)) {
        $entry.repo = 'ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
        $entry.revision = '5ad37d0645bfce69cab202c1077fad1243e25bed'
        $entry.path = if ($entry.local_path.EndsWith($firstName)) { $firstName } else { $SourceRelativePath }
        $entry.role = if ($entry.local_path.EndsWith($firstName)) { "runtime split shard1 layout for $Label" } else { "runtime split shard2 layout for $Label" }
    }
    return @($first, $second)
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

if (-not $VerifyOnly) {
    $probe = $Destination
    while (-not (Test-Path $probe)) {
        $parent = Split-Path -Parent $probe
        if (-not $parent -or $parent -eq $probe) { break }
        $probe = $parent
    }
    if (Test-Path $probe) {
        $driveName = (Split-Path -Qualifier (Resolve-Path $probe).Path).TrimEnd(':')
        $drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
        $remainingBytes = [int64]0
        foreach ($ref in $candidate.file_refs) {
            $repoDir = Join-Path $Destination ($ref.repo -replace '/', '__')
            $localPath = Join-Path $repoDir ($ref.path -replace '/', [System.IO.Path]::DirectorySeparatorChar)
            $existingBytes = if (Test-Path $localPath) { [int64](Get-Item $localPath).Length } else { [int64]0 }
            $remainingBytes += [Math]::Max([int64]0, [int64]$ref.size_bytes - $existingBytes)
        }
        $required = $remainingBytes + 2GB
        if ($drive -and $drive.Free -lt $required) {
            throw "Insufficient free disk for profile ${Profile}: need at least $required bytes for remaining download plus scratch, have $($drive.Free)"
        }
    }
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
    $results += Ensure-IstaRuntimeSplit -Destination $Destination -SourceRelativePath 'ngram/Qwen4-35B-A3B-ngram-BF16.gguf' -ExpectedSha256 '7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49' -VariantName 'runtime-bf16-ple' -Label 'BF16 PLE'
    Write-Output 'VERIFIED runtime split shard2 layout (BF16 PLE)'
} elseif ($Profile -eq 'alpha_standard_gsq_iq3xxs_q8ple_dflash2') {
    $results += Ensure-IstaRuntimeSplit -Destination $Destination -SourceRelativePath 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf' -ExpectedSha256 '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e' -VariantName 'runtime-q8-ple' -Label 'Q8 PLE'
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
