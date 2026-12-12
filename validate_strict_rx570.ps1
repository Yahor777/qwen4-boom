param(
    [string]$WeightsRoot = "E:\qwen4-boom-models",
    [string]$BuildDir = "E:\qwen4-boom-llama.cpp-build-stream-avx2",
    [string]$OutputDir = ".\qwen4-boom-strict-validation",
    [int]$Threads = 2,
    [string]$GpuLayers = '99',
    [int]$MaxTokens = 64,
    [int]$Runs = 3,
    [string]$ParallelLevels = '1,10',
    [switch]$SkipBenchmarks,
    [switch]$SkipHashCheck,
    [switch]$AllowUnguardedLegacyValidation
)

$ErrorActionPreference = 'Stop'

if (-not $AllowUnguardedLegacyValidation) {
    throw 'validate_strict_rx570.ps1 is a legacy incomplete validator: it cannot enforce strict RAM/VRAM/SSD/CPU gates and historically invoked unguarded mmap smoke. It is fail-closed by default. Use .\start.ps1 for guarded diagnostics and integrate strict parity/resource validation before any acceptance claim.'
}

function Read-JsonFile {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $null }
    return Get-Content -Raw -Encoding UTF8 $Path | ConvertFrom-Json
}

function Add-Gate {
    param([System.Collections.IDictionary]$Gates, [string]$Name, [string]$Status, [string]$Evidence, [string]$Boundary)
    $Gates[$Name] = [ordered]@{ status = $Status; evidence = $Evidence; boundary = $Boundary }
}

New-Item -ItemType Directory -Force $OutputDir | Out-Null
$OutputDir = (Resolve-Path $OutputDir).Path
$gates = [ordered]@{}
$started = (Get-Date).ToUniversalTime().ToString('o')
$isWindowsHost = ($IsWindows -or $env:OS -eq 'Windows_NT')

$hardware = [ordered]@{
    os = [System.Environment]::OSVersion.VersionString
    powershell = $PSVersionTable.PSVersion.ToString()
    is_windows = [bool]$isWindowsHost
    cpu_name = $null
    gpu_names = @()
    physical_memory_bytes = $null
}
try {
    $cpu = Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cpu) { $hardware.cpu_name = $cpu.Name }
    $gpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue
    if ($gpus) { $hardware.gpu_names = @($gpus | ForEach-Object { $_.Name }) }
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
    if ($os) { $hardware.physical_memory_bytes = [int64]$os.TotalVisibleMemorySize * 1024 }
} catch {
    $hardware.cim_error = $_.Exception.Message
}

Write-Output 'VALIDATION_STEP download_verify'
& (Join-Path $PSScriptRoot 'download.ps1') -WeightsRoot $WeightsRoot -VerifyOnly
$manifestPath = Join-Path $WeightsRoot 'qwen4-boom-release-manifest.json'
$manifest = Read-JsonFile $manifestPath
if (-not $manifest) { throw "Manifest missing after verification: $manifestPath" }

$installedBytes = [int64]0
$modelFiles = @()
if (Test-Path $WeightsRoot) {
    Get-ChildItem -Recurse -File $WeightsRoot | Where-Object { $_.FullName -notmatch '[\\/]\.cache[\\/]' } | ForEach-Object {
        $installedBytes += [int64]$_.Length
        $modelFiles += [ordered]@{ path = $_.FullName; size_bytes = [int64]$_.Length }
    }
}

Add-Gate $gates 'MODEL_SIZE20' $(if ([int64]$manifest.package_model_bytes -le 20000000000) { 'MEASURED_PASS' } else { 'MEASURED_FAIL' }) "payload_bytes=$($manifest.package_model_bytes)" 'exact model payload files only, decimal cap'
Add-Gate $gates 'INSTALLED_SIZE20' $(if ($installedBytes -le 20000000000) { 'MEASURED_PASS_MODEL_DIRECTORY_ONLY' } else { 'MEASURED_FAIL' }) "weights_root_bytes_excluding_hf_cache=$installedBytes" 'runtime/build scratch and Windows dependency footprint are reported separately, not hidden'
Add-Gate $gates 'RAM2' 'UNVERIFIED' 'strict page-cache/PSS/system-commit attribution not yet implemented in this validator' 'never infer PASS from one RSS sample'
Add-Gate $gates 'VRAM3' 'UNVERIFIED' 'Windows GPU budget telemetry not yet implemented in this validator' 'nvidia-smi alone would be insufficient and is not used as proof'
Add-Gate $gates 'CPU2' 'UNVERIFIED' 'physical-core affinity and SMT policy are not proven by thread count alone' 'validator uses requested benchmark thread count but does not claim strict affinity'
Add-Gate $gates 'SSD100' 'UNVERIFIED' 'physical read/write throttling and cold-cache control not yet implemented' 'no SSD pass is inferred from file size or mmap behavior'

Write-Output 'VALIDATION_STEP smoke'
$smokeOut = Join-Path $OutputDir 'smoke'
& (Join-Path $PSScriptRoot 'smoke.ps1') -BuildDir $BuildDir -WeightsRoot $WeightsRoot -OutputDir $smokeOut -Threads $Threads -MaxTokens $MaxTokens -SkipHashCheck:$SkipHashCheck
$smokeStatus = 'FAIL_OR_MISSING'
$actual = Read-JsonFile (Join-Path $smokeOut 'ACTUAL_GENERATION.json')
if ($actual -and $actual.status) { $smokeStatus = [string]$actual.status }
Add-Gate $gates 'RUNNABLE_OFFLINE_FULL' $(if ($smokeStatus -eq 'PASS_REAL_API_SMOKE') { 'MEASURED_FUNCTIONAL_SMOKE_PASS_NOT_FULL_CAPABILITY_PROOF' } else { 'MEASURED_FAIL_OR_INCOMPLETE' }) (Join-Path $smokeOut 'ACTUAL_GENERATION.json') 'offline localhost API smoke; full offline clean-directory validation remains required'
$vision = Read-JsonFile (Join-Path $smokeOut 'VISION_SMOKE.json')
Add-Gate $gates 'VISION' $(if ($vision -and $vision.status -eq 'PASS_REAL_VISION_REQUEST') { 'MEASURED_SMOKE_PASS_QUALITY_UNVERIFIED' } else { 'MEASURED_FAIL_OR_UNVERIFIED' }) (Join-Path $smokeOut 'VISION_SMOKE.json') 'synthetic image smoke only, not ChartQA/DocVQA/TextVQA quality benchmark'

if (-not $SkipBenchmarks) {
    Write-Output 'VALIDATION_STEP single_benchmark'
    $benchOut = Join-Path $OutputDir 'benchmark'
    & (Join-Path $PSScriptRoot 'bench.ps1') -BuildDir $BuildDir -WeightsRoot $WeightsRoot -OutputDir $benchOut -Runs $Runs -MaxTokens $MaxTokens -Threads $Threads -GpuLayers $GpuLayers -SkipHashCheck:$SkipHashCheck

    Write-Output 'VALIDATION_STEP parallel_benchmark'
    $parallelOut = Join-Path $OutputDir 'parallel'
    & (Join-Path $PSScriptRoot 'bench_parallel.ps1') -BuildDir $BuildDir -WeightsRoot $WeightsRoot -OutputDir $parallelOut -Threads $Threads -MaxTokens $MaxTokens -ParallelLevels $ParallelLevels -GpuLayers $GpuLayers
} else {
    Write-Output 'VALIDATION_STEP benchmarks_skipped'
}

$benchSummary = Read-JsonFile (Join-Path $OutputDir 'benchmark\benchmark_summary.json')
$medianTps = $null
if ($benchSummary -and $benchSummary.summaries) {
    foreach ($s in $benchSummary.summaries) {
        if ($s.mode -eq 'baseline') { $medianTps = $s.median_accepted_output_tokens_per_second }
    }
}
if ($isWindowsHost -and ($hardware.gpu_names -match 'RX 570|Radeon RX 570')) {
    if ($null -ne $medianTps) {
        Add-Gate $gates 'SPEED100_RX570_SINGLE' $(if ([double]$medianTps -ge 100.0) { 'MEASURED_PASS_PENDING_STRICT_RESOURCE_ATTRIBUTION' } else { 'MEASURED_FAIL' }) "median_accepted_output_tokens_per_second=$medianTps" 'measured on RX570 host, but joint RAM/VRAM/CPU/SSD caps still separate'
    } else {
        Add-Gate $gates 'SPEED100_RX570_SINGLE' 'UNVERIFIED' 'benchmark summary missing' 'target-like host detected but no parseable result'
    }
} else {
    Add-Gate $gates 'SPEED100_RX570_SINGLE' 'UNVERIFIED_NOT_TARGET_HARDWARE' "median_accepted_output_tokens_per_second=$medianTps" 'non-RX570/non-Windows results are research evidence only'
}

$parallelIsolation = Read-JsonFile (Join-Path $OutputDir 'parallel\PARALLEL_ISOLATION.json')
if ($parallelIsolation -and $parallelIsolation.parallel10_pass) {
    Add-Gate $gates 'PARALLEL10_ACTIVE' 'MEASURED_SHORT_HARNESS_PASS_LONG_WORKLOAD_UNVERIFIED' (Join-Path $OutputDir 'parallel\PARALLEL_ISOLATION.json') 'sentinel isolation/pass is not proof of sustained 10 long active decode slots'
} else {
    Add-Gate $gates 'PARALLEL10_ACTIVE' 'UNVERIFIED_OR_FAIL' (Join-Path $OutputDir 'parallel\PARALLEL_ISOLATION.json') 'requires explicit active-slot evidence and long realistic requests'
}
foreach ($name in @('QUALITY_ORIGINAL_NONINFERIOR','QUALITY_ORIGINAL_SUPERIOR','QUALITY_BASE','CONTEXT128K','CONTEXT1M','SPEC_EXACT','JOINT_PROFILE','COMPETITOR_PARETO')) {
    Add-Gate $gates $name 'UNVERIFIED' 'not executed by this validator yet' 'must be measured separately; no pass is inherited from smoke or size'
}
$profilePath = Join-Path $PSScriptRoot 'runtime/boom_final/ready_profile.json'
$profile = Read-JsonFile $profilePath
if ($profile -and $profile.mtp -and $profile.mtp.mode -ne 'none') {
    $gates['SPEC_EXACT'].status = 'MEASURED_FAIL_EXACT_SEQUENCE'
    $gates['SPEC_EXACT'].evidence = 'controlled 256-token cold benchmark content hashes differed from the no-spec target; see OWN_SPEED_COMPARISON'
    $gates['SPEC_EXACT'].boundary = 'MTP remains opt-in experimental acceleration, not exactness-compliant default execution'
} else {
    $gates['SPEC_EXACT'].status = 'NOT_APPLICABLE_MTP_DISABLED'
    $gates['SPEC_EXACT'].evidence = 'speculative MTP is disabled in the default final profile'
}

$releaseGo = $false
$report = [ordered]@{
    schema_version = 'qwen4-boom.strict-validation-report.v1'
    created_utc = $started
    finished_utc = (Get-Date).ToUniversalTime().ToString('o')
    hardware = $hardware
    manifest = $manifestPath
    installed_files = $modelFiles
    installed_bytes_excluding_hf_cache = $installedBytes
    gates = $gates
    release_go = $releaseGo
    release_status = 'NO_GO_OR_PENDING_LOCAL_VALIDATION_BECAUSE_REQUIRED_GATES_ARE_UNVERIFIED'
    honesty_note = 'This report intentionally distinguishes measured smoke/size facts from unverified strict resource, quality, speed, context, concurrency and competitor gates.'
}
$reportPath = Join-Path $OutputDir 'VALIDATION_REPORT.json'
$report | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 $reportPath
Write-Output "VALIDATION_REPORT $reportPath"
Write-Output "RELEASE_STATUS $($report.release_status)"
