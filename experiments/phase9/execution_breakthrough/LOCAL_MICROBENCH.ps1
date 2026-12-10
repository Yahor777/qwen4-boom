#requires -Version 7.0
param(
  [string]$BuildDir = "build-phase9",
  [int]$Iterations = 100,
  [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (Test-Path (Join-Path $ScriptRoot "CMakeLists.txt")) {
  $ProjectRoot = $ScriptRoot
} else {
  $ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $ScriptRoot "../../../experiments/phase9/execution_breakthrough"))
}
if (-not (Test-Path (Join-Path $ProjectRoot "CMakeLists.txt"))) { throw "Phase 9 benchmark project not found at $ProjectRoot" }
$Root = $ProjectRoot
Write-Host "Phase 9 microbenchmark project root: $ProjectRoot"
Write-Host "Phase 9 local result root: $ScriptRoot"
Write-Host "This script downloads no model files and no external dependencies."

function Require-Command([string]$Name) {
  if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) { throw "Required dependency '$Name' is missing. Install it or use -SkipBuild only if binaries already exist." }
}
function Invoke-Native {
  param([string]$File, [string[]]$Args)
  & $File @Args
  if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code ${LASTEXITCODE}: $File $($Args -join ' ')" }
}

if (-not $SkipBuild) {
  Require-Command cmake
  Require-Command glslangValidator
  $configureLog = Join-Path $Root "local-cmake-configure.log"
  $buildLog = Join-Path $Root "local-cmake-build.log"
  & cmake -S $Root -B (Join-Path $Root $BuildDir) -DCMAKE_BUILD_TYPE=Release *>&1 | Tee-Object $configureLog
  if ($LASTEXITCODE -ne 0) { throw "CMake configure failed; see $configureLog" }
  & cmake --build (Join-Path $Root $BuildDir) --config Release *>&1 | Tee-Object $buildLog
  if ($LASTEXITCODE -ne 0) { throw "CMake build failed; see $buildLog" }
}

$outDir = Join-Path $ScriptRoot "local-results"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$cpuCsv = Join-Path $outDir "INT4_CPU_LOCAL.csv"
$cpuExe = Get-ChildItem -Path (Join-Path $Root $BuildDir) -Recurse -Filter "int4_cpu_benchmark*" |
  Where-Object { $_.Extension -in @("", ".exe") } | Select-Object -First 1 -ExpandProperty FullName
if (-not $cpuExe) { throw "int4_cpu_benchmark executable not found under $BuildDir" }

foreach ($width in @(96,112,128,144,256,512)) {
  $tmp = Join-Path $outDir "int4_w$width.csv"
  Invoke-Native $cpuExe @("$width", "$Iterations", "$tmp")
  if (-not (Test-Path $tmp)) { throw "CPU benchmark did not write $tmp" }
}
Get-Content (Join-Path $outDir "int4_w96.csv") | Set-Content $cpuCsv
foreach ($width in @(112,128,144,256,512)) {
  Get-Content (Join-Path $outDir "int4_w$width.csv") | Select-Object -Skip 1 | Add-Content $cpuCsv
}
Write-Host "CPU control CSV: $cpuCsv"

$vkExe = Get-ChildItem -Path (Join-Path $Root $BuildDir) -Recurse -Filter "vulkan_phase9_bench*" |
  Where-Object { $_.Extension -in @("", ".exe") } | Select-Object -First 1 -ExpandProperty FullName
if (-not $vkExe) {
  Write-Warning "Vulkan runner was not built. GPU result is BLOCKED, not zero."
  exit 2
}

$vkCsv = Join-Path $outDir "VULKAN_PHASE9_LOCAL.csv"
"mode,width_or_nkv,rows_or_nkv,cols_or_ntokens,batch,iterations,cold_wall_ns,median_warm_wall_ns,p95_warm_wall_ns,cold_gpu_ns,median_warm_gpu_ns,p95_warm_gpu_ns,logical_weight_bytes,numerical_max_abs_error,numerical_max_rel_error,validation_status,timestamp_status,device,driver_version,api_version,memory_heaps" | Set-Content $vkCsv
$blockedLog = Join-Path $outDir "VULKAN_BLOCKED.log"
"" | Set-Content $blockedLog

function Invoke-VulkanBench {
  param([string[]]$BenchArgs, [switch]$AllowBlocked)
  $err = Join-Path $outDir ("vk-stderr-" + [Guid]::NewGuid().ToString("N") + ".log")
  $lines = & $vkExe @BenchArgs 2>$err
  $code = $LASTEXITCODE
  $errText = Get-Content $err -Raw -ErrorAction SilentlyContinue
  Remove-Item $err -Force -ErrorAction SilentlyContinue
  if ($code -ne 0) {
    $entry = "BLOCKED exit=$code args=$($BenchArgs -join ' ')`n$errText`n"
    Add-Content $blockedLog $entry
    if (-not $AllowBlocked) { throw "Vulkan benchmark blocked/failed; see $blockedLog" }
    Write-Warning "Vulkan benchmark blocked; see $blockedLog"
    return
  }
  $lines | Add-Content $vkCsv
}

# Replicate 64 routed experts so even narrow widths exceed small device caches.
foreach ($width in @(96,112,128,144,256,512)) {
  foreach ($shape in @(@($width,2048),@(2048,$width))) {
    $replicatedRows = $shape[0] * 64
    Invoke-VulkanBench @("int4", (Join-Path $Root "$BuildDir/int4_routed_matvec.spv"), "$replicatedRows", "$($shape[1])", "4", "$Iterations", "$width")
  }
}
foreach ($nkv in @(2048,8192,32768)) {
  Invoke-VulkanBench @("qsa", (Join-Path $Root "$BuildDir/qsa_f16_indexer.spv"), "$nkv", "8", "$Iterations") -AllowBlocked
  Invoke-VulkanBench @("qsa_fp32", (Join-Path $Root "$BuildDir/qsa_f16load_fp32_indexer.spv"), "$nkv", "8", "$Iterations") -AllowBlocked
}
Write-Host "Vulkan CSV: $vkCsv"
Write-Host "Any unsupported feature or validation failure is recorded as BLOCKED in $blockedLog; do not substitute CPU numbers."
