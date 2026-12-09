#requires -Version 7.0
param(
  [string]$BuildDir = "build-phase8",
  [int]$Iterations = 100,
  [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Phase 8 microbenchmark root: $Root"
Write-Host "This script downloads no model files and no external dependencies."

if (-not $SkipBuild) {
  cmake -S $Root -B (Join-Path $Root $BuildDir) -DCMAKE_BUILD_TYPE=Release
  cmake --build (Join-Path $Root $BuildDir) --config Release
}

$outDir = Join-Path $Root "local-results"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$cpuCsv = Join-Path $outDir "INT4_CPU_LOCAL.csv"
$cpuExe = Get-ChildItem -Path (Join-Path $Root $BuildDir) -Recurse -Filter "int4_cpu_benchmark*" |
  Where-Object { $_.Extension -in @("", ".exe") } | Select-Object -First 1 -ExpandProperty FullName
if (-not $cpuExe) { throw "int4_cpu_benchmark executable not found under $BuildDir" }

foreach ($width in @(96,112,128,144,256,512)) {
  $tmp = Join-Path $outDir "int4_w$width.csv"
  & $cpuExe $width $Iterations $tmp | Out-Null
  if (-not (Test-Path $tmp)) { throw "CPU benchmark did not write $tmp" }
}
Get-Content (Join-Path $outDir "int4_w96.csv") | Set-Content $cpuCsv
foreach ($width in @(112,128,144,256,512)) {
  Get-Content (Join-Path $outDir "int4_w$width.csv") | Select-Object -Skip 1 | Add-Content $cpuCsv
}
Write-Host "CPU control CSV: $cpuCsv"

$vkExe = Get-ChildItem -Path (Join-Path $Root $BuildDir) -Recurse -Filter "vulkan_phase8_bench*" |
  Where-Object { $_.Extension -in @("", ".exe") } | Select-Object -First 1 -ExpandProperty FullName
if (-not $vkExe) {
  Write-Warning "Vulkan runner was not built. GPU result is BLOCKED, not zero."
  exit 2
}

$vkCsv = Join-Path $outDir "VULKAN_PHASE8_LOCAL.csv"
"mode,width_or_nkv,rows_or_nkv,cols_or_ntokens,batch,iterations,median_ns,p95_ns,logical_weight_bytes,device" | Set-Content $vkCsv
# Replicate 64 routed experts so even narrow widths expose enough parallel rows.
# This is still a small synthetic benchmark: about 21 MB of expert weights at width96
# and about 113 MB at width512, with no model download.
function Invoke-VulkanBench {
  param([string[]]$BenchArgs)
  $lines = & $vkExe @BenchArgs
  if ($LASTEXITCODE -ne 0) { throw "Vulkan benchmark blocked/failed with exit code $LASTEXITCODE; preserve the stderr above and report BLOCKED" }
  $lines | Add-Content $vkCsv
}

foreach ($width in @(96,112,128,144,256,512)) {
  foreach ($shape in @(@($width,2048),@(2048,$width))) {
    $replicatedRows = $shape[0] * 64
    Invoke-VulkanBench @("int4", (Join-Path $Root "$BuildDir/int4_routed_matvec.spv"), "$replicatedRows", "$($shape[1])", "4", "$Iterations", "$width")
  }
}
foreach ($nkv in @(2048,8192,32768)) {
  Invoke-VulkanBench @("qsa", (Join-Path $Root "$BuildDir/qsa_f16_indexer.spv"), "$nkv", "8", "$Iterations")
}
Write-Host "Vulkan CSV: $vkCsv"
Write-Host "If dispatch fails on RX570/gfx803, preserve stderr and report BLOCKED; do not substitute CPU numbers."
