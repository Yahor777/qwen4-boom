<#
Qwen4-35B-A3B local RX570/Vulkan benchmark harness.

Purpose: reproduce decode/prefill measurements on the actual Windows machine.
These are local measurements only; do not replace them with cloud-CPU numbers.

Example:
  powershell -ExecutionPolicy Bypass -File .\LOCAL_BENCHMARK.ps1 `
    -ModelRoot D:\models\qwen4 -LlamaCppRoot D:\src\llama.cpp -Quant UD-IQ1_S -Quick

Defaults are intentionally conservative for an RX570 8GB + 24GB RAM:
all 40 main MoE expert layers remain on CPU/RAM (`--n-cpu-moe 40`), while dense
attention/shared-expert/KV/MTP work is offloaded to Vulkan (`-ngl 99`).
#>

[CmdletBinding()]
param(
  [string]$ModelRoot = "$env:USERPROFILE\models\qwen4-35b-a3b",
  [string]$LlamaCppRoot = "$env:USERPROFILE\src\llama.cpp",
  [string]$Quant = "UD-IQ1_S",
  [string]$OutDir = ".\qwen4-rx570-benchmark-results",
  [int[]]$Contexts = @(32768, 131072),
  [int]$PromptTokens = 512,
  [int]$GenTokens = 128,
  [int]$Runs = 2,
  [int]$NCpuMoe = 40,
  [switch]$BuildLlamaCpp,
  [switch]$SkipDownload,
  [switch]$IncludeVisionDownload,
  [switch]$Quick
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ($Quick) {
  $Contexts = @(32768)
  $PromptTokens = 256
  $GenTokens = 64
  $Runs = 1
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$runId = Get-Date -Format 'yyyyMMdd-HHmmss'
$csvPath = Join-Path $OutDir "qwen4_rx570_results_$runId.csv"
$metaPath = Join-Path $OutDir "qwen4_rx570_machine_$runId.json"

function Write-Log([string]$Message) {
  $line = "[$(Get-Date -Format 'HH:mm:ss')] $Message"
  Write-Host $line
}

function Get-FirstCommand([string[]]$Names) {
  foreach ($name in $Names) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($null -ne $cmd) { return $cmd.Source }
  }
  return $null
}

$machine = [ordered]@{
  timestamp_utc = (Get-Date).ToUniversalTime().ToString('o')
  os = [System.Environment]::OSVersion.VersionString
  powershell = $PSVersionTable.PSVersion.ToString()
  cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
  logical_processors = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum
  physical_cores = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
  ram_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
  gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object {
    [ordered]@{ name=$_.Name; driver_version=$_.DriverVersion; adapter_ram_bytes=$_.AdapterRAM; pnp_device_id=$_.PNPDeviceID }
  })
  quant = $Quant
  contexts = $Contexts
  prompt_tokens = $PromptTokens
  gen_tokens = $GenTokens
  runs = $Runs
  n_cpu_moe = $NCpuMoe
}
$machine | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $metaPath

$vulkaninfo = Get-FirstCommand @('vulkaninfo.exe','vulkaninfo')
if ($null -ne $vulkaninfo) {
  try { & $vulkaninfo --summary 2>&1 | Set-Content -Encoding UTF8 (Join-Path $OutDir "vulkaninfo_$runId.txt") } catch {}
}

if ($BuildLlamaCpp) {
  if (-not (Test-Path $LlamaCppRoot)) {
    New-Item -ItemType Directory -Force -Path (Split-Path $LlamaCppRoot -Parent) | Out-Null
    git clone https://github.com/ggml-org/llama.cpp $LlamaCppRoot
  }
  $buildDir = Join-Path $LlamaCppRoot 'build-vulkan'
  cmake -S $LlamaCppRoot -B $buildDir -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_ROCM=OFF -DBUILD_SHARED_LIBS=OFF
  cmake --build $buildDir --config Release --parallel --target llama-cli llama-server llama-bench
}

$llamaCli = Get-FirstCommand @('llama-cli.exe','llama-cli')
if ($null -eq $llamaCli) {
  $candidates = @(
    (Join-Path $LlamaCppRoot 'build-vulkan\bin\Release\llama-cli.exe'),
    (Join-Path $LlamaCppRoot 'build-vulkan\bin\llama-cli.exe'),
    (Join-Path $LlamaCppRoot 'build\bin\Release\llama-cli.exe'),
    (Join-Path $LlamaCppRoot 'build\bin\llama-cli.exe')
  )
  $llamaCli = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if ($null -eq $llamaCli -or -not (Test-Path $llamaCli)) {
  throw "llama-cli not found. Build llama.cpp with -DGGML_VULKAN=ON or pass -BuildLlamaCpp."
}
$llamaCli = (Resolve-Path $llamaCli).Path
Write-Log "llama-cli: $llamaCli"

$modelDir = Join-Path $ModelRoot $Quant
$file1 = Join-Path $modelDir "Qwen4-35B-A3B-$Quant-00001-of-00002.gguf"
$file2 = Join-Path $modelDir "Qwen4-35B-A3B-$Quant-00002-of-00002.gguf"

if (-not $SkipDownload -and -not (Test-Path $file1)) {
  $hf = Get-FirstCommand @('hf.exe','hf','huggingface-cli.exe','huggingface-cli')
  if ($null -eq $hf) { throw "Hugging Face CLI not found. Install with: pip install -U \"huggingface_hub[cli]\"" }
  New-Item -ItemType Directory -Force -Path $ModelRoot | Out-Null
  Write-Log "Downloading $Quant GGUF files. This is large; engram is required for complete-model measurements."
  & $hf download unsloth/Qwen4-35B-A3B-GGUF --include "$Quant/*" --local-dir $ModelRoot
  if ($LASTEXITCODE -ne 0) { throw "hf download failed with exit code $LASTEXITCODE" }
  if ($IncludeVisionDownload) {
    & $hf download unsloth/Qwen4-35B-A3B-GGUF --include "mmproj-BF16.gguf" --local-dir $ModelRoot
  }
}

if (-not (Test-Path $file1)) { throw "Missing model file: $file1" }
if (-not (Test-Path $file2)) {
  Write-Log "WARNING: second GGUF/engram file not found: $file2. Results are not complete-model measurements."
}

# Deterministic fixed prompt. Repetition is deliberate: this measures decode/cache behavior,
# not linguistic quality.
$unit = 'Implement a robust streaming parser and explain edge cases. '
$repeatCount = [Math]::Max(1, [int]($PromptTokens / 8))
$prompt = ($unit * $repeatCount)

$rows = New-Object System.Collections.Generic.List[object]

function Invoke-DecodeBenchmark {
  param(
    [int]$Context,
    [int]$DraftMax,
    [int]$RepeatIndex,
    [bool]$DisableHostVisibleVidmem,
    [string]$Label
  )

  $args = @(
    '-m', $file1,
    '--load-mode', 'mmap',
    '--lazy-mode', 'on',
    '-ot', 'per_layer_token_embd=CPU',
    '-ngl', '99',
    '--n-cpu-moe', "$NCpuMoe",
    '-c', "$Context",
    '-n', "$GenTokens",
    '--ignore-eos',
    '--reasoning', 'off',
    '--temp', '0',
    '--top-k', '1',
    '--no-warmup',
    '-p', $prompt
  )
  if ($DraftMax -gt 0) {
    $args += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftMax")
  }

  $logFile = Join-Path $OutDir ("{0}_ctx{1}_draft{2}_run{3}_{4}.log" -f $Label,$Context,$DraftMax,$RepeatIndex,$runId)
  Write-Log "RUN $Label ctx=$Context draft=$DraftMax repeat=$RepeatIndex hostvidmem_disabled=$DisableHostVisibleVidmem"

  $oldEnv = $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM
  if ($DisableHostVisibleVidmem) { $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM='1' } else { Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM -ErrorAction SilentlyContinue }
  $watch = [System.Diagnostics.Stopwatch]::StartNew()
  & $llamaCli @args *> $logFile
  $exitCode = $LASTEXITCODE
  $watch.Stop()
  if ($null -eq $oldEnv) { Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM -ErrorAction SilentlyContinue } else { $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=$oldEnv }

  $text = Get-Content -Raw $logFile
  $decodeMatches = [regex]::Matches($text, '([\d]+(?:\.[\d]+)?)\s+tokens per second')
  $decodeTps = $null
  if ($decodeMatches.Count -gt 0) { $decodeTps = [double]$decodeMatches[$decodeMatches.Count-1].Groups[1].Value }
  $promptTps = $null
  $promptMatch = [regex]::Match($text, 'prompt eval time\s*=\s*[^\r\n]*?([\d]+(?:\.[\d]+)?)\s+tokens per second')
  if ($promptMatch.Success) { $promptTps = [double]$promptMatch.Groups[1].Value }

  $row = [ordered]@{
    label = $Label
    context = $Context
    draft_max = $DraftMax
    repeat_index = $RepeatIndex
    disable_host_visible_vidmem = $DisableHostVisibleVidmem
    exit_code = $exitCode
    wall_seconds = [Math]::Round($watch.Elapsed.TotalSeconds,3)
    decode_tokens_per_second_parsed = $decodeTps
    prompt_tokens_per_second_parsed = $promptTps
    log_file = $logFile
    command = ($args -join ' ')
  }
  $rows.Add([pscustomobject]$row)
  Write-Log "  exit=$exitCode decode_tps=$decodeTps prompt_tps=$promptTps wall=$([Math]::Round($watch.Elapsed.TotalSeconds,2))s"
}

foreach ($ctx in $Contexts) {
  for ($i=1; $i -le $Runs; $i++) {
    Invoke-DecodeBenchmark -Context $ctx -DraftMax 0 -RepeatIndex $i -DisableHostVisibleVidmem:$false -Label 'baseline'
  }
  foreach ($draft in @(2,3)) {
    for ($i=1; $i -le $Runs; $i++) {
      Invoke-DecodeBenchmark -Context $ctx -DraftMax $draft -RepeatIndex $i -DisableHostVisibleVidmem:$false -Label 'mtp'
    }
  }
  # RX570/Polaris often has only 256MiB CPU-visible VRAM. This setting avoids the repeated-request
  # regression observed when checkpoint buffers migrate to GTT.
  for ($i=1; $i -le $Runs; $i++) {
    Invoke-DecodeBenchmark -Context $ctx -DraftMax 2 -RepeatIndex $i -DisableHostVisibleVidmem:$true -Label 'mtp_nohostvidmem'
  }
}

$rows | Export-Csv -NoTypeInformation -Encoding UTF8 $csvPath
Write-Log "Wrote CSV: $csvPath"
Write-Log "Wrote machine metadata: $metaPath"
Write-Log "Raw logs are in $OutDir. Report parsed values only together with these raw logs."
