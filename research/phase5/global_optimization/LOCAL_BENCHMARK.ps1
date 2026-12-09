<#
Qwen4-35B-A3B local RX570/Vulkan benchmark harness.

Purpose: reproduce decode/prefill measurements on the actual Windows machine.
These are local measurements only; do not replace them with cloud-CPU numbers.

The harness uses llama-server, not one-shot llama-cli processes. Repeated requests
therefore hit the same runtime and can expose checkpoint/cache regressions on RX570.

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
  [int]$ServerStartTimeoutSec = 1200,
  [int]$RequestTimeoutSec = 1800,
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
  $ServerStartTimeoutSec = 600
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$runId = Get-Date -Format 'yyyyMMdd-HHmmss'
$csvPath = Join-Path $OutDir "qwen4_rx570_results_$runId.csv"
$metaPath = Join-Path $OutDir "qwen4_rx570_machine_$runId.json"

function Write-Log([string]$Message) {
  Write-Host "[$(Get-Date -Format 'HH:mm:ss')] $Message"
}

function Get-FirstCommand([string[]]$Names) {
  foreach ($name in $Names) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($null -ne $cmd) { return $cmd.Source }
  }
  return $null
}

function Resolve-LlamaServer {
  $builtCandidates = @(
    (Join-Path $LlamaCppRoot 'build-vulkan\bin\Release\llama-server.exe'),
    (Join-Path $LlamaCppRoot 'build-vulkan\bin\llama-server.exe'),
    (Join-Path $LlamaCppRoot 'build\bin\Release\llama-server.exe'),
    (Join-Path $LlamaCppRoot 'build\bin\llama-server.exe')
  )

  # When the harness built Vulkan itself, never silently substitute a PATH binary:
  # that binary may be a CPU/CUDA build and would invalidate the measurement.
  if ($BuildLlamaCpp) {
    foreach ($candidate in $builtCandidates) {
      if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    }
    throw "llama-server.exe was not found in the Vulkan build tree under $LlamaCppRoot"
  }

  $fromPath = Get-FirstCommand @('llama-server.exe','llama-server')
  if ($null -ne $fromPath) { return $fromPath }
  foreach ($candidate in $builtCandidates) {
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
  }
  throw "llama-server not found. Build llama.cpp with -DGGML_VULKAN=ON or pass -BuildLlamaCpp."
}

function Get-ObjectPropertyValue([object]$Object, [string]$Name) {
  if ($null -eq $Object) { return $null }
  $property = $Object.PSObject.Properties[$Name]
  if ($null -eq $property) { return $null }
  return $property.Value
}

function ConvertTo-WindowsCommandLineArgument([string]$Argument) {
  if ($Argument -notmatch '[\s"]') { return $Argument }
  # Win32 command-line quoting: double existing backslashes before quotes,
  # escape quotes, and double trailing backslashes before the closing quote.
  $escaped = $Argument -replace '(\\*)"', '$1$1\"'
  $escaped = $escaped -replace '(\\+)$', '$1$1'
  return '"' + $escaped + '"'
}

function Get-FreeTcpPort {
  $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
  $listener.Start()
  $port = $listener.LocalEndpoint.Port
  $listener.Stop()
  return $port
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
  benchmark_mode = 'persistent llama-server; repeated requests in one runtime'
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
  cmake --build $buildDir --config Release --parallel --target llama-server
}

$llamaServer = Resolve-LlamaServer
Write-Log "llama-server: $llamaServer"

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
# not linguistic quality. Repeated requests intentionally reuse the same prompt.
$unit = 'Implement a robust streaming parser and explain edge cases. '
$repeatCount = [Math]::Max(1, [int]($PromptTokens / 8))
$prompt = ($unit * $repeatCount)
$rows = New-Object System.Collections.Generic.List[object]

function Start-BenchmarkServer {
  param(
    [int]$Context,
    [int]$DraftMax,
    [bool]$DisableHostVisibleVidmem,
    [string]$Label
  )

  $port = Get-FreeTcpPort
  $serverArgs = @(
    '-m', $file1,
    '--host', '127.0.0.1',
    '--port', "$port",
    '--load-mode', 'mmap',
    '--lazy-mode', 'on',
    '-ot', 'per_layer_token_embd=CPU',
    '-ngl', '99',
    '--n-cpu-moe', "$NCpuMoe",
    '-c', "$Context",
    '--reasoning', 'off',
    '--no-warmup'
  )
  if ($DraftMax -gt 0) {
    $serverArgs += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftMax")
  }

  $stdoutFile = Join-Path $OutDir ("{0}_ctx{1}_draft{2}_server_stdout_{3}.log" -f $Label,$Context,$DraftMax,$runId)
  $stderrFile = Join-Path $OutDir ("{0}_ctx{1}_draft{2}_server_stderr_{3}.log" -f $Label,$Context,$DraftMax,$runId)
  Write-Log "START $Label ctx=$Context draft=$DraftMax hostvidmem_disabled=$DisableHostVisibleVidmem port=$port"

  $argumentLine = ($serverArgs | ForEach-Object { ConvertTo-WindowsCommandLineArgument $_ }) -join ' '
  $oldEnv = $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM
  if ($DisableHostVisibleVidmem) { $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM='1' } else { Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM -ErrorAction SilentlyContinue }
  $process = Start-Process -FilePath $llamaServer -ArgumentList $argumentLine -RedirectStandardOutput $stdoutFile -RedirectStandardError $stderrFile -PassThru -NoNewWindow
  if ($null -eq $oldEnv) { Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM -ErrorAction SilentlyContinue } else { $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=$oldEnv }

  $deadline = (Get-Date).AddSeconds($ServerStartTimeoutSec)
  $ready = $false
  while ((Get-Date) -lt $deadline) {
    if ($process.HasExited) {
      throw "llama-server exited during startup with code $($process.ExitCode); see $stdoutFile and $stderrFile"
    }
    try {
      Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -Method Get -TimeoutSec 5 | Out-Null
      $ready = $true
      break
    } catch {
      Start-Sleep -Seconds 2
    }
  }
  if (-not $ready) {
    try { Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue } catch {}
    throw "llama-server did not become ready within $ServerStartTimeoutSec seconds; see $stdoutFile and $stderrFile"
  }

  return [ordered]@{
    process = $process
    port = $port
    stdout_file = $stdoutFile
    stderr_file = $stderrFile
    command = $argumentLine
  }
}

function Invoke-CompletionBenchmark {
  param(
    [int]$Port,
    [int]$Context,
    [int]$DraftMax,
    [int]$RepeatIndex,
    [bool]$DisableHostVisibleVidmem,
    [string]$Label,
    [string]$ServerStdoutFile,
    [string]$ServerStderrFile,
    [string]$ServerCommand
  )

  $body = [ordered]@{
    prompt = $prompt
    n_predict = $GenTokens
    temperature = 0.0
    top_k = 1
    ignore_eos = $true
    stream = $false
    cache_prompt = $true
  } | ConvertTo-Json -Compress

  $responseFile = Join-Path $OutDir ("{0}_ctx{1}_draft{2}_run{3}_response_{4}.json" -f $Label,$Context,$DraftMax,$RepeatIndex,$runId)
  Write-Log "RUN $Label ctx=$Context draft=$DraftMax repeat=$RepeatIndex"
  $watch = [System.Diagnostics.Stopwatch]::StartNew()
  $errorText = $null
  $response = $null
  try {
    $response = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec $RequestTimeoutSec
  } catch {
    $errorText = $_.Exception.Message
  }
  $watch.Stop()

  if ($null -ne $response) {
    $response | ConvertTo-Json -Depth 10 | Set-Content -Encoding UTF8 $responseFile
  } else {
    [ordered]@{ error = $errorText } | ConvertTo-Json | Set-Content -Encoding UTF8 $responseFile
  }

  $decodeTps = $null
  $promptTps = $null
  $predictedTokens = $null
  $promptTokensActual = $null
  $timings = Get-ObjectPropertyValue $response 'timings'
  if ($null -ne $timings) {
    $rawDecode = Get-ObjectPropertyValue $timings 'predicted_per_second'
    $rawPrompt = Get-ObjectPropertyValue $timings 'prompt_per_second'
    $rawPredicted = Get-ObjectPropertyValue $timings 'predicted_n'
    $rawPromptN = Get-ObjectPropertyValue $timings 'prompt_n'
    if ($null -ne $rawDecode) { $decodeTps = [double]$rawDecode }
    if ($null -ne $rawPrompt) { $promptTps = [double]$rawPrompt }
    if ($null -ne $rawPredicted) { $predictedTokens = [int]$rawPredicted }
    if ($null -ne $rawPromptN) { $promptTokensActual = [int]$rawPromptN }
  }

  $row = [ordered]@{
    label = $Label
    context = $Context
    draft_max = $DraftMax
    repeat_index = $RepeatIndex
    disable_host_visible_vidmem = $DisableHostVisibleVidmem
    error = $errorText
    wall_seconds = [Math]::Round($watch.Elapsed.TotalSeconds,3)
    decode_tokens_per_second = $decodeTps
    prompt_tokens_per_second = $promptTps
    predicted_tokens = $predictedTokens
    prompt_tokens_actual = $promptTokensActual
    response_file = $responseFile
    server_stdout_file = $ServerStdoutFile
    server_stderr_file = $ServerStderrFile
    server_command = $ServerCommand
  }
  $rows.Add([pscustomobject]$row)
  Write-Log "  decode_tps=$decodeTps prompt_tps=$promptTps predicted=$predictedTokens wall=$([Math]::Round($watch.Elapsed.TotalSeconds,2))s error=$errorText"
}

function Invoke-ServerConfiguration {
  param(
    [int]$Context,
    [int]$DraftMax,
    [bool]$DisableHostVisibleVidmem,
    [string]$Label
  )
  $server = Start-BenchmarkServer -Context $Context -DraftMax $DraftMax -DisableHostVisibleVidmem $DisableHostVisibleVidmem -Label $Label
  try {
    for ($i=1; $i -le $Runs; $i++) {
      Invoke-CompletionBenchmark -Port $server["port"] -Context $Context -DraftMax $DraftMax -RepeatIndex $i -DisableHostVisibleVidmem $DisableHostVisibleVidmem -Label $Label -ServerStdoutFile $server["stdout_file"] -ServerStderrFile $server["stderr_file"] -ServerCommand $server["command"]
    }
  } finally {
    try { Stop-Process -Id $server["process"].Id -Force -ErrorAction SilentlyContinue } catch {}
  }
}

foreach ($ctx in $Contexts) {
  Invoke-ServerConfiguration -Context $ctx -DraftMax 0 -DisableHostVisibleVidmem:$false -Label 'baseline'
  Invoke-ServerConfiguration -Context $ctx -DraftMax 2 -DisableHostVisibleVidmem:$false -Label 'mtp'
  Invoke-ServerConfiguration -Context $ctx -DraftMax 3 -DisableHostVisibleVidmem:$false -Label 'mtp'
  # RX570/Polaris often has only 256MiB CPU-visible VRAM. This setting avoids the repeated-request
  # regression observed when checkpoint buffers migrate to GTT.
  Invoke-ServerConfiguration -Context $ctx -DraftMax 2 -DisableHostVisibleVidmem:$true -Label 'mtp_nohostvidmem'
}

$rows | Export-Csv -NoTypeInformation -Encoding UTF8 $csvPath
Write-Log "Wrote CSV: $csvPath"
Write-Log "Wrote machine metadata: $metaPath"
Write-Log "Raw server logs and response JSON files are in $OutDir. Report parsed values only together with these raw artifacts."
