# Phase 6 local RX570/Vulkan benchmark harness.
# Measures; it does not infer results. Large model downloads require -AllowModelDownload.
#Requires -Version 5.1
[CmdletBinding()]
param(
  [string]$ModelRoot = 'D:\models\qwen4',
  [string]$LlamaCppRoot = (Join-Path $PSScriptRoot 'llama.cpp'),
  [string]$LlamaCppRevision = '279ba5e94eafd82b0ef120dcfae8ba09af4ddc12',
  [string]$ModelRevision = '3260a77d6f04ad2a5b227b1915b6a1d148140fad',
  [ValidateSet('UD-IQ1_S','UD-IQ2_XXS')]
  [string]$Quant = 'UD-IQ1_S',
  [string]$OutDir = (Join-Path $PSScriptRoot 'benchmark-results'),
  [string]$VulkanDevicePattern = 'RX 570|RX570|Polaris|gfx803',
  [int[]]$FillContexts = @(8192,131072),
  [int]$GenTokens = 128,
  [int]$ColdRuns = 1,
  [int]$WarmRuns = 2,
  [int]$NCpuMoe = 40,
  [int]$Threads = 6,
  [int]$ServerStartTimeoutSec = 900,
  [switch]$BuildLlamaCpp,
  [switch]$AllowModelDownload,
  [switch]$IncludeVision,
  [switch]$DisableHostVisibleVidmem
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$runId = Get-Date -Format 'yyyyMMdd-HHmmss'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$logPath = Join-Path $OutDir "phase6_benchmark_$runId.log"
$csvPath = Join-Path $OutDir "phase6_benchmark_$runId.csv"
$metaPath = Join-Path $OutDir "phase6_machine_$runId.json"
$rows = New-Object System.Collections.Generic.List[object]

function Write-Log([string]$Message) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'),$Message
  Write-Host $line
  Add-Content -Path $logPath -Value $line
}

function Get-ObjectPropertyValue([object]$Object, [string]$Name) {
  if ($null -eq $Object) { return $null }
  $property = $Object.PSObject.Properties[$Name]
  if ($null -eq $property) { return $null }
  return $property.Value
}

function ConvertTo-WindowsCommandLineArgument([string]$Argument) {
  if ($Argument -notmatch '[\s"]') { return $Argument }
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

$modelCatalog = @{
  'UD-IQ1_S' = @(
    @{ Path='UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'; Size=9752076384L; Sha256='4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee' },
    @{ Path='UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf'; Size=11520258240L; Sha256='419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' }
  )
  'UD-IQ2_XXS' = @(
    @{ Path='UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'; Size=11876524128L; Sha256='a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b' },
    @{ Path='UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf'; Size=11520258240L; Sha256='419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4' }
  )
}
$visionFile = @{ Path='mmproj-BF16.gguf'; Size=902822144L; Sha256='db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e' }

function Get-Sha256([string]$Path) {
  return (Get-FileHash -Algorithm SHA256 -Path $Path).Hash.ToLowerInvariant()
}

function Ensure-ModelFile([hashtable]$Spec) {
  $path = Join-Path $ModelRoot $Spec.Path
  $needDownload = $false
  if (Test-Path $path) {
    $actualSize = (Get-Item $path).Length
    if ($actualSize -ne $Spec.Size) {
      Write-Log "size mismatch for ${path}: got $actualSize expected $($Spec.Size)"
      $needDownload = $true
    }
  } else {
    $needDownload = $true
  }
  if ($needDownload) {
    if (-not $AllowModelDownload) {
      throw "required GGUF shard missing/incomplete: $path. Re-run with -AllowModelDownload or download revision $ModelRevision manually. No automatic large download was performed."
    }
    $parent = Split-Path -Parent $path
    New-Item -ItemType Directory -Force $parent | Out-Null
    $urlPath = [uri]::EscapeUriString($Spec.Path)
    $url = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$ModelRevision/$urlPath"
    Write-Log "downloading pinned shard $url"
    Invoke-WebRequest -Uri $url -OutFile $path -UseBasicParsing
  }
  if ((Get-Item $path).Length -ne $Spec.Size) { throw "size verification failed for $path" }
  Write-Log "hashing $path"
  $hash = Get-Sha256 $path
  if ($hash -ne $Spec.Sha256) { throw "SHA256 verification failed for ${path}: got $hash expected $($Spec.Sha256)" }
  return $path
}

function Ensure-AllModelFiles {
  $paths = @()
  foreach ($spec in $modelCatalog[$Quant]) { $paths += Ensure-ModelFile $spec }
  if ($IncludeVision) { $paths += Ensure-ModelFile $visionFile }
  return $paths
}

function Ensure-LlamaCpp {
  if (-not $BuildLlamaCpp) { return }
  if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'git not found' }
  if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { throw 'cmake not found' }
  if (-not (Test-Path (Join-Path $LlamaCppRoot '.git'))) {
    $parent = Split-Path -Parent $LlamaCppRoot
    New-Item -ItemType Directory -Force $parent | Out-Null
    git clone https://github.com/ggml-org/llama.cpp $LlamaCppRoot
  }
  git -C $LlamaCppRoot fetch origin $LlamaCppRevision
  $head = (git -C $LlamaCppRoot rev-parse HEAD).Trim()
  if ($head -ne $LlamaCppRevision) {
    Write-Log "checking out pinned llama.cpp revision $LlamaCppRevision"
    git -C $LlamaCppRoot checkout --detach $LlamaCppRevision
  }
  $buildDir = Join-Path $LlamaCppRoot 'build-vulkan'
  cmake -S $LlamaCppRoot -B $buildDir -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build $buildDir --config Release --parallel
}

function Resolve-LlamaServer {
  $builtCandidates = @(
    (Join-Path $LlamaCppRoot 'build-vulkan\bin\Release\llama-server.exe'),
    (Join-Path $LlamaCppRoot 'build-vulkan\bin\llama-server.exe'),
    (Join-Path $LlamaCppRoot 'build-vulkan\Release\llama-server.exe'),
    (Join-Path $LlamaCppRoot 'build-vulkan\llama-server.exe')
  )
  if ($BuildLlamaCpp) {
    foreach ($candidate in $builtCandidates) { if (Test-Path $candidate) { return (Resolve-Path $candidate).Path } }
    throw "llama-server.exe not found in pinned Vulkan build tree under $LlamaCppRoot"
  }
  foreach ($candidate in $builtCandidates) { if (Test-Path $candidate) { return (Resolve-Path $candidate).Path } }
  $cmd = Get-Command llama-server.exe,llama-server -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($null -ne $cmd) { return $cmd.Source }
  throw 'llama-server not found. Use -BuildLlamaCpp or provide a Vulkan build in the pinned tree.'
}

function Get-ProcessPeakRamMB([int]$ProcessId) {
  try { return [Math]::Round((Get-Process -Id $ProcessId -ErrorAction Stop).PeakWorkingSet64 / 1MB,3) } catch { return $null }
}

function Get-ProcessGpuDedicatedMB([int]$ProcessId) {
  try {
    $samples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
    $matches = @($samples | Where-Object { $_.InstanceName -match ('pid_' + $ProcessId + '(_|$)') -or $_.InstanceName -match ('(^|_)' + $ProcessId + '(_|$)') })
    if ($matches.Count -eq 0) { return $null }
    return [Math]::Round((($matches | Measure-Object -Property CookedValue -Sum).Sum) / 1MB,3)
  } catch { return $null }
}

function Assert-VulkanBackend([string[]]$LogFiles) {
  $patterns = 'ggml_vulkan|Vulkan|vulkan'
  $foundBackend = $false
  $foundDevice = $false
  foreach ($file in $LogFiles) {
    if (-not (Test-Path $file)) { continue }
    if (Select-String -Path $file -Pattern $patterns -Quiet) { $foundBackend = $true }
    if (Select-String -Path $file -Pattern $VulkanDevicePattern -Quiet) { $foundDevice = $true }
  }
  if (-not $foundBackend) { throw "Vulkan backend was not confirmed in server logs: $LogFiles" }
  if (-not $foundDevice) { throw "expected Vulkan device pattern '$VulkanDevicePattern' was not confirmed in server logs" }
}

function Start-BenchmarkServer {
  param(
    [string]$ServerExe,
    [string]$ModelPath,
    [int]$AllocatedContext,
    [int]$DraftMax,
    [string]$Label
  )
  $port = Get-FreeTcpPort
  $argsList = @(
    '-m', $ModelPath,
    '--host', '127.0.0.1',
    '--port', "$port",
    '--load-mode', 'mmap',
    '--lazy-mode', 'on',
    '-ngl', '99',
    '--n-cpu-moe', "$NCpuMoe",
    '--threads', "$Threads",
    '-c', "$AllocatedContext",
    '--cache-type-k', 'f16',
    '--cache-type-v', 'f16',
    '--reasoning', 'off',
    '--no-warmup',
    '--metrics',
    '--no-webui'
  )
  if ($DraftMax -gt 0) {
    $argsList += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftMax", '--spec-draft-sampling', 'greedy')
  }
  $stdout = Join-Path $OutDir ("{0}_alloc{1}_draft{2}_stdout_{3}.log" -f $Label,$AllocatedContext,$DraftMax,$runId)
  $stderr = Join-Path $OutDir ("{0}_alloc{1}_draft{2}_stderr_{3}.log" -f $Label,$AllocatedContext,$DraftMax,$runId)
  $argLine = ($argsList | ForEach-Object { ConvertTo-WindowsCommandLineArgument $_ }) -join ' '
  $oldEnv = $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM
  if ($DisableHostVisibleVidmem) { $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM='1' } else { Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM -ErrorAction SilentlyContinue }
  $process = Start-Process -FilePath $ServerExe -ArgumentList $argLine -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru -NoNewWindow
  if ($null -eq $oldEnv) { Remove-Item Env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM -ErrorAction SilentlyContinue } else { $env:GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=$oldEnv }

  $deadline = (Get-Date).AddSeconds($ServerStartTimeoutSec)
  $ready = $false
  while ((Get-Date) -lt $deadline) {
    if ($process.HasExited) { throw "llama-server exited during startup code $($process.ExitCode); see $stdout and $stderr" }
    try {
      Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -Method Get -TimeoutSec 5 | Out-Null
      $ready = $true
      break
    } catch { Start-Sleep -Seconds 2 }
  }
  if (-not $ready) {
    try { Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue } catch {}
    throw "llama-server did not become ready; see $stdout and $stderr"
  }
  try {
    Assert-VulkanBackend @($stdout,$stderr)
  } catch {
    try { Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue } catch {}
    throw
  }
  return [ordered]@{ process=$process; port=$port; stdout=$stdout; stderr=$stderr; command=$argLine }
}

function Get-BaseTokens([int]$Port) {
  $unit = 'Hardware aware exact decoding benchmark. Measure filled context, cache behavior, prefill, decode, and speculative acceptance. '
  $body = @{ content=($unit * 32); add_special=$false; parse_special=$true } | ConvertTo-Json -Compress
  $response = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/tokenize" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 60
  $tokens = Get-ObjectPropertyValue $response 'tokens'
  if ($null -eq $tokens -or $tokens.Count -lt 8) { throw 'tokenize endpoint returned too few tokens' }
  return @($tokens)
}

function New-FilledPrompt([int[]]$BaseTokens, [int]$Count, [int]$Variant) {
  $out = New-Object 'System.Collections.Generic.List[int]' $Count
  for ($i=0; $i -lt $Count; $i++) {
    if ($Variant -gt 0 -and $i -lt 32) {
      $out.Add(1000 + (($Variant * 37 + $i * 11) % 20000))
    } else {
      $out.Add($BaseTokens[$i % $BaseTokens.Count])
    }
  }
  return $out.ToArray()
}

function Invoke-Completion {
  param(
    [int]$Port,
    [int[]]$PromptTokens,
    [int]$DraftMax,
    [int]$FillContext,
    [string]$CacheMode,
    [int]$RepeatIndex,
    [int]$ColdIndex,
    [string]$Label,
    [int]$ProcessId,
    [string]$ServerStdout,
    [string]$ServerStderr
  )
  $body = [ordered]@{
    prompt = $PromptTokens
    n_predict = $GenTokens
    temperature = 0.0
    top_k = 1
    ignore_eos = $true
    stream = $false
    cache_prompt = $true
    timings_per_token = $false
    return_tokens = $true
  } | ConvertTo-Json -Compress
  $responseFile = Join-Path $OutDir ("{0}_{1}_ctx{2}_draft{3}_cold{4}_run{5}_response_{6}.json" -f $Label,$CacheMode,$FillContext,$DraftMax,$ColdIndex,$RepeatIndex,$runId)
  $watch = [System.Diagnostics.Stopwatch]::StartNew()
  $response = $null
  $errorText = ''
  try {
    $response = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec ([Math]::Max(600,$GenTokens*20))
  } catch {
    $errorText = $_.Exception.Message
  }
  $watch.Stop()
  if ($null -ne $response) { $response | ConvertTo-Json -Depth 12 | Set-Content -Encoding UTF8 $responseFile } else { [ordered]@{error=$errorText} | ConvertTo-Json | Set-Content -Encoding UTF8 $responseFile }

  $timings = Get-ObjectPropertyValue $response 'timings'
  $promptTps = $null; $decodeTps = $null; $predictedN = $null; $promptN = $null; $predictedMs = $null; $draftN = $null; $draftAccepted = $null
  if ($null -ne $timings) {
    $v = Get-ObjectPropertyValue $timings 'prompt_per_second'; if ($null -ne $v) { $promptTps = [double]$v }
    $v = Get-ObjectPropertyValue $timings 'predicted_per_second'; if ($null -ne $v) { $decodeTps = [double]$v }
    $v = Get-ObjectPropertyValue $timings 'predicted_n'; if ($null -ne $v) { $predictedN = [double]$v }
    $v = Get-ObjectPropertyValue $timings 'prompt_n'; if ($null -ne $v) { $promptN = [double]$v }
    $v = Get-ObjectPropertyValue $timings 'predicted_ms'; if ($null -ne $v) { $predictedMs = [double]$v }
    $v = Get-ObjectPropertyValue $timings 'draft_n'; if ($null -ne $v) { $draftN = [double]$v }
    $v = Get-ObjectPropertyValue $timings 'draft_n_accepted'; if ($null -ne $v) { $draftAccepted = [double]$v }
  }
  $acceptedTps = $null
  if ($null -ne $predictedN -and $null -ne $predictedMs -and [double]$predictedMs -gt 0) { $acceptedTps = [double]$predictedN * 1000.0 / [double]$predictedMs }
  $acceptanceRatio = $null
  if ($null -ne $draftN -and [double]$draftN -gt 0 -and $null -ne $draftAccepted) { $acceptanceRatio = [double]$draftAccepted / [double]$draftN }

  $row = [ordered]@{
    label=$Label; cache_mode=$CacheMode; repeat_index=$RepeatIndex; error=$errorText
    fill_context_tokens=$FillContext; prompt_tokens_actual=$promptN; allocated_context_tokens=($FillContext+$GenTokens+32)
    draft_max=$DraftMax; wall_seconds=[Math]::Round($watch.Elapsed.TotalSeconds,3)
    prompt_tokens_per_second=$promptTps; decode_tokens_per_second=$decodeTps; accepted_tokens_per_second=$acceptedTps
    predicted_tokens=$predictedN; draft_n=$draftN; draft_n_accepted=$draftAccepted; draft_acceptance_ratio=$acceptanceRatio
    process_peak_ram_mb=(Get-ProcessPeakRamMB $ProcessId); process_gpu_dedicated_mb=(Get-ProcessGpuDedicatedMB $ProcessId)
    response_file=$responseFile; server_stdout_file=$ServerStdout; server_stderr_file=$ServerStderr
  }
  $rows.Add([pscustomobject]$row)
  Write-Log "$Label $CacheMode ctx=$FillContext draft=$DraftMax decode_tps=$decodeTps accepted_tps=$acceptedTps prompt_tps=$promptTps error=$errorText"
  return $response
}

function Compare-TokenOutputs($BaselineResponse, $MtpResponse) {
  $a = Get-ObjectPropertyValue $BaselineResponse 'tokens'
  $b = Get-ObjectPropertyValue $MtpResponse 'tokens'
  if ($null -ne $a -and -not ($a -is [System.Array])) { $a = @($a) }
  if ($null -ne $b -and -not ($b -is [System.Array])) { $b = @($b) }
  if ($null -eq $a -or $null -eq $b) {
    $ca = [string](Get-ObjectPropertyValue $BaselineResponse 'content')
    $cb = [string](Get-ObjectPropertyValue $MtpResponse 'content')
    return [ordered]@{ comparison='content'; exact_match=($ca -ceq $cb); baseline_length=$ca.Length; mtp_length=$cb.Length }
  }
  $n = [Math]::Min($a.Count,$b.Count)
  $divergence = -1
  for ($i=0; $i -lt $n; $i++) { if ($a[$i] -ne $b[$i]) { $divergence=$i; break } }
  return [ordered]@{ comparison='token_ids'; exact_match=($divergence -lt 0 -and $a.Count -eq $b.Count); first_divergence=$divergence; baseline_length=$a.Count; mtp_length=$b.Count }
}

Write-Log 'Phase 6 local benchmark starting; no cloud measurement is implied'
Ensure-LlamaCpp
$modelPaths = Ensure-AllModelFiles
$serverExe = Resolve-LlamaServer
Write-Log "llama-server: $serverExe"

$machine = [ordered]@{
  timestamp=(Get-Date).ToString('o'); quant=$Quant; model_revision=$ModelRevision; llama_cpp_revision=$LlamaCppRevision
  model_files=$modelPaths; include_vision=$IncludeVision
  cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)
  physical_cores=(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
  ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
  gpus=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM)
  llama_cpp_revision_actual=$null
}
try { $machine['llama_cpp_revision_actual'] = (git -C $LlamaCppRoot rev-parse HEAD).Trim() } catch {}
$machine | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 $metaPath

$baselineCorrectness = @{}
foreach ($fill in $FillContexts) {
  foreach ($draft in @(0,2)) {
    $label = if ($draft -eq 0) { 'baseline' } else { 'mtp2' }
    $allocated = $fill + $GenTokens + 32
    $server = Start-BenchmarkServer -ServerExe $serverExe -ModelPath $modelPaths[0] -AllocatedContext $allocated -DraftMax $draft -Label $label
    $serverProcess = $server['process']
    try {
      $serverPort = [int]$server['port']
      $baseTokens = Get-BaseTokens $serverPort
      for ($cold=1; $cold -le $ColdRuns; $cold++) {
        $prompt = New-FilledPrompt $baseTokens $fill $cold
        Invoke-Completion -Port $serverPort -PromptTokens $prompt -DraftMax $draft -FillContext $fill -CacheMode 'cold' -RepeatIndex $cold -ColdIndex $cold -Label $label -ProcessId $serverProcess.Id -ServerStdout $server['stdout'] -ServerStderr $server['stderr'] | Out-Null
        for ($warm=1; $warm -le $WarmRuns; $warm++) {
          $response = Invoke-Completion -Port $serverPort -PromptTokens $prompt -DraftMax $draft -FillContext $fill -CacheMode 'warm' -RepeatIndex $warm -ColdIndex $cold -Label $label -ProcessId $serverProcess.Id -ServerStdout $server['stdout'] -ServerStderr $server['stderr']
          if ($cold -eq 1 -and $warm -eq 1) {
            $key = "$fill-$label"
            $baselineCorrectness[$key] = $response
          }
        }
      }
    } finally {
      if ($null -ne $serverProcess) { try { Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue } catch {} }
    }
  }
  $b = $baselineCorrectness["$fill-baseline"]
  $m = $baselineCorrectness["$fill-mtp2"]
  if ($null -ne $b -and $null -ne $m) {
    $cmp = Compare-TokenOutputs $b $m
    $cmp['fill_context_tokens'] = $fill
    $cmpFile = Join-Path $OutDir ("mtp_correctness_ctx{0}_{1}.json" -f $fill,$runId)
    $cmp | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $cmpFile
    Write-Log "MTP correctness ctx=$fill exact_match=$($cmp['exact_match']) first_divergence=$($cmp['first_divergence']) file=$cmpFile"
  }
}

$rows | Export-Csv -NoTypeInformation -Encoding UTF8 $csvPath
Write-Log "Wrote CSV: $csvPath"
Write-Log "Wrote machine metadata: $metaPath"
Write-Log 'Raw server logs, response JSON, correctness JSON and machine metadata must accompany any reported number.'
