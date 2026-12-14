param(
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-kernel-phase13-build",
    [string]$OutDir = '.\qwen4-boom-kernel-phase13',
    [int]$Iterations = 100,
    [object]$BatchList = @(4),
    [object]$UniqueExperts = @(1,4,8,16,32,64),
    [int]$ExpertCount = 256,
    [string]$Routing = 'random',
    [bool]$IncludeContiguous = $true,
    [bool]$IncludeRouted = $true,
    [bool]$IncludeOrderedControl = $true,
    [switch]$SweepBatches,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

function ConvertTo-PositiveIntList {
    param([object]$Value, [string]$Name)
    $out = @()
    foreach ($item in @($Value)) {
        foreach ($piece in (("$item" -split '[,\s]+') | Where-Object { $_ -ne '' })) {
            $parsed = 0
            if (-not [int]::TryParse($piece, [ref]$parsed) -or $parsed -lt 1) {
                throw "Invalid ${Name}: $item"
            }
            $out += $parsed
        }
    }
    if ($out.Count -eq 0) { throw "$Name must contain at least one positive integer" }
    return $out
}

function Invoke-Checked {
    param([string]$File, [string[]]$CommandArgs)
    & $File @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' ')"
    }
}

function Write-BlockedRow {
    param(
        [string]$CsvPath,
        [hashtable]$Job,
        [hashtable]$Shape,
        [int]$Replicas,
        [int]$Batch,
        [int]$Iterations,
        [string]$RoutingMode,
        [int]$ExpertCount,
        [string]$Status,
        [string]$Evidence
    )
    $effectiveRows = $Shape.RowsPerMatrix * $Replicas
    $raw = @(
        $Job.Mode, "$($Shape.RowsPerMatrix)", "$effectiveRows", "$($Shape.Cols)", "$Batch", "$Iterations",
        '0','0','0','0','0','0','0','0','0','0','BLOCKED','UNKNOWN','','0','0',''
    )
    $prefix = @($Job.Engine, $Job.Shader, $Job.Format, "$($Shape.RowsPerMatrix)", "$Replicas", $Shape.Name, $RoutingMode, "$ExpertCount")
    $flatEvidence = (($Evidence -replace '[\r\n]+', ' ') -replace ',', ';')
    Add-Content -Encoding UTF8 $CsvPath ((@($prefix) + @($raw) + @($Status, $flatEvidence)) -join ',')
}

$batchValues = ConvertTo-PositiveIntList -Value $BatchList -Name 'BatchList'
$uniqueValues = ConvertTo-PositiveIntList -Value $UniqueExperts -Name 'UniqueExperts'
if ($SweepBatches) { $batchValues = @(1,2,4,8) }
if ($Routing -notin @('random','ordered','both')) { throw 'Routing must be random, ordered or both' }
if ($ExpertCount -lt 1) { throw 'ExpertCount must be positive' }

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$srcDir = Join-Path $repoRoot 'experiments\phase11\working_model_rc1'
$phase9ShaderDir = Join-Path $repoRoot 'experiments\phase9\execution_breakthrough\vulkan'
if ($Clean -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }
New-Item -ItemType Directory -Force $BuildDir | Out-Null
New-Item -ItemType Directory -Force $OutDir | Out-Null

foreach ($tool in @('cmake', 'glslangValidator')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Required tool not found in PATH: $tool" }
}
Invoke-Checked cmake @('-S', $srcDir, '-B', $BuildDir, '-DCMAKE_BUILD_TYPE=Release')
Invoke-Checked cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', '6')
$benchCandidates = @((Join-Path $BuildDir 'Release\vulkan_int4_bench.exe'), (Join-Path $BuildDir 'vulkan_int4_bench.exe'), (Join-Path $BuildDir 'vulkan_int4_bench'))
$bench = $benchCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $bench) { throw "vulkan_int4_bench executable not found in $BuildDir" }

$spvDir = Join-Path $BuildDir 'spv'
New-Item -ItemType Directory -Force $spvDir | Out-Null
$jobs = @(
    @{Engine='phase9-naive-contiguous'; Shader='int4_routed_matvec'; Mode='q4_0'; Format='q4_0'; Source=(Join-Path $phase9ShaderDir 'int4_routed_matvec.comp'); Routed=$false},
    @{Engine='phase9-naive-routed'; Shader='int4_routed_indexed_matvec'; Mode='q4_0r'; Format='q4_0'; Source=(Join-Path $phase9ShaderDir 'int4_routed_indexed_matvec.comp'); Routed=$true},
    @{Engine='phase11-tiled-contiguous'; Shader='int4_q4_0_tiled'; Mode='q4_0'; Format='q4_0'; Source=(Join-Path $srcDir 'vulkan\int4_q4_0_tiled.comp'); Routed=$false},
    @{Engine='phase11-tiled-routed'; Shader='int4_q4_0_routed_tiled'; Mode='q4_0r'; Format='q4_0'; Source=(Join-Path $srcDir 'vulkan\int4_q4_0_routed_tiled.comp'); Routed=$true},
    @{Engine='phase11-q4p20-tiled-contiguous'; Shader='int4_q4p20_tiled'; Mode='q4p20'; Format='q4p20'; Source=(Join-Path $srcDir 'vulkan\int4_q4p20_tiled.comp'); Routed=$false},
    @{Engine='phase11-q4p20-tiled-routed'; Shader='int4_q4p20_routed_tiled'; Mode='q4p20r'; Format='q4p20'; Source=(Join-Path $srcDir 'vulkan\int4_q4p20_routed_tiled.comp'); Routed=$true},
    @{Engine='phase11-q4p20-wave64-contiguous'; Shader='int4_q4p20_wave64_subgroup'; Mode='q4p20'; Format='q4p20'; Source=(Join-Path $srcDir 'vulkan\int4_q4p20_wave64_subgroup.comp'); Routed=$false}
)
foreach ($job in $jobs) {
    Invoke-Checked glslangValidator @('-V', '--target-env', 'vulkan1.1', $job.Source, '-o', (Join-Path $spvDir "$($job.Shader).spv"))
}

$csv = Join-Path $OutDir 'KERNEL_COMPARISON.csv'
$rawHeader = 'mode,width,effective_rows,cols,batch,iters,wall_first_ns,wall_median_ns,wall_p95_ns,gpu_first_ns,gpu_median_ns,gpu_p95_ns,logical_weight_bytes,resident_weight_bytes,maxabs,maxrel,validation,timestamp,device,driver_version,api_version,memory_heaps'
"engine,shader,format,rows_per_matrix,expert_replicas,shape,routing,expert_count,$rawHeader,status,evidence" | Set-Content -Encoding UTF8 $csv

$shapes = @(
    @{RowsPerMatrix=512; Cols=2048; Name='up'},
    @{RowsPerMatrix=2048; Cols=512; Name='down'}
)
$routingModes = @($Routing)
if ($Routing -eq 'both' -or ($Routing -eq 'random' -and $IncludeOrderedControl)) { $routingModes = @('random','ordered') }

foreach ($job in $jobs) {
    if ($job.Routed -and -not $IncludeRouted) { continue }
    if ((-not $job.Routed) -and -not $IncludeContiguous) { continue }
    foreach ($replicas in $uniqueValues) {
        if ($replicas -gt $ExpertCount -and $job.Routed) { throw "UniqueExperts value $replicas exceeds ExpertCount $ExpertCount" }
        foreach ($batch in $batchValues) {
            foreach ($shape in $shapes) {
                foreach ($routingMode in $routingModes) {
                    if (-not $job.Routed -and $routingMode -eq 'ordered') { continue }
                    if (-not $job.Routed -and $routingMode -eq 'random') { $effectiveRouting = 'contiguous-selected' } else { $effectiveRouting = $routingMode }
                    $effectiveRows = $shape.RowsPerMatrix * $replicas
                    $expertCountField = if ($job.Routed) { $ExpertCount } else { $replicas }
                    $spv = Join-Path $spvDir "$($job.Shader).spv"
                    $cmdArgs = @($job.Mode, $spv, "$effectiveRows", "$($shape.Cols)", "$batch", "$Iterations", "$($shape.RowsPerMatrix)")
                    if ($job.Routed) {
                        $orderedFlag = if ($routingMode -eq 'ordered') { '1' } else { '0' }
                        $cmdArgs += @("$ExpertCount", $orderedFlag)
                    }
                    $exitCode = 0
                    try {
                        $lines = @(& $bench @cmdArgs 2>&1 | ForEach-Object { "$_" })
                        $exitCode = $LASTEXITCODE
                    } catch {
                        $lines = @($_ | Out-String)
                        $exitCode = 1
                    }
                    $prefix = "$($job.Engine),$($job.Shader).comp,$($job.Format),$($shape.RowsPerMatrix),$replicas,$($shape.Name),$effectiveRouting,$expertCountField,"
                    $resultLines = @($lines | Where-Object { $_ -match "^$($job.Mode)," })
                    if ($resultLines.Count -gt 0) {
                        foreach ($line in $resultLines) {
                            if ($line -match ',FAIL,') {
                                Add-Content -Encoding UTF8 $csv ($prefix + $line + ",FAIL_NUMERICAL_VALIDATION,matched format shape batch unique-expert working set")
                            } else {
                                Add-Content -Encoding UTF8 $csv ($prefix + $line + ",MEASURED_LOCAL_DEVICE,matched format shape batch unique-expert working set")
                            }
                        }
                    } elseif ($exitCode -ne 0) {
                        Write-BlockedRow -CsvPath $csv -Job $job -Shape $shape -Replicas $replicas -Batch $batch -Iterations $Iterations -RoutingMode $effectiveRouting -ExpertCount $expertCountField -Status 'BLOCKED' -Evidence ($lines -join ' ')
                    }
                }
            }
        }
    }
}

# Explicitly visible unimplemented comparisons; these rows are not measurements.
$missingShape = @{RowsPerMatrix=512; Cols=2048; Name='gate_up_swiglu_fused'}
$missingJob = @{Engine='unimplemented-fused-expert-chain'; Shader='none'; Mode='fused'; Format='q4_0/q4p20'}
Write-BlockedRow -CsvPath $csv -Job $missingJob -Shape $missingShape -Replicas 1 -Batch ($batchValues[0]) -Iterations $Iterations -RoutingMode 'n/a' -ExpertCount $ExpertCount -Status 'BLOCKED_NOT_IMPLEMENTED' -Evidence 'fused gate+up+SwiGLU+down+router-weighted reduction kernel not implemented in this harness'
$missingUpstream = @{Engine='upstream-llama-vulkan'; Shader='ggml-vulkan'; Mode='gguf-native'; Format='gguf-native'}
Write-BlockedRow -CsvPath $csv -Job $missingUpstream -Shape $shapes[0] -Replicas 1 -Batch ($batchValues[0]) -Iterations $Iterations -RoutingMode 'n/a' -ExpertCount $ExpertCount -Status 'BLOCKED_NOT_IMPLEMENTED' -Evidence 'upstream GGML/Vulkan matched-shape benchmark bridge not implemented; do not extrapolate custom-kernel results'

Write-Output "KERNEL_COMPARISON_WRITTEN $csv"
Write-Output 'Routed modes allocate the full ExpertCount weight tensor and probe deterministic random/ordered expert IDs; contiguous modes allocate only selected expert slices.'
Write-Output 'q4p20 is a separate 20-byte-block format (+11.1% payload vs q4_0); compare total bytes/read and model quality, not kernel milliseconds alone.'
Write-Output 'Use -SweepBatches for batch1/2/4/8 and -Routing both for random plus ordered controls.'
