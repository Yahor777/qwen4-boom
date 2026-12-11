param(
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-kernel-compare-build",
    [string]$OutDir = '.\qwen4-boom-kernel-comparison',
    [int]$Iterations = 10,
    [int]$Batch = 4,
    [object]$ExpertReplicas = @(1),
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

$replicaList = @()
foreach ($replicaInput in @($ExpertReplicas)) {
    foreach ($piece in (("$replicaInput" -split '[,\s]+') | Where-Object { $_ -ne '' })) {
        $replicaValue = 0
        if (-not [int]::TryParse($piece, [ref]$replicaValue) -or $replicaValue -lt 1) {
            throw "Invalid ExpertReplicas value: $replicaInput"
        }
        $replicaList += $replicaValue
    }
}
if ($replicaList.Count -eq 0) { throw 'ExpertReplicas must contain at least one positive integer' }

function Invoke-Checked {
    param([string]$File, [string[]]$CommandArgs)
    & $File @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $File $($CommandArgs -join ' ')"
    }
}

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$srcDir = Join-Path $repoRoot 'experiments\phase11\working_model_rc1'
$oldShader = Join-Path $repoRoot 'experiments\phase9\execution_breakthrough\vulkan\int4_routed_matvec.comp'
if ($Clean -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }
New-Item -ItemType Directory -Force $BuildDir | Out-Null
New-Item -ItemType Directory -Force $OutDir | Out-Null

foreach ($tool in @('cmake', 'glslangValidator')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Required tool not found in PATH: $tool" }
}
Invoke-Checked cmake @('-S', $srcDir, '-B', $BuildDir, '-DCMAKE_BUILD_TYPE=Release')
Invoke-Checked cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', '6')
$benchCandidates = @((Join-Path $BuildDir 'Release\vulkan_int4_bench.exe'), (Join-Path $BuildDir 'vulkan_int4_bench.exe'))
$bench = $benchCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $bench) { throw "vulkan_int4_bench executable not found in $BuildDir" }

$spvDir = Join-Path $BuildDir 'spv'
New-Item -ItemType Directory -Force $spvDir | Out-Null
$jobs = @(
    @{Engine='phase9-naive-row-per-thread'; Shader='int4_routed_matvec'; Mode='q4_0'; Source=$oldShader},
    @{Engine='phase11-tiled'; Shader='int4_q4_0_tiled'; Mode='q4_0'; Source=(Join-Path $srcDir 'vulkan\int4_q4_0_tiled.comp')},
    @{Engine='phase11-tiled'; Shader='int4_q4p20_tiled'; Mode='q4p20'; Source=(Join-Path $srcDir 'vulkan\int4_q4p20_tiled.comp')},
    @{Engine='phase11-wave64'; Shader='int4_q4p20_wave64_subgroup'; Mode='q4p20'; Source=(Join-Path $srcDir 'vulkan\int4_q4p20_wave64_subgroup.comp')}
)
foreach ($job in $jobs) {
    Invoke-Checked glslangValidator @('-V', '--target-env', 'vulkan1.1', $job.Source, '-o', (Join-Path $spvDir "$($job.Shader).spv"))
}

$csv = Join-Path $OutDir 'KERNEL_COMPARISON.csv'
$rawHeader = 'mode,width,effective_rows,cols,batch,iters,wall_first_ns,wall_median_ns,wall_p95_ns,gpu_first_ns,gpu_median_ns,gpu_p95_ns,logical_weight_bytes,resident_weight_bytes,maxabs,maxrel,validation,timestamp,device,driver_version,api_version,memory_heaps'
"engine,shader,format,rows_per_matrix,expert_replicas,shape,$rawHeader,status,evidence" | Set-Content -Encoding UTF8 $csv

foreach ($job in $jobs) {
    foreach ($replicas in $replicaList) {
        foreach ($shape in @(
            @{RowsPerMatrix=512; Cols=2048; Name='up'},
            @{RowsPerMatrix=2048; Cols=512; Name='down'}
        )) {
            $effectiveRows = $shape.RowsPerMatrix * $replicas
            $spv = Join-Path $spvDir "$($job.Shader).spv"
            $cmdArgs = @($job.Mode, $spv, "$effectiveRows", "$($shape.Cols)", "$Batch", "$Iterations", '512')
            $exitCode = 0
            try {
                $lines = @(& $bench @cmdArgs 2>&1 | ForEach-Object { "$_" })
                $exitCode = $LASTEXITCODE
            } catch {
                $lines = @($_ | Out-String)
                $exitCode = 1
            }
            $prefix = "$($job.Engine),$($job.Shader).comp,$($job.Mode),$($shape.RowsPerMatrix),$replicas,$($shape.Name),"
            $resultLines = @($lines | Where-Object { $_ -match "^$($job.Mode)," })
            if ($resultLines.Count -gt 0) {
                foreach ($line in $resultLines) {
                    if ($line -match ',FAIL,') {
                        Add-Content -Encoding UTF8 $csv ($prefix + $line + ",FAIL_NUMERICAL_VALIDATION,matched host format shape batch working set")
                    } else {
                        Add-Content -Encoding UTF8 $csv ($prefix + $line + ",MEASURED_LOCAL_DEVICE,matched host format shape batch working set")
                    }
                }
            } elseif ($exitCode -ne 0) {
                $evidence = (($lines -join ' ') -replace '[\r\n]+', ' ') -replace ',', ';'
                Add-Content -Encoding UTF8 $csv ($prefix + "$($job.Mode),512,$effectiveRows,$($shape.Cols),$Batch,$Iterations,0,0,0,0,0,0,0,0,0,0,BLOCKED,UNKNOWN,,0,0,,BLOCKED," + $evidence)
            }
        }
    }
}

Write-Output "KERNEL_COMPARISON_WRITTEN $csv"
Write-Output 'The old Phase9 row-per-thread q4_0 shader and Phase11 tiled q4_0 shader use the same host, input distribution, format, shapes, batch and working set. q4p20 rows are a separate experimental-layout comparison.'
Write-Output 'For replication sensitivity use: -ExpertReplicas 1,64'
