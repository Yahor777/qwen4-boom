param(
    [string]$BuildDir = "$env:USERPROFILE\qwen4-boom-microbench-build",
    [string]$OutDir = '.\qwen4-boom-microbench-results',
    [int]$Iterations = 10,
    [switch]$Clean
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

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$srcDir = Join-Path $repoRoot 'experiments\phase11\working_model_rc1'
$shaderDir = Join-Path $srcDir 'vulkan'
if ($Clean -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }
New-Item -ItemType Directory -Force $BuildDir | Out-Null
New-Item -ItemType Directory -Force $OutDir | Out-Null

foreach ($tool in @('cmake', 'glslangValidator')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "Required tool not found in PATH: $tool" }
}

Invoke-Checked cmake @('-S', $srcDir, '-B', $BuildDir, '-DCMAKE_BUILD_TYPE=Release')
Invoke-Checked cmake @('--build', $BuildDir, '--config', 'Release', '--parallel', '6')

$benchCandidates = @(
    (Join-Path $BuildDir 'Release\vulkan_int4_bench.exe'),
    (Join-Path $BuildDir 'vulkan_int4_bench.exe')
)
$bench = $benchCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $bench) { throw "vulkan_int4_bench executable not found in $BuildDir" }

$spvDir = Join-Path $BuildDir 'spv'
New-Item -ItemType Directory -Force $spvDir | Out-Null
$shaders = @('int4_q4p20_tiled', 'int4_q4p20_wave64_subgroup', 'int4_q4_0_tiled')
foreach ($shader in $shaders) {
    Invoke-Checked glslangValidator @('-V', '--target-env', 'vulkan1.1', (Join-Path $shaderDir "$shader.comp"), '-o', (Join-Path $spvDir "$shader.spv"))
}

$csv = Join-Path $OutDir 'vulkan_int4_microbench.csv'
'mode,width,rows,cols,batch,iters,wall_first_ns,wall_median_ns,wall_p95_ns,gpu_first_ns,gpu_median_ns,gpu_p95_ns,logical_weight_bytes,resident_weight_bytes,maxabs,maxrel,validation,timestamp,device,driver_version,api_version,memory_heaps' | Set-Content -Encoding UTF8 $csv

$kernelJobs = @(
    @{Shader='int4_q4p20_tiled'; Mode='q4p20'; Label='q4p20-tiled'},
    @{Shader='int4_q4p20_wave64_subgroup'; Mode='q4p20'; Label='q4p20-wave64'},
    @{Shader='int4_q4_0_tiled'; Mode='q4_0'; Label='q4_0-tiled-control'}
)
foreach ($job in $kernelJobs) {
    foreach ($batch in @(1, 2, 4, 8)) {
        foreach ($shape in @(
            @{Rows=512; Cols=2048; Width=512; Name='up'},
            @{Rows=2048; Cols=512; Width=512; Name='down'}
        )) {
            $spv = Join-Path $spvDir "$($job.Shader).spv"
            $cmdArgs = @($job.Mode, $spv, "$($shape.Rows)", "$($shape.Cols)", "$batch", "$Iterations", "$($shape.Width)")
            $exitCode = 0
            try {
                $lines = @(& $bench @cmdArgs 2>&1 | ForEach-Object { "$_" })
                $exitCode = $LASTEXITCODE
            } catch {
                $lines = @($_ | Out-String)
                $exitCode = 1
            }
            if ($exitCode -ne 0) {
                $line = "$($job.Label)-$($shape.Name),$($shape.Width),$($shape.Rows),$($shape.Cols),$batch,$Iterations,0,0,0,0,0,0,0,0,0,0,BLOCKED,UNKNOWN,,0,0," + ($lines -join ' ')
                Add-Content -Encoding UTF8 $csv $line
            } else {
                foreach ($line in $lines) {
                    if ($line -match "^$($job.Mode),") { Add-Content -Encoding UTF8 $csv ($line -replace "^$($job.Mode),", "$($job.Label)-$($shape.Name),") }
                }
            }
        }
    }
}

Write-Output "MICROBENCH_WRITTEN $csv"
Write-Output 'Rows marked BLOCKED/UNKNOWN are not measurements. PASS rows are device-local Vulkan measurements on the machine where this script ran.'
