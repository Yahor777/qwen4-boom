$ErrorActionPreference = 'Stop'
$root = 'E:\qwen4-boom-validation\devin1-script-check\extracted'
if (Test-Path $root) { Remove-Item -Recurse -Force $root }
Expand-Archive -Force 'E:\qwen4-boom-validation\devin1-script-check\q4scripts.zip' $root
$files = @('build.ps1','benchmark.ps1','bench_parallel.ps1','smoke.ps1','start.ps1','download.ps1')
$failed = $false
foreach ($name in $files) {
    $path = Join-Path $root $name
    $tokens = $null
    $errors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)
    if ($errors.Count -eq 0) {
        Write-Output "PS_SYNTAX_OK $name"
    } else {
        $failed = $true
        foreach ($e in $errors) { Write-Output "PS_SYNTAX_ERROR $name $($e.Extent.StartLineNumber):$($e.Extent.StartColumnNumber) $($e.Message)" }
    }
}
$py = python -m py_compile (Join-Path $root 'runtime/boom_final/tools/windows_resource_guard.py') 2>&1
if ($LASTEXITCODE -eq 0) { Write-Output 'PY_COMPILE_OK windows_resource_guard.py' } else { $failed = $true; Write-Output "PY_COMPILE_ERROR $py" }
if ($failed) { exit 1 }
