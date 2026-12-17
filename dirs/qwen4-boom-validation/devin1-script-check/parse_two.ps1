$failed = $false
foreach ($name in @('benchmark.ps1','bench_parallel.ps1')) {
    $path = 'E:\qwen4-boom-validation\devin1-script-check\extracted\' + $name
    $tokens = $null; $errors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)
    if ($errors.Count -eq 0) { Write-Output "PS_SYNTAX_OK $name" } else { $failed = $true; $errors | ForEach-Object { Write-Output "PS_SYNTAX_ERROR $name $($_.Message)" } }
}
if ($failed) { exit 1 }
