param([string]$BuildDir = "$env:USERPROFILE\qwen4-boom-llama.cpp-build")
function Resolve-QuantizeExe {
    $exe = if ($IsWindows -or $env:OS -eq 'Windows_NT') { 'llama-quantize.exe' } else { 'llama-quantize' }
    $candidates = @(
        (Join-Path $BuildDir "bin/Release/$exe"),
        (Join-Path $BuildDir "bin/$exe"),
        (Join-Path $BuildDir "Release/$exe"),
        (Join-Path $BuildDir $exe)
    )
    $found = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $found) { throw 'llama-quantize not found; run .\build.ps1 first or pass -LlamaQuantize' }
    return $found
}
$r = Resolve-QuantizeExe
"count=$(@($r).Count)"
$i=0; foreach($x in @($r)){"out$i type=$($x.GetType().FullName) val=[$x]";$i++}
