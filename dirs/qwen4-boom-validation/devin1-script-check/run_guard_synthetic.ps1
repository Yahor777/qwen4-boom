$ErrorActionPreference = 'Continue'
$root = 'E:\qwen4-boom-validation\devin1-script-check'
$guard = Join-Path $root 'extracted\runtime\boom_final\tools\windows_resource_guard.py'
$child = Join-Path $root 'memchild.py'
$out = Join-Path $root 'guard-output'
New-Item -ItemType Directory -Force $out | Out-Null

Write-Output 'RUN job128'
python $guard --output-dir $out --label job128 --estimated-rss-bytes 67108864 --max-private-bytes 134217728 --sample-ms 50 --use-windows-job -- python $child 256
Write-Output "job128 guard_rc=$LASTEXITCODE"

Write-Output 'RUN control512'
python $guard --output-dir $out --label control512 --estimated-rss-bytes 134217728 --max-private-bytes 536870912 --sample-ms 50 --use-windows-job -- python $child 192
Write-Output "control512 guard_rc=$LASTEXITCODE"

Write-Output 'RUN poll128'
python $guard --output-dir $out --label poll128 --estimated-rss-bytes 67108864 --max-rss-bytes 134217728 --sample-ms 50 -- python $child 256
Write-Output "poll128 guard_rc=$LASTEXITCODE"
