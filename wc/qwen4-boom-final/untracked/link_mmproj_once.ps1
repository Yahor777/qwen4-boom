$src='E:\qwen4-boom-models\KarLexAI__Qwen4-35B-A3B-GGUF\mmproj-Qwen4-35B-A3B-Q8_0.gguf'
$dst='E:\qwen4-boom-models\mmproj-Qwen4-35B-A3B-Q8_0.gguf'
if (-not (Test-Path $dst)) { New-Item -ItemType HardLink -Path $dst -Value $src | Out-Null }
(Get-FileHash $dst -Algorithm SHA256).Hash.ToLower()
(Get-Item $dst).Length
