@echo off
setlocal
cd /d "%~dp0"
set "GGML_VK_DISABLE_F16=1"
set "MODEL=%~1"
if not defined MODEL set "MODEL=kd64-k-00001-of-00002.gguf"
if not exist "%MODEL%" (
    echo Pass the path to the first GGUF shard. Keep both shards together.
    exit /b 2
)
set "CONTEXT=%~2"
if not defined CONTEXT set "CONTEXT=32768"
llama-server.exe -m "%MODEL%" -dev Vulkan0 -ngl 99 -fit off -ot per_layer_token_embd=CPU -lm mmap -lzm on -t 2 -np 1 -c %CONTEXT% -b 128 -ub 128 -ctk q8_0 -ctv q8_0 -fa on --host 127.0.0.1 --port 8080
exit /b %errorlevel%
