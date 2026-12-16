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
set "CACHE=%~3"
if not defined CACHE set "CACHE=q8_0"
if /i not "%CACHE%"=="q8_0" if /i not "%CACHE%"=="q4_0" (
    echo Expected q8_0 or q4_0 as the third argument.
    exit /b 2
)
llama-server.exe -m "%MODEL%" -dev Vulkan0 -ngl 99 -fit off -ot per_layer_token_embd=CPU -lm mmap -lzm on -t 2 -np 1 -c "%CONTEXT%" -b 128 -ub 128 -ctk "%CACHE%" -ctv "%CACHE%" -fa on --host 127.0.0.1 --port 8080
exit /b %errorlevel%
