@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "SRC=E:\qwen4-boom-llama.cpp-stream-worktree"
set "BLD=E:\qwen4-boom-llama.cpp-build-stream-avx2"
cl /nologo /EHsc /std:c++17 /O2 /MD /utf-8 /I"%SRC%\src" /I"%SRC%\include" /I"%SRC%\ggml\include" test_paced_llama_file.cpp obj\llama-mmap.obj obj\llama-impl.obj "%BLD%\ggml\src\Release\ggml.lib" "%BLD%\ggml\src\Release\ggml-base.lib" /Fe:bin\test_paced_llama_file.exe
if errorlevel 1 exit /b 1
set LLAMA_BOOM_READ_BPS=80000000
set LLAMA_BOOM_IO_STAGE_BYTES=1048576
set LLAMA_BOOM_IO_FAIL_CLOSED=1
bin\test_paced_llama_file.exe "E:\qwen4-boom-models\Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf"
exit /b %errorlevel%
