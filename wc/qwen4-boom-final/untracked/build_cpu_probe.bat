@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /EHsc E:\qwen4-boom-final\cpu_topology_probe.cpp /Fe:E:\qwen4-boom-final\cpu_topology_probe.exe
exit /b %errorlevel%
