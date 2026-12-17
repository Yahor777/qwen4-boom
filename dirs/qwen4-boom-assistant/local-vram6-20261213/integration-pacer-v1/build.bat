@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl @compile.rsp
if errorlevel 1 exit /b 1
link @link.rsp
if errorlevel 1 exit /b 1
bin\llama-server.exe --version
exit /b %errorlevel%
