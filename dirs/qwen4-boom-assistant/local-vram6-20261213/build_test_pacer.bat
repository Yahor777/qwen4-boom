@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /EHsc /std:c++17 /O2 test_boom_read_pacer.cpp /Fe:test_boom_read_pacer.exe
if errorlevel 1 exit /b 1
test_boom_read_pacer.exe
exit /b %errorlevel%
