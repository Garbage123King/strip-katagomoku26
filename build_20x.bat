@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d c:\hack_ta
cl /O2 /W3 /D_CRT_SECURE_NO_WARNINGS /Fe:freestyle20x.exe freestyle20x.c
if %ERRORLEVEL% EQU 0 (
    echo BUILD_OK
) else (
    echo BUILD_FAIL
)
