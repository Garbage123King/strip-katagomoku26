@echo off
setlocal
rem 需要先运行: python export_weights_20x.py 生成 weights_20x_packed.bin
rem 使用 MSVC 编译 pbrain 引擎并嵌入权重，生成单文件 exe

if not defined VSCMD_VER (
  set "VCVARS="
  if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath 2^>nul`) do (
      if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
  )
  if not defined VCVARS (
    for /f "delims=" %%f in ('dir /b /s "%ProgramFiles%\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" 2^>nul') do (
      if not defined VCVARS set "VCVARS=%%f"
    )
  )
  if not defined VCVARS (
    for /f "delims=" %%f in ('dir /b /s "%ProgramFiles(x86)%\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat" 2^>nul') do (
      if not defined VCVARS set "VCVARS=%%f"
    )
  )
  if defined VCVARS call "%VCVARS%"
)

cl /nologo /utf-8 /O2 /MT /W3 /DPBRAIN_ENGINE /Fe:pbrain-katagomoku-freestyle20.exe pbrain_freestyle20x.c freestyle20x.c
if errorlevel 1 exit /b 1
del /q freestyle20x.obj pbrain_freestyle20x.obj 2>nul
python embed_weights_20x.py pbrain-katagomoku-freestyle20.exe weights_20x_packed.bin
if errorlevel 1 exit /b 1
endlocal
