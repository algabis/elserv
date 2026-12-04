@echo off
rem Windows build with MSVC, no CMake needed. Run from any prompt:
rem   build.bat              AVX2 + FMA (any x86-64 CPU from 2013 on)
rem   build.bat vnni         also AVX-VNNI (Intel 12th gen / Core Ultra and newer, AMD Zen 4/5)
rem   build.bat MODEL=name   choose the model adapter (default minicpm5)
setlocal enabledelayedexpansion
set MODEL=minicpm5
set ISA=/arch:AVX2
for %%a in (%*) do (
  if /i "%%a"=="vnni" set ISA=/arch:AVX2 /DELSERV_AVXVNNI=1
  set ARG=%%a
  if /i "!ARG:~0,6!"=="MODEL=" set MODEL=!ARG:~6!
)

where cl >nul 2>nul
if not errorlevel 1 goto :have_cl
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :no_vs
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto :no_vs
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
goto :have_cl
:no_vs
echo error: Visual Studio C++ build tools not found
exit /b 1
:have_cl

cd /d "%~dp0"
if not exist build mkdir build
set FLAGS=/nologo /O2 /Oi /std:c++17 /EHsc /utf-8 /W3 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX %ISA% /Isrc\core /Isrc\models\%MODEL%
set CORE=src\core\kernels.cpp src\core\experts.cpp src\core\tokenizer.cpp src\core\platform.cpp src\core\probe.cpp src\core\plan.cpp src\core\diag.cpp

cl %FLAGS% %CORE% src\models\%MODEL%\*.cpp src\main.cpp /Fobuild\ /Febuild\elserv.exe /link psapi.lib || exit /b 1
cl %FLAGS% tests\test_kernels.cpp src\core\kernels.cpp /Fobuild\ /Febuild\test_kernels.exe || exit /b 1
cl %FLAGS% tests\test_tokenizer.cpp src\core\tokenizer.cpp /Fobuild\ /Febuild\test_tokenizer.exe || exit /b 1
cl %FLAGS% tests\bench_kernels.cpp src\core\kernels.cpp /Fobuild\ /Febuild\bench_kernels.exe || exit /b 1
echo built build\elserv.exe (model %MODEL%, %ISA%)
