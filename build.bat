@echo off
rem Windows build with MSVC, no CMake needed. Run from any prompt:
rem   build.bat              AVX2 + FMA (any x86-64 CPU from 2013 on)
rem   build.bat vnni         also AVX-VNNI (Intel 12th gen / Core Ultra and newer, AMD Zen 4/5)
rem   build.bat MODEL=name   (or just: build.bat name) choose the model adapter (default minicpm5; others build\elserv-name.exe)
rem   build.bat nocuda       leave out the CUDA backend even when the CUDA Toolkit is installed
rem The CUDA backend is built when nvcc is found (CUDA_PATH, or the default install folder).
setlocal enabledelayedexpansion
set MODEL=minicpm5
set ISA=/arch:AVX2
set USE_CUDA=1
for %%a in (%*) do (
  if /i "%%a"=="vnni" set ISA=/arch:AVX2 /DELSERV_AVXVNNI=1
  if /i "%%a"=="nocuda" set USE_CUDA=0
  set ARG=%%a
  if /i "!ARG:~0,6!"=="MODEL=" set MODEL=!ARG:~6!
  rem cmd splits MODEL=name at the "=", so a bare adapter name selects it too
  if exist "%~dp0src\models\%%a\model.h" set MODEL=%%a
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
set CORE=src\core\kernels.cpp src\core\experts.cpp src\core\tokenizer.cpp src\core\platform.cpp src\core\probe.cpp src\core\plan.cpp src\core\diag.cpp src\core\gpu_cache.cpp

rem ---- GPU backend: CUDA when the toolkit is installed, otherwise the no-GPU stub
set GPU_SRC=src\core\gpu_none.cpp
set GPU_LINK=
set GPU_NAME=none
if "%USE_CUDA%"=="0" goto :gpu_done
set "CUDADIR="
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "CUDADIR=%CUDA_PATH%"
if not defined CUDADIR for /d %%d in ("%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*") do set "CUDADIR=%%~d"
if not defined CUDADIR goto :gpu_done
if not exist "%CUDADIR%\bin\nvcc.exe" goto :gpu_done
rem Turing (T4) .. Blackwell, plus PTX for newer GPUs. Static runtime: no CUDA DLLs to ship;
rem the driver is loaded at run time, so the binary still runs (on the CPU) without one.
"%CUDADIR%\bin\nvcc.exe" -c -O3 -std=c++17 -Xcompiler "/O2 /EHsc /utf-8 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS" -Isrc\core ^
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 ^
  -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 ^
  src\core\cuda\gpu_cuda.cu -o build\gpu_cuda.obj || exit /b 1
set GPU_SRC=
set GPU_LINK=build\gpu_cuda.obj "%CUDADIR%\lib\x64\cudart_static.lib"
set GPU_NAME=cuda
:gpu_done

set EXE=elserv.exe
if /i not "%MODEL%"=="minicpm5" set EXE=elserv-%MODEL%.exe
if not exist build\obj_%MODEL% mkdir build\obj_%MODEL%
cl %FLAGS% %CORE% %GPU_SRC% src\models\%MODEL%\*.cpp src\main.cpp /Fobuild\obj_%MODEL%\ /Febuild\%EXE% /link psapi.lib %GPU_LINK% || exit /b 1
cl %FLAGS% tests\test_kernels.cpp src\core\kernels.cpp /Fobuild\ /Febuild\test_kernels.exe || exit /b 1
cl %FLAGS% tests\test_tokenizer.cpp src\core\tokenizer.cpp /Fobuild\ /Febuild\test_tokenizer.exe || exit /b 1
cl %FLAGS% tests\bench_kernels.cpp src\core\kernels.cpp /Fobuild\ /Febuild\bench_kernels.exe || exit /b 1
echo built build\%EXE% (model %MODEL%, %ISA%, gpu %GPU_NAME%)
