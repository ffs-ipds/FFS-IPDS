@echo off
rem Builds ffs_ipds_run.exe with Microsoft Visual Studio or its Build Tools (C++ tools), otherwise with GCC (MinGW).
setlocal
set "HERE=%~dp0"
set SRC="%HERE%src\util.c" "%HERE%src\rng.c" "%HERE%src\instance.c" "%HERE%src\decoder.c" "%HERE%src\local_search.c" "%HERE%src\ga.c" "%HERE%src\experiment.c"
where cl >nul 2>nul
if not errorlevel 1 goto msvc
set "VSDIR="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto gcc
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto gcc
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul

:msvc
if not exist "%HERE%build" mkdir "%HERE%build"
rem /fp:precise: no fused multiply-add, so a seed always gives the same result
cl /nologo /O2 /openmp /fp:precise /std:c11 /W3 /D_CRT_SECURE_NO_WARNINGS %SRC% /Fo"%HERE%build\\" /Fe"%HERE%ffs_ipds_run.exe"
if errorlevel 1 exit /b 1
goto done

:gcc
where gcc >nul 2>nul
if errorlevel 1 goto no_compiler
gcc -O2 -std=c11 -fopenmp -ffp-contract=off %SRC% -o "%HERE%ffs_ipds_run.exe" -lm
if errorlevel 1 exit /b 1

:done
echo Built %HERE%ffs_ipds_run.exe
exit /b 0

:no_compiler
echo No C compiler found. Install the free "Build Tools for Visual Studio" with the workload
echo "Desktop development with C++" and run this file again.
exit /b 1
