@echo off
rem Resolve the build interpreter before cleaning PATH for MSVC.
if not defined QUINTESSENTIA_BUILD_PYTHON for /f "delims=" %%P in ('where python 2^>nul') do if not defined QUINTESSENTIA_BUILD_PYTHON set "QUINTESSENTIA_BUILD_PYTHON=%%P"
rem Debug build of the desktop app.
rem Clean PATH so Git's "link" does not shadow the MSVC linker, then load the MSVC x64 environment.
rem The working VS 2022 Build Tools copy is on D: (the copies on C: are broken).
set "PATH=%USERPROFILE%\.cargo\bin;D:\nodejs;%APPDATA%\npm;%SystemRoot%\system32;%SystemRoot%;%SystemRoot%\System32\WindowsPowerShell\v1.0"
call "D:\VS\BuildTools2022\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
rem Light on memory: no debug info (it makes linking heavy) and at most 2 compile jobs,
rem so the build does not starve the engine running next to it.
set "CARGO_PROFILE_DEV_DEBUG=0"
rem Override for a full-speed build when nothing else is running: set CARGO_BUILD_JOBS=0 (= all cores).
if not defined CARGO_BUILD_JOBS set "CARGO_BUILD_JOBS=2"
if "%CARGO_BUILD_JOBS%"=="0" set "CARGO_BUILD_JOBS="
cd /d "%~dp0"
if not defined QUINTESSENTIA_BUILD_PYTHON (
  echo Set QUINTESSENTIA_BUILD_PYTHON to a build Python interpreter.
  exit /b 1
)
"%QUINTESSENTIA_BUILD_PYTHON%" ..\installer\build_payload.py --target windows || exit /b 1
where link.exe
call npm run tauri build -- --debug --no-bundle
