@echo off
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
where link.exe
call npm run tauri build -- --debug --no-bundle
