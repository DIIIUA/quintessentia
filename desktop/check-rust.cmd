@echo off
rem Compile-checks the Rust side without linking: fast and light, for after every Rust edit.
set "PATH=%USERPROFILE%\.cargo\bin;D:\nodejs;%SystemRoot%\system32;%SystemRoot%;%SystemRoot%\System32\WindowsPowerShell\v1.0"
call "D:\VS\BuildTools2022\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CARGO_PROFILE_DEV_DEBUG=0"
if not defined CARGO_BUILD_JOBS set "CARGO_BUILD_JOBS=2"
cd /d "%~dp0src-tauri"
cargo check --message-format short
