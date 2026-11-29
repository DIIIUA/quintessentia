// No console window on Windows, in release and in debug builds alike (the debug build is used day to day).
// Child processes (wsl.exe, netsh, powershell) are started with CREATE_NO_WINDOW, so none of them shows one either.
// On Linux there is no console unless the app is started from a terminal.
#![windows_subsystem = "windows"]

fn main() {
    quintessentia_desktop_lib::run()
}
