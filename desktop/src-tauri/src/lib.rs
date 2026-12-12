//! Quintessentia Desktop: native side.
//! Native process supervision, driver telemetry, chat storage and approved workspace/MCP tools.
//! The model sees tool schemas only; the trusted UI issues each execution grant.

mod engine;
mod network;
mod store;
mod telemetry;
mod agent;
mod http;
mod mcp;
mod setup;
mod wsl_config;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool,Ordering};
static CLOSE_TO_TRAY:AtomicBool=AtomicBool::new(false);
static TRAY_READY:AtomicBool=AtomicBool::new(false);
#[tauri::command]
fn desktop_preferences(close_to_tray:bool){CLOSE_TO_TRAY.store(close_to_tray,Ordering::Relaxed);}

use nvml_wrapper::enum_wrappers::device::{Clock, PcieUtilCounter, TemperatureSensor};
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::Nvml;
use serde::Serialize;

/// NVML is loaded once. On a machine without an NVIDIA driver this stays an error
/// and the panel simply shows "GPU —".
static NVML: OnceLock<Result<Nvml, String>> = OnceLock::new();

/// Windows loads `nvml.dll`, Linux `libnvidia-ml.so.1` (the crate picks by OS).
/// Under WSL the driver library lives in /usr/lib/wsl/lib, which is not always on the search path.
fn load_nvml() -> Result<Nvml, String> {
    match Nvml::init() {
        Ok(n) => Ok(n),
        Err(first) => {
            #[cfg(target_os = "linux")]
            {
                use std::ffi::OsStr;
                for path in ["/usr/lib/wsl/lib/libnvidia-ml.so.1", "libnvidia-ml.so"] {
                    if let Ok(n) = Nvml::builder().lib_path(OsStr::new(path)).init() {
                        return Ok(n);
                    }
                }
            }
            Err(first.to_string())
        }
    }
}

fn nvml() -> Result<&'static Nvml, String> {
    NVML.get_or_init(load_nvml)
        .as_ref()
        .map_err(|e| format!("NVIDIA driver not available: {e}"))
}

pub(crate) fn gpu_vram_total_bytes() -> Option<u64> {
    let nvml = nvml().ok()?;
    let dev = nvml.device_by_index(0).ok()?;
    let mem = dev.memory_info().ok()?;
    Some(mem.total)
}

/// One GPU sample. Every field is optional: some cards or drivers do not report all of them.
#[derive(Serialize, Default)]
struct GpuSample {
    name: Option<String>,
    util_pct: Option<u32>,
    mem_util_pct: Option<u32>,
    vram_used_mib: Option<u64>,
    vram_total_mib: Option<u64>,
    temp_c: Option<u32>,
    power_w: Option<f64>,
    power_cap_w: Option<f64>,
    clock_mhz: Option<u32>,
    fan_pct: Option<u32>,
    /// Host → GPU and GPU → host, MB/s. Only read when asked: NVML samples PCIe for ~20 ms.
    pcie_rx_mbs: Option<f64>,
    pcie_tx_mbs: Option<f64>,
}

/// Async so the ~20 ms PCIe sampling never blocks the window's main thread.
#[tauri::command]
async fn gpu_stats(index: Option<u32>, pcie: Option<bool>) -> Result<GpuSample, String> {
    let nvml = nvml()?;
    let dev = nvml.device_by_index(index.unwrap_or(0)).map_err(|e| e.to_string())?;
    const MIB: u64 = 1024 * 1024;
    let util = dev.utilization_rates().ok();
    let mem = dev.memory_info().ok();
    let mut s = GpuSample {
        name: dev.name().ok(),
        util_pct: util.as_ref().map(|u| u.gpu),
        mem_util_pct: util.as_ref().map(|u| u.memory),
        vram_used_mib: mem.as_ref().map(|m| m.used / MIB),
        vram_total_mib: mem.as_ref().map(|m| m.total / MIB),
        temp_c: dev.temperature(TemperatureSensor::Gpu).ok(),
        power_w: dev.power_usage().ok().map(|mw| mw as f64 / 1000.0),
        power_cap_w: dev.enforced_power_limit().ok().map(|mw| mw as f64 / 1000.0),
        clock_mhz: dev.clock_info(Clock::Graphics).ok(),
        fan_pct: dev.fan_speed(0).ok(),
        ..Default::default()
    };
    if pcie.unwrap_or(false) {
        // NVML reports KB/s. Same filter as hud_backend.py: PCIe 4.0 x16 tops out near 32000 MB/s,
        // so anything above is a counter-wrap glitch on P-state wakeups, not traffic.
        const MAX_VALID_PCIE_MBS: f64 = 32000.0;
        let read = |c: PcieUtilCounter| {
            dev.pcie_throughput(c)
                .ok()
                .map(|k| k as f64 / 1024.0)
                .map(|v| if (0.0..=MAX_VALID_PCIE_MBS).contains(&v) { v } else { 0.0 })
        };
        s.pcie_rx_mbs = read(PcieUtilCounter::Receive);
        s.pcie_tx_mbs = read(PcieUtilCounter::Send);
    }
    Ok(s)
}

#[derive(Serialize)]
struct GpuProcess {
    pid: u32,
    name: String,
    used_mib: u64,
}

#[cfg(windows)]
fn process_name_by_pid(pid: u32) -> Option<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> *mut std::ffi::c_void;
        fn QueryFullProcessImageNameW(h_process: *mut std::ffi::c_void, dw_flags: u32, lp_exe_name: *mut u16, lpdw_size: *mut u32) -> i32;
        fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return None;
    }
    let mut buf = [0u16; 512];
    let mut len = buf.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
    unsafe { CloseHandle(handle) };
    if ok == 0 || len == 0 {
        return None;
    }
    let full = String::from_utf16_lossy(&buf[..len as usize]);
    std::path::Path::new(&full).file_name().map(|n| n.to_string_lossy().into_owned())
}

#[cfg(not(windows))]
fn process_name_by_pid(pid: u32) -> Option<String> {
    std::fs::read_to_string(format!("/proc/{pid}/comm"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// On Windows WDDM consumer GeForce drivers, NVML often reports `UsedGpuMemory::Unavailable`
/// for per-process memory. Query the kernel WDDM `\GPU Process Memory(*)\Dedicated Usage`
/// PDH counter directly (~2 ms, zero child processes, never wakes WSL).
#[cfg(windows)]
fn wddm_dedicated_vram_by_pid(gpu_index: u32) -> std::collections::HashMap<u32, u64> {
    use std::ffi::c_void;

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        large_value: i64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *const u16,
        fmt_value: PdhFmtCounterValue,
    }

    #[link(name = "pdh")]
    unsafe extern "system" {
        fn PdhOpenQueryW(data_source: *const u16, user_data: usize, query: *mut *mut c_void) -> u32;
        fn PdhAddEnglishCounterW(
            query: *mut c_void,
            full_counter_path: *const u16,
            user_data: usize,
            counter: *mut *mut c_void,
        ) -> u32;
        fn PdhCollectQueryData(query: *mut c_void) -> u32;
        fn PdhGetFormattedCounterArrayW(
            counter: *mut c_void,
            dw_format: u32,
            lpdw_buffer_size: *mut u32,
            lpdw_item_count: *mut u32,
            item_buffer: *mut PdhFmtCounterValueItemW,
        ) -> u32;
        fn PdhCloseQuery(query: *mut c_void) -> u32;
    }

    const PDH_FMT_LARGE: u32 = 0x0000_0400;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;

    let mut out = std::collections::HashMap::new();
    let mut query: *mut c_void = std::ptr::null_mut();
    if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 || query.is_null() {
        return out;
    }

    struct QueryGuard(*mut c_void);
    impl Drop for QueryGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = PdhCloseQuery(self.0);
            }
        }
    }
    let _guard = QueryGuard(query);

    let path: Vec<u16> = "\\GPU Process Memory(*)\\Dedicated Usage"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut counter: *mut c_void = std::ptr::null_mut();
    if unsafe { PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) } != 0 || counter.is_null() {
        return out;
    }
    if unsafe { PdhCollectQueryData(query) } != 0 {
        return out;
    }

    let mut buf_bytes: u32 = 0;
    let mut item_count: u32 = 0;
    let st = unsafe {
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut buf_bytes, &mut item_count, std::ptr::null_mut())
    };
    if st != PDH_MORE_DATA || buf_bytes == 0 {
        return out;
    }

    let elem_size = std::mem::size_of::<PdhFmtCounterValueItemW>();
    let cap = (buf_bytes as usize).div_ceil(elem_size) + 4;
    let mut buf: Vec<PdhFmtCounterValueItemW> = Vec::with_capacity(cap);
    buf_bytes = (cap * elem_size) as u32;
    let st2 = unsafe {
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut buf_bytes, &mut item_count, buf.as_mut_ptr())
    };
    if st2 != 0 || item_count == 0 {
        return out;
    }

    let phys_tag = format!("_phys_{gpu_index}");
    let mut matched_any_phys = false;
    let mut raw_entries: Vec<(u32, u64, bool)> = Vec::with_capacity(item_count as usize);

    for idx in 0..(item_count as usize) {
        let item = unsafe { &*buf.as_ptr().add(idx) };
        if item.sz_name.is_null() || item.fmt_value.c_status > 1 || item.fmt_value.large_value <= 0 {
            continue;
        }
        let mut len = 0usize;
        while len < 256 && unsafe { *item.sz_name.add(len) } != 0 {
            len += 1;
        }
        let name = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(item.sz_name, len) });
        // Instance names look like `pid_11492_luid_0x00000000_0x0001334c_phys_0`
        let Some(rest) = name.strip_prefix("pid_") else { continue };
        let Some(pid_str) = rest.split('_').next() else { continue };
        let Ok(pid) = pid_str.parse::<u32>() else { continue };
        let is_phys = name.contains(&phys_tag);
        if is_phys {
            matched_any_phys = true;
        }
        raw_entries.push((pid, item.fmt_value.large_value as u64, is_phys));
    }

    for (pid, bytes, is_phys) in raw_entries {
        if matched_any_phys && !is_phys {
            continue;
        }
        *out.entry(pid).or_insert(0) += bytes;
    }
    out
}

/// Lists non-trivial GPU VRAM consumers (e.g. background XTTS / Ollama / LM Studio / games) so the user
/// can see what occupies VRAM before launch or when low VRAM forces partial layer residency.
#[tauri::command]
async fn gpu_processes(index: Option<u32>) -> Vec<GpuProcess> {
    let gpu_idx = index.unwrap_or(0);
    const MIB: u64 = 1024 * 1024;
    let mut by_pid: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
    if let Ok(nvml) = nvml() {
        if let Ok(dev) = nvml.device_by_index(gpu_idx) {
            for list in [dev.running_compute_processes(), dev.running_graphics_processes()] {
                if let Ok(procs) = list {
                    for p in procs {
                        let bytes = match p.used_gpu_memory {
                            UsedGpuMemory::Used(b) => b,
                            UsedGpuMemory::Unavailable => 0,
                        };
                        let entry = by_pid.entry(p.pid).or_insert(0);
                        *entry = (*entry).max(bytes);
                    }
                }
            }
        }
    }
    #[cfg(windows)]
    {
        for (pid, wddm_bytes) in wddm_dedicated_vram_by_pid(gpu_idx) {
            let entry = by_pid.entry(pid).or_insert(0);
            *entry = (*entry).max(wddm_bytes);
        }
    }
    let self_pid = std::process::id();
    let mut out: Vec<GpuProcess> = by_pid
        .into_iter()
        .filter(|(pid, bytes)| *pid != self_pid && *bytes >= 48 * MIB)
        .filter_map(|(pid, bytes)| {
            // On Windows, WSL guest processes (including our own engine in WSL2) have no Win32 image handle;
            // skipping unresolvable PIDs avoids misreporting our own WSL engine as an external app.
            #[cfg(windows)]
            let name = process_name_by_pid(pid)?;
            #[cfg(not(windows))]
            let name = process_name_by_pid(pid).unwrap_or_else(|| format!("PID {pid}"));
            Some(GpuProcess {
                pid,
                name,
                used_mib: bytes / MIB,
            })
        })
        .collect();
    out.sort_by(|a, b| b.used_mib.cmp(&a.used_mib));
    out.truncate(6);
    out
}

fn show_main_window(app: &tauri::AppHandle) {
    use tauri::Manager;
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

#[cfg(windows)]
mod single_instance {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateMutexW(attrs: *const c_void, initial_owner: i32, name: *const u16) -> *mut c_void;
        fn CreateEventW(attrs: *const c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> *mut c_void;
        fn SetEvent(handle: *mut c_void) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
        fn GetLastError() -> u32;
    }

    const ERROR_ALREADY_EXISTS: u32 = 183;
    const INFINITE: u32 = 0xFFFF_FFFF;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub struct Guard {
        _mutex: usize,
        event: usize,
    }

    /// Returns `None` when another instance already owns the session mutex (after signalling it to show).
    pub fn acquire() -> Option<Guard> {
        let m_name = wide("Local\\QuintessentiaDesktopSingleInstance_v1");
        let e_name = wide("Local\\QuintessentiaDesktopShowWindow_v1");
        let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, m_name.as_ptr()) };
        let err = unsafe { GetLastError() };
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, e_name.as_ptr()) };
        if !mutex.is_null() && err == ERROR_ALREADY_EXISTS {
            if !event.is_null() {
                unsafe { SetEvent(event) };
            }
            return None;
        }
        Some(Guard { _mutex: mutex as usize, event: event as usize })
    }

    pub fn spawn_wakeup_listener(guard: Guard, app: tauri::AppHandle) {
        if guard.event == 0 {
            return;
        }
        std::thread::spawn(move || {
            let _keep_mutex = guard._mutex;
            let ev = guard.event as *mut c_void;
            loop {
                let rc = unsafe { WaitForSingleObject(ev, INFINITE) };
                if rc != 0 {
                    break;
                }
                super::show_main_window(&app);
            }
        });
    }
}

#[cfg(unix)]
mod single_instance {
    use std::io::{Read, Write};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;

    pub struct Guard(Option<(UnixListener, PathBuf)>);

    fn sock_path() -> PathBuf {
        if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
            return PathBuf::from(dir).join("quintessentia-desktop.sock");
        }
        let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
        std::env::temp_dir().join(format!("quintessentia-desktop-{user}.sock"))
    }

    pub fn acquire() -> Option<Guard> {
        let path = sock_path();
        if let Ok(mut stream) = UnixStream::connect(&path) {
            let _ = stream.write_all(b"show");
            return None;
        }
        let _ = std::fs::remove_file(&path);
        match UnixListener::bind(&path) {
            Ok(listener) => Some(Guard(Some((listener, path)))),
            Err(_) => Some(Guard(None)),
        }
    }

    pub fn spawn_wakeup_listener(guard: Guard, app: tauri::AppHandle) {
        let Some((listener, _path)) = guard.0 else { return };
        std::thread::spawn(move || {
            for conn in listener.incoming().flatten() {
                let mut s = conn;
                let mut buf = [0u8; 8];
                let _ = s.read(&mut buf);
                super::show_main_window(&app);
            }
        });
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let Some(instance_guard) = single_instance::acquire() else {
        return;
    };
    let mut instance_guard = Some(instance_guard);
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_http::init())
        .manage(engine::EngineProc::default())
        .manage(engine::JobProc::default())
        .manage(setup::SetupState::default())
        .manage(agent::AgentState::default())
        .manage(mcp::McpState::default())
        .manage(http::HttpState::default())
        .setup(move |app| {
            if let Some(g) = instance_guard.take() {
                single_instance::spawn_wakeup_listener(g, app.handle().clone());
            }
            store::auto_prune_trash(app.handle());
            use tauri::{Manager,menu::{Menu,MenuItem},tray::{TrayIconBuilder,TrayIconEvent}};
            let open=MenuItem::with_id(app,"open","Open Quintessentia",true,None::<&str>)?;
            let stop_eng=MenuItem::with_id(app,"stop_engine","Stop engine (free VRAM)",true,None::<&str>)?;
            let exit=MenuItem::with_id(app,"quit","Quit",true,None::<&str>)?;
            let menu=Menu::with_items(app,&[&open,&stop_eng,&exit])?;
            if let Some(icon)=app.default_window_icon(){
                let tray=TrayIconBuilder::new().icon(icon.clone()).tooltip("Quintessentia").menu(&menu)
                    .on_menu_event(|app,event|match event.id.as_ref(){
                        "quit"=>app.exit(0),
                        "stop_engine"=>{
                            let handle=app.clone();
                            std::thread::spawn(move||{
                                if let Some(state)=handle.try_state::<engine::EngineProc>(){
                                    engine::stop_on_exit(&state.0);
                                }
                            });
                        }
                        "open"=>show_main_window(app),
                        _=>{}
                    })
                    .on_tray_icon_event(|tray,event|{if matches!(event,TrayIconEvent::Click{..}){show_main_window(tray.app_handle());}}).build(app);
                TRAY_READY.store(tray.is_ok(),Ordering::Relaxed);
            }
            Ok(())
        })
        .on_window_event(|window,event|{if let tauri::WindowEvent::CloseRequested{api,..}=event{if CLOSE_TO_TRAY.load(Ordering::Relaxed)&&TRAY_READY.load(Ordering::Relaxed){api.prevent_close();let _=window.hide();}}})
        .invoke_handler(tauri::generate_handler![
            gpu_stats,
            gpu_processes,
            desktop_preferences,
            engine::engine_start,
            engine::engine_stop,
            engine::engine_status,
            engine::engine_logs,
            engine::job_start,
            engine::job_stop,
            engine::job_status,
            engine::job_logs,
            engine::engine_run_once,
            engine::open_logs_dir,
            engine::model_delete,
            engine::port_status,
            engine::wsl_distros,
            wsl_config::wsl_memory_info,
            wsl_config::wsl_memory_apply,
            wsl_config::wsl_shutdown,
            setup::setup_start,
            setup::setup_status,
            setup::setup_logs,
            setup::setup_cancel,
            network::network_info,
            network::fix_portproxy,
            store::store_read,
            store::store_write,
            store::store_delete,
            store::store_restore,
            store::store_dir,
            store::export_text,
            store::store_backup,
            store::store_backups,
            store::store_restore_backup,
            store::store_purge,
            telemetry::engine_telemetry,
            agent::agent_authorize,
            agent::agent_begin,
            agent::agent_execute,
            agent::agent_cancel,
            agent::workspace_info,
            agent::workspace_skills,
            agent::workspace_scan_plugin,
            agent::workspace_browse,
            agent::workspace_trash_list,
            agent::workspace_trash_restore,
            http::download_asset,
            http::cancel_download,
            mcp::mcp_connect,
            mcp::mcp_disconnect,
            mcp::mcp_oauth_login,
            mcp::mcp_oauth_cancel
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                use tauri::Manager;
                if let Some(state) = app.try_state::<engine::EngineProc>() {
                    engine::stop_on_exit(&state.0);
                }
                if let Some(state) = app.try_state::<engine::JobProc>() {
                    engine::stop_on_exit(&state.0);
                }
                if let Some(state) = app.try_state::<setup::SetupState>() {
                    let _ = setup::cancel(&state);
                    let _ = engine::stop_installation(&state.proc);
                }
                if let Some(state) = app.try_state::<agent::AgentState>() {
                    agent::stop_all(&state);
                }
                if let Some(state) = app.try_state::<mcp::McpState>() { mcp::stop_all(&state); }
                if let Some(state) = app.try_state::<http::HttpState>() { http::stop_all(&state); }
            }
        });
}

#[cfg(all(test, windows))]
mod wddm_tests {
    use super::*;

    #[test]
    fn wddm_query_runs_without_error_and_resolves_self_name() {
        let self_name = process_name_by_pid(std::process::id()).unwrap_or_default();
        assert!(!self_name.is_empty());
        let map = wddm_dedicated_vram_by_pid(0);
        // On a WDDM desktop session at least DWM holds dedicated VRAM; headless CI may return empty cleanly.
        for (&pid, &bytes) in &map {
            assert!(pid > 0 && bytes > 0);
        }
    }
}
