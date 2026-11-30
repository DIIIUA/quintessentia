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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool,Ordering};
static CLOSE_TO_TRAY:AtomicBool=AtomicBool::new(false);
static TRAY_READY:AtomicBool=AtomicBool::new(false);
#[tauri::command]
fn desktop_preferences(close_to_tray:bool){CLOSE_TO_TRAY.store(close_to_tray,Ordering::Relaxed);}

use nvml_wrapper::enum_wrappers::device::{Clock, PcieUtilCounter, TemperatureSensor};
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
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
        .setup(|app| {
            use tauri::{Manager,menu::{Menu,MenuItem},tray::{TrayIconBuilder,TrayIconEvent}};
            let open=MenuItem::with_id(app,"open","Quintessentia",true,None::<&str>)?;
            let exit=MenuItem::with_id(app,"quit","Quit",true,None::<&str>)?;
            let menu=Menu::with_items(app,&[&open,&exit])?;
            if let Some(icon)=app.default_window_icon(){
                let tray=TrayIconBuilder::new().icon(icon.clone()).tooltip("Quintessentia").menu(&menu)
                    .on_menu_event(|app,event|match event.id.as_ref(){"quit"=>app.exit(0),"open"=>{if let Some(w)=app.get_webview_window("main"){let _=w.show();let _=w.set_focus();}},_=>{}})
                    .on_tray_icon_event(|tray,event|{if matches!(event,TrayIconEvent::Click{..}){if let Some(w)=tray.app_handle().get_webview_window("main"){let _=w.show();let _=w.set_focus();}}}).build(app);
                TRAY_READY.store(tray.is_ok(),Ordering::Relaxed);
            }
            Ok(())
        })
        .on_window_event(|window,event|{if let tauri::WindowEvent::CloseRequested{api,..}=event{if CLOSE_TO_TRAY.load(Ordering::Relaxed)&&TRAY_READY.load(Ordering::Relaxed){api.prevent_close();let _=window.hide();}}})
        .invoke_handler(tauri::generate_handler![
            gpu_stats,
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
            engine::port_status,
            engine::wsl_distros,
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
            telemetry::engine_telemetry,
            agent::agent_authorize,
            agent::agent_begin,
            agent::agent_execute,
            agent::agent_cancel,
            agent::workspace_info,
            agent::workspace_skills,
            http::download_asset,
            http::cancel_download,
            mcp::mcp_connect,
            mcp::mcp_disconnect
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
