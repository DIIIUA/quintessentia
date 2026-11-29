//! The engine's live counters, read from the file its telemetry beacon writes
//! (`~/.quintessentia/live_telemetry.json`, ~7 times a second while generating).
//! The engine writes it for every request, whoever sent it (this app, a phone, a browser),
//! so the app can show tok/s and tokens of external requests too. In WSL the engine writes
//! into the Windows profile, so the same path works for a Windows app with a WSL engine.

use serde::Serialize;
use std::path::PathBuf;
use std::time::UNIX_EPOCH;

#[derive(Serialize)]
pub struct Telemetry {
    /// File modification time, ms since the epoch; 0 when there is no file.
    mtime_ms: f64,
    /// The snapshot without the answer/thinking previews (other people's text stays out of the app).
    /// None when the file did not change since `since_ms` or is missing / mid-write.
    data: Option<serde_json::Value>,
}

fn path(port: Option<u16>) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("QUINTESSENTIA_HUD_TELEMETRY") {
        if !p.trim().is_empty() {
            return Some(PathBuf::from(p.trim()));
        }
    }
    let home = if cfg!(windows) { std::env::var_os("USERPROFILE") } else { std::env::var_os("HOME") }?;
    let dir = PathBuf::from(home).join(".quintessentia");
    if let Some(port) = port {
        let specific = dir.join(format!("live_telemetry_{port}.json"));
        if specific.is_file() { return Some(specific); }
    }
    Some(dir.join("live_telemetry.json"))
}

/// Cheap when nothing changed: one metadata call, no read.
#[tauri::command]
pub fn engine_telemetry(since_ms: Option<f64>, port: Option<u16>) -> Telemetry {
    let Some(p) = path(port) else { return Telemetry { mtime_ms: 0.0, data: None } };
    let mtime_ms = std::fs::metadata(&p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    if mtime_ms == 0.0 || since_ms.is_some_and(|s| s == mtime_ms) {
        return Telemetry { mtime_ms, data: None };
    }
    let data = std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map(|mut v| {
            if let Some(o) = v.as_object_mut() {
                o.remove("answer_preview");
                o.remove("thinking_preview");
            }
            v
        })
        .filter(|v| port.is_none() || v.get("port").and_then(|p| p.as_u64()).is_none_or(|p| Some(p as u16) == port));
    Telemetry { mtime_ms, data }
}
