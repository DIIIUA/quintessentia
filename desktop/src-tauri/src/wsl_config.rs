//! Hardware-aware WSL2 memory & SSD swap sizing and safe `%USERPROFILE%\.wslconfig` management.
//!
//! WSL2 runs Linux inside a VM whose memory ceiling is configured on the Windows host
//! (defaulting to 50% of host RAM when `.wslconfig` does not set `memory=`). Unlike a
//! native Windows process, WSL can be granted more memory than is momentarily free on
//! Windows because the host pages out idle apps — yet over-allocating WSL on a 16 GiB
//! host (e.g. 12 GiB WSL + 90% WDDM VRAM) exhausts Windows Commit and kills WebView2.
//! Users with two drives can also place Linux's `swapFile` (`swap.vhdx`) on their fast
//! NVMe SSD while keeping Windows's pagefile on a secondary drive.
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use serde::Serialize;
use tauri::State;
use crate::engine;

const MIB: f64 = 1024.0 * 1024.0;
const GIB_U64: u64 = 1024 * 1024 * 1024;
const GIB: f64 = GIB_U64 as f64;

#[derive(Debug, Clone, Copy)]
pub struct HostMemorySample {
    pub total_phys: u64,
    pub avail_phys: u64,
    pub commit_limit: u64,
    pub commit_avail: u64,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct ParsedWslConfig {
    pub memory_gib: Option<f64>,
    pub swap_gib: Option<f64>,
    pub swap_file: Option<String>,
}

#[cfg(windows)]
fn read_host_memory() -> Result<HostMemorySample, String> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
    if ok == 0 {
        return Err("GlobalMemoryStatusEx failed".into());
    }
    Ok(HostMemorySample {
        total_phys: st.ull_total_phys,
        avail_phys: st.ull_avail_phys,
        commit_limit: st.ull_total_page_file,
        commit_avail: st.ull_avail_page_file,
    })
}

#[cfg(not(windows))]
fn read_host_memory() -> Result<HostMemorySample, String> {
    Err("WSL memory configuration is only available on Windows".into())
}

#[cfg(windows)]
pub fn free_disk_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            break;
        }
    }
    if probe.as_os_str().is_empty() {
        return None;
    }
    let wide: Vec<u16> = probe.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut avail: u64 = 0;
    let mut total: u64 = 0;
    let mut free: u64 = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
    if ok != 0 { Some(avail) } else { None }
}

#[cfg(not(windows))]
pub fn free_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

/// Hardware-aware WSL2 memory target in GiB:
/// - 8 GiB host  -> 4 GiB WSL
/// - 16 GiB host -> 10 GiB WSL
/// - 24 GiB host -> 17 GiB WSL
/// - 32 GiB host -> 24 GiB WSL
/// - 48 GiB host -> 38 GiB WSL
/// - 64 GiB host -> 52 GiB WSL
/// - 128 GiB host -> 116 GiB WSL
pub fn recommend_wsl_memory_gib(total_ram_bytes: u64) -> u64 {
    let total_gib = ((total_ram_bytes as f64) / GIB).round() as u64;
    if total_gib <= 4 {
        return total_gib.clamp(1, 2);
    }
    let reserve_gib = if total_gib <= 8 {
        total_gib / 2
    } else if total_gib <= 16 {
        4 + (total_gib - 8) / 4
    } else {
        (6 + (total_gib - 16) / 8).min(12)
    };
    total_gib.saturating_sub(reserve_gib).max(2)
}

pub fn max_safe_wsl_memory_gib(total_ram_bytes: u64) -> u64 {
    let total_gib = ((total_ram_bytes as f64) / GIB).round() as u64;
    if total_gib <= 4 {
        return total_gib.clamp(1, 2);
    }
    total_gib.saturating_sub(4).max(2)
}

fn wslconfig_path() -> Result<PathBuf, String> {
    let profile = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .ok_or("Cannot locate user home directory for .wslconfig")?;
    Ok(PathBuf::from(profile).join(".wslconfig"))
}

fn parse_size_gib(raw: &str) -> Option<f64> {
    let trimmed = raw.split(['#', ';']).next().unwrap_or("").trim();
    if trimmed.is_empty() {
        return None;
    }
    let split_at = trimmed
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(trimmed.len());
    let num: f64 = trimmed[..split_at].trim().parse().ok()?;
    if !num.is_finite() || num < 0.0 {
        return None;
    }
    let unit = trimmed[split_at..].trim().to_ascii_lowercase();
    let bytes = match unit.as_str() {
        "" | "b" => num,
        "k" | "kb" | "kib" => num * 1024.0,
        "m" | "mb" | "mib" => num * MIB,
        "g" | "gb" | "gib" => num * GIB,
        "t" | "tb" | "tib" => num * GIB * 1024.0,
        _ => return None,
    };
    Some((bytes / GIB * 100.0).round() / 100.0)
}

/// Normalize a Windows swap file path for display (`C:\\WSL_AI\\swap.vhdx` -> `C:\WSL_AI\swap.vhdx`).
pub fn unescape_wslconfig_path(raw: &str) -> String {
    let stripped = raw.split(['#', ';']).next().unwrap_or("").trim();
    let unquoted = stripped.trim_matches('"').trim_matches('\'');
    unquoted.replace("\\\\", "\\")
}

/// Escape a Windows path for `.wslconfig` (`C:\WSL_AI\swap.vhdx` -> `C:\\WSL_AI\\swap.vhdx`).
pub fn escape_wslconfig_path(path: &str) -> String {
    let normalized = path.trim().replace('/', "\\");
    let collapsed = normalized.replace("\\\\", "\\");
    collapsed.replace('\\', "\\\\")
}

/// Parse `memory=`, `swap=`, and `swapFile=` inside `[wsl2]`.
pub fn parse_wslconfig(text: &str) -> ParsedWslConfig {
    let mut out = ParsedWslConfig::default();
    let mut in_wsl2 = false;
    for raw_line in text.lines() {
        let line = raw_line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_wsl2 = line[1..line.len() - 1].trim().eq_ignore_ascii_case("wsl2");
            continue;
        }
        if !in_wsl2 {
            continue;
        }
        if let Some((key, val)) = line.split_once('=') {
            let k = key.trim().to_ascii_lowercase();
            match k.as_str() {
                "memory" => {
                    if let Some(g) = parse_size_gib(val).filter(|&v| v > 0.0) {
                        out.memory_gib = Some(g);
                    }
                }
                "swap" => {
                    out.swap_gib = parse_size_gib(val);
                }
                "swapfile" => {
                    let clean = unescape_wslconfig_path(val);
                    if !clean.is_empty() {
                        out.swap_file = Some(clean);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Read `memory=` inside `[wsl2]` from a `.wslconfig` document.
#[cfg(test)]
pub fn parse_wslconfig_memory_gib(text: &str) -> Option<f64> {
    parse_wslconfig(text).memory_gib
}

fn upsert_wsl2_key(lines: &mut Vec<String>, key: &str, new_entry: &str) {
    let mut wsl2_header_idx: Option<usize> = None;
    let mut in_wsl2 = false;
    for (idx, raw) in lines.iter_mut().enumerate() {
        let line = raw.trim().trim_start_matches('\u{feff}');
        if line.starts_with('[') && line.ends_with(']') {
            in_wsl2 = line[1..line.len() - 1].trim().eq_ignore_ascii_case("wsl2");
            if in_wsl2 && wsl2_header_idx.is_none() {
                wsl2_header_idx = Some(idx);
            }
            continue;
        }
        if in_wsl2 && !line.is_empty() && !line.starts_with('#') && !line.starts_with(';') {
            if let Some((k, _)) = line.split_once('=') {
                if k.trim().eq_ignore_ascii_case(key) {
                    *raw = new_entry.to_string();
                    return;
                }
            }
        }
    }
    if let Some(header_idx) = wsl2_header_idx {
        lines.insert(header_idx + 1, new_entry.to_string());
    } else {
        lines.insert(0, "[wsl2]".to_string());
        lines.insert(1, new_entry.to_string());
        if lines.len() > 2 && !lines[2].is_empty() {
            lines.insert(2, String::new());
        }
    }
}

/// Non-destructively update any subset of `memory`, `swap`, and `swapFile` inside `[wsl2]`,
/// preserving all other sections, keys, comments, and line endings.
pub fn update_wslconfig_settings(
    existing: &str,
    memory_gib: Option<u64>,
    swap_gib: Option<u64>,
    swap_file: Option<&str>,
) -> String {
    let eol = if existing.contains("\r\n") { "\r\n" } else { "\n" };
    let mut lines: Vec<String> = if existing.trim().is_empty() {
        Vec::new()
    } else {
        let has_trailing_newline = existing.ends_with('\n');
        let mut ls: Vec<String> = existing
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
            .collect();
        if has_trailing_newline && ls.last().is_some_and(|l| l.is_empty()) {
            ls.pop();
        }
        ls
    };

    if let Some(sf) = swap_file {
        let trimmed = sf.trim();
        if !trimmed.is_empty() {
            upsert_wsl2_key(&mut lines, "swapFile", &format!("swapFile={}", escape_wslconfig_path(trimmed)));
        }
    }
    if let Some(s) = swap_gib {
        upsert_wsl2_key(&mut lines, "swap", &format!("swap={s}GB"));
    }
    if let Some(m) = memory_gib {
        upsert_wsl2_key(&mut lines, "memory", &format!("memory={m}GB"));
    }

    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join(eol);
    out.push_str(eol);
    out
}

#[cfg(test)]
pub fn update_wslconfig_memory(existing: &str, memory_gib: u64) -> String {
    update_wslconfig_settings(existing, Some(memory_gib), None, None)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WslMemoryInfo {
    pub supported: bool,
    pub path: String,
    pub host_total_gib: f64,
    pub host_avail_gib: f64,
    pub commit_limit_gib: f64,
    pub commit_avail_gib: f64,
    pub vram_total_gib: Option<f64>,
    pub configured_gib: Option<f64>,
    pub swap_gib: Option<f64>,
    pub swap_file: Option<String>,
    pub swap_drive_free_gib: Option<f64>,
    pub effective_gib: f64,
    pub recommended_gib: u64,
    pub max_allowed_gib: u64,
    pub status: String,
    pub commit_tight: bool,
    pub recommended_min_commit_gib: f64,
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn build_info(
    sample: HostMemorySample,
    vram_total_bytes: Option<u64>,
    path: &Path,
    parsed: ParsedWslConfig,
    swap_drive_free_bytes: Option<u64>,
) -> WslMemoryInfo {
    let host_total_gib = sample.total_phys as f64 / GIB;
    let host_avail_gib = sample.avail_phys as f64 / GIB;
    let commit_limit_gib = sample.commit_limit as f64 / GIB;
    let commit_avail_gib = sample.commit_avail as f64 / GIB;
    let vram_total_gib = vram_total_bytes.filter(|&b| b > 0).map(|b| round1(b as f64 / GIB));
    let recommended_gib = recommend_wsl_memory_gib(sample.total_phys);
    let max_allowed_gib = max_safe_wsl_memory_gib(sample.total_phys);
    let configured_gib = parsed.memory_gib;
    let effective_gib = configured_gib.unwrap_or_else(|| round1(host_total_gib * 0.5));
    let status = match configured_gib {
        None => "default_unconfigured",
        Some(c) if (c - recommended_gib as f64).abs() <= 0.5 => "optimal",
        Some(c) if c > recommended_gib as f64 + 0.5 => "too_high",
        Some(c) if c < (recommended_gib as f64 - 1.5).max(2.0) => "too_low",
        Some(_) => "custom",
    }
    .to_string();
    let recommended_min_commit_gib = round1(effective_gib + vram_total_gib.unwrap_or(0.0) * 0.90 + 4.0);
    let commit_tight = commit_limit_gib > 0.0 && commit_limit_gib < recommended_min_commit_gib;
    WslMemoryInfo {
        supported: true,
        path: path.display().to_string(),
        host_total_gib: round1(host_total_gib),
        host_avail_gib: round1(host_avail_gib),
        commit_limit_gib: round1(commit_limit_gib),
        commit_avail_gib: round1(commit_avail_gib),
        vram_total_gib,
        configured_gib: configured_gib.map(round1),
        swap_gib: parsed.swap_gib.map(round1),
        swap_file: parsed.swap_file,
        swap_drive_free_gib: swap_drive_free_bytes.map(|b| round1(b as f64 / GIB)),
        effective_gib: round1(effective_gib),
        recommended_gib,
        max_allowed_gib,
        status,
        commit_tight,
        recommended_min_commit_gib,
    }
}

fn normalize_swap_file_input(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().replace('/', "\\");
    let bytes = trimmed.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'\\' {
        return Err("Swap file path must be an absolute Windows path like C:\\WSL_AI\\swap.vhdx".into());
    }
    if trimmed.contains("..") {
        return Err("Swap file path cannot contain '..'".into());
    }
    let path = PathBuf::from(&trimmed);
    let final_path = if trimmed.to_ascii_lowercase().ends_with(".vhdx") {
        path
    } else {
        path.join("swap.vhdx")
    };
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Cannot create swap folder {}: {e}", parent.display()))?;
    }
    Ok(final_path.display().to_string())
}

#[tauri::command]
pub fn wsl_memory_info() -> Result<WslMemoryInfo, String> {
    if !cfg!(windows) {
        return Ok(WslMemoryInfo {
            supported: false,
            path: String::new(),
            host_total_gib: 0.0,
            host_avail_gib: 0.0,
            commit_limit_gib: 0.0,
            commit_avail_gib: 0.0,
            vram_total_gib: None,
            configured_gib: None,
            swap_gib: None,
            swap_file: None,
            swap_drive_free_gib: None,
            effective_gib: 0.0,
            recommended_gib: 0,
            max_allowed_gib: 0,
            status: "unsupported".into(),
            commit_tight: false,
            recommended_min_commit_gib: 0.0,
        });
    }
    let sample = read_host_memory()?;
    let path = wslconfig_path()?;
    let parsed = std::fs::read_to_string(&path)
        .map(|txt| parse_wslconfig(&txt))
        .unwrap_or_default();
    let free_drive = parsed
        .swap_file
        .as_deref()
        .map(Path::new)
        .and_then(|p| free_disk_bytes(p.parent().unwrap_or(p)));
    let vram = crate::gpu_vram_total_bytes();
    Ok(build_info(sample, vram, &path, parsed, free_drive))
}

#[tauri::command]
pub fn wsl_memory_apply(
    memory_gib: Option<u64>,
    swap_gib: Option<u64>,
    swap_file: Option<String>,
) -> Result<WslMemoryInfo, String> {
    if !cfg!(windows) {
        return Err("WSL memory configuration is only available on Windows".into());
    }
    let sample = read_host_memory()?;
    let recommended = recommend_wsl_memory_gib(sample.total_phys);
    let max_safe = max_safe_wsl_memory_gib(sample.total_phys);

    let mem_target = if memory_gib.is_none() && swap_gib.is_none() && swap_file.is_none() {
        Some(recommended)
    } else {
        memory_gib
    };
    if let Some(m) = mem_target {
        if m < 2 || m > max_safe {
            return Err(format!("WSL memory must be between 2 GB and {max_safe} GB on this PC"));
        }
    }
    if let Some(s) = swap_gib {
        if s > 128 {
            return Err("WSL swap size must be between 0 GB and 128 GB".into());
        }
    }
    let normalized_swap = match swap_file.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(normalize_swap_file_input(raw)?),
        None => None,
    };

    let path = wslconfig_path()?;
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    let updated = update_wslconfig_settings(&existing, mem_target, swap_gib, normalized_swap.as_deref());
    let tmp = path.with_extension("wslconfig.tmp");
    std::fs::write(&tmp, &updated).map_err(|e| format!("Cannot write temporary .wslconfig: {e}"))?;
    if std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(&path, &updated).map_err(|e| format!("Cannot write .wslconfig: {e}"))?;
    }
    let parsed = parse_wslconfig(&updated);
    let free_drive = parsed
        .swap_file
        .as_deref()
        .map(Path::new)
        .and_then(|p| free_disk_bytes(p.parent().unwrap_or(p)));
    let vram = crate::gpu_vram_total_bytes();
    Ok(build_info(sample, vram, &path, parsed, free_drive))
}

#[tauri::command]
pub async fn wsl_shutdown(state: State<'_, engine::EngineProc>) -> Result<(), String> {
    if !cfg!(windows) {
        return Err("WSL is only available on Windows".into());
    }
    if engine::proc_status(&state.0)?.running {
        return Err("Stop the engine before restarting WSL".into());
    }
    let mut cmd = Command::new("wsl.exe");
    cmd.arg("--shutdown").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().map_err(|e| format!("Cannot run wsl.exe --shutdown: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommend_curve_matches_host_ram_tiers() {
        assert_eq!(recommend_wsl_memory_gib(4 * GIB_U64), 2);
        assert_eq!(recommend_wsl_memory_gib(8 * GIB_U64), 4);
        assert_eq!(recommend_wsl_memory_gib(12 * GIB_U64), 7);
        assert_eq!(recommend_wsl_memory_gib((15.914 * GIB) as u64), 10);
        assert_eq!(recommend_wsl_memory_gib(24 * GIB_U64), 17);
        assert_eq!(recommend_wsl_memory_gib(32 * GIB_U64), 24);
        assert_eq!(recommend_wsl_memory_gib(48 * GIB_U64), 38);
        assert_eq!(recommend_wsl_memory_gib(64 * GIB_U64), 52);
        assert_eq!(recommend_wsl_memory_gib(128 * GIB_U64), 116);
    }

    #[test]
    fn parses_existing_wslconfig_memory_and_swap_and_ignores_other_sections() {
        let doc = "[experimental]\nmemory=99GB\n\n[wsl2]\nprocessors=12\nmemory=12GB # user\nswap=24GB\nswapFile=C:\\\\WSL_AI\\\\swap.vhdx\n";
        let p = parse_wslconfig(doc);
        assert_eq!(p.memory_gib, Some(12.0));
        assert_eq!(p.swap_gib, Some(24.0));
        assert_eq!(p.swap_file.as_deref(), Some(r"C:\WSL_AI\swap.vhdx"));
        assert_eq!(parse_wslconfig_memory_gib("[wsl2]\nmemory=10240MB\n"), Some(10.0));
        assert_eq!(parse_wslconfig_memory_gib("[wsl2]\nmemory=10GiB\n"), Some(10.0));
        assert_eq!(parse_wslconfig_memory_gib("[wsl2]\nprocessors=8\n"), None);
    }

    #[test]
    fn updates_memory_and_swap_while_preserving_other_settings_and_crlf() {
        let original = "[wsl2]\r\nmemory=12GB\r\nprocessors=12\r\nswap=24GB\r\nswapFile=C:\\\\WSL_AI\\\\swap.vhdx\r\ngpuSupport=true\r\n\r\n[experimental]\r\nautoMemoryReclaim=gradual\r\nsparseVhd=true\r\n";
        let updated = update_wslconfig_settings(original, Some(10), Some(32), Some(r"C:\FastSSD\swap.vhdx"));
        assert!(updated.contains("memory=10GB\r\n"));
        assert!(updated.contains("swap=32GB\r\n"));
        assert!(updated.contains("swapFile=C:\\\\FastSSD\\\\swap.vhdx\r\n"));
        assert!(updated.contains("processors=12\r\n"));
        assert!(updated.contains("[experimental]\r\nautoMemoryReclaim=gradual\r\n"));
        let parsed = parse_wslconfig(&updated);
        assert_eq!(parsed.memory_gib, Some(10.0));
        assert_eq!(parsed.swap_gib, Some(32.0));
        assert_eq!(parsed.swap_file.as_deref(), Some(r"C:\FastSSD\swap.vhdx"));
    }

    #[test]
    fn creates_wsl2_section_when_missing_or_empty() {
        assert_eq!(update_wslconfig_memory("", 10), "[wsl2]\nmemory=10GB\n");
        let only_exp = "[experimental]\nsparseVhd=true\n";
        let updated = update_wslconfig_memory(only_exp, 10);
        assert_eq!(parse_wslconfig_memory_gib(&updated), Some(10.0));
        assert!(updated.contains("sparseVhd=true"));
    }

    #[test]
    fn build_info_flags_overallocated_wsl_and_tight_commit() {
        let sample = HostMemorySample {
            total_phys: (15.914 * GIB) as u64,
            avail_phys: 5 * GIB_U64,
            commit_limit: 18 * GIB_U64,
            commit_avail: 8 * GIB_U64,
        };
        let high = ParsedWslConfig { memory_gib: Some(12.0), swap_gib: Some(24.0), swap_file: Some(r"C:\WSL_AI\swap.vhdx".into()) };
        let info = build_info(sample, Some(8 * GIB_U64), Path::new(r"C:\Users\u\.wslconfig"), high, Some(100 * GIB_U64));
        assert_eq!(info.recommended_gib, 10);
        assert_eq!(info.status, "too_high");
        assert!(info.commit_tight);
        assert_eq!(info.swap_drive_free_gib, Some(100.0));

        let ok_sample = HostMemorySample { commit_limit: 32 * GIB_U64, ..sample };
        let opt = ParsedWslConfig { memory_gib: Some(10.0), swap_gib: Some(24.0), swap_file: None };
        let ok_info = build_info(ok_sample, Some(8 * GIB_U64), Path::new(r"C:\Users\u\.wslconfig"), opt, None);
        assert_eq!(ok_info.status, "optimal");
        assert!(!ok_info.commit_tight);
    }
}
