//! Isolated first-run installation. Runs the bundled, checked uv and engine payload.
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{Manager, State};
use crate::engine;

#[derive(Default)]
pub struct SetupState {
    pub proc: engine::Proc,
    files: Mutex<Option<SetupFiles>>,
    starting: Mutex<bool>,
}
struct SetupFiles { cancel: PathBuf, result: PathBuf, log: PathBuf, mode: String, distro: String }

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupArgs {
    mode: String,
    backend: String,
    wsl_distro: Option<String>,
    models_dir: Option<String>,
}

fn hidden(cmd: &mut Command) {
    #[cfg(windows)]
    { use std::os::windows::process::CommandExt; cmd.creation_flags(0x0800_0000); }
    #[cfg(not(windows))]
    let _ = cmd;
}
fn wsl(distro: &str) -> Command {
    let mut cmd = Command::new("wsl.exe");
    if !distro.is_empty() { cmd.args(["-d", distro]); }
    hidden(&mut cmd);
    cmd
}
fn linux_path(path: &Path, distro: &str) -> Result<String, String> {
    let out = wsl(distro).args(["--exec", "wslpath", "-u"]).arg(path)
        .stdin(Stdio::null()).output().map_err(|e| format!("WSL is unavailable: {e}. Choose native Windows or install WSL."))?;
    if !out.status.success() { return Err(String::from_utf8_lossy(&out.stderr).to_string()); }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}
fn sha256(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new(); let mut buf = [0u8; 65536];
    loop { let n = file.read(&mut buf).map_err(|e| e.to_string())?; if n == 0 { break; } hasher.update(&buf[..n]); }
    Ok(format!("{:x}", hasher.finalize()))
}
fn verify_bundle(bundle: &Path, executable: &str) -> Result<(), String> {
    let raw = std::fs::read(bundle.join("manifest.json")).map_err(|e| format!("Installer payload missing: {e}. Reinstall Desktop."))?;
    let manifest: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    for name in [executable, "bootstrap.py", "engine.zip"] {
        let expected = if name == "engine.zip" { &manifest["engine_sha256"] } else { &manifest["files"][name] };
        if expected.as_str() != Some(sha256(&bundle.join(name))?.as_str()) {
            return Err(format!("Installer checksum mismatch: {name}. Reinstall Desktop."));
        }
    }
    Ok(())
}

fn executable_bytes(bundle: &Path, executable: &str) -> Result<Vec<u8>, String> {
    let stored = std::fs::read(bundle.join(executable)).map_err(|e| e.to_string())?;
    let data = if executable == "uv-linux" {
        stored.strip_prefix(b"QUV1").ok_or("Invalid Linux bootstrap envelope")?.to_vec()
    } else { stored };
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let actual = format!("{:x}", Sha256::digest(&data));
    if manifest["executables"][executable].as_str() != Some(actual.as_str()) {
        return Err(format!("Bootstrap executable checksum mismatch: {executable}"));
    }
    Ok(data)
}

const WSL_SETUP: &str = r#"
set -eu
bundle="$1"; state="$2"; backend="$3"; models="$4"; prefix="${5:-${XDG_DATA_HOME:-$HOME/.local/share}/quintessentia}"
prefix="${prefix/#\~/$HOME}"
mkdir -p "$prefix/tools"
uv_hash="$6"; uv="$prefix/tools/uv-${uv_hash:0:16}"
if ! [ -x "$uv" ] || ! printf '%s  %s\n' "$uv_hash" "$uv" | sha256sum -c --status; then
  tail -c +5 "$bundle/uv-linux" > "$uv.part.$$"
  printf '%s  %s\n' "$uv_hash" "$uv.part.$$" | sha256sum -c --status
  chmod 755 "$uv.part.$$"
  mv -f "$uv.part.$$" "$uv"
fi
export UV_BOOTSTRAP_EXECUTABLE="$uv" UV_PYTHON_INSTALL_DIR="$prefix/python" UV_CACHE_DIR="$prefix/cache" UV_PYTHON_PREFERENCE=only-managed UV_NO_CONFIG=1
echo "QDESKTOP_PID:$$"
set -- --bundle "$bundle" --prefix "$prefix" --backend "$backend" --cancel "$state/cancel" --result "$state/result.json"
if [ -n "$models" ]; then set -- "$@" --models "$models"; fi
exec "$UV_BOOTSTRAP_EXECUTABLE" run --no-project --isolated --python 3.12 "$bundle/bootstrap.py" "$@"
"#;

fn prepare(app: &tauri::AppHandle, args: SetupArgs) -> Result<(Command, Option<String>, SetupFiles), String> {
    let bundle = app.path().resource_dir().map_err(|e| e.to_string())?.join("bootstrap");
    let base = app.path().app_local_data_dir().map_err(|e| e.to_string())?;
    prepare_paths(&bundle, &base, args, None)
}

fn prepare_paths(bundle: &Path, base: &Path, args: SetupArgs, wsl_prefix: Option<&str>) -> Result<(Command, Option<String>, SetupFiles), String> {
    if !["native", "wsl"].contains(&args.mode.as_str()) || !["cpu", "cuda"].contains(&args.backend.as_str()) {
        return Err("Unknown installation target".into());
    }
    if args.mode == "wsl" && !cfg!(windows) { return Err("WSL is a Windows launch target".into()); }
    if std::env::consts::ARCH != "x86_64" { return Err("Managed installation currently requires x86-64. Use an existing engine or remote server.".into()); }
    let exe = if args.mode == "wsl" || !cfg!(windows) { "uv-linux" } else { "uv.exe" };
    verify_bundle(bundle, exe)?;
    let uv_bytes = executable_bytes(bundle, exe)?;
    let uv_hash = format!("{:x}", Sha256::digest(&uv_bytes));
    let state = base.join("setup-runs").join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&state).map_err(|e| e.to_string())?;
    let files = SetupFiles { cancel: state.join("cancel"), result: state.join("result.json"), log: state.join("install.log"), mode: args.mode.clone(), distro: args.wsl_distro.clone().unwrap_or_default() };
    let models = args.models_dir.unwrap_or_default().trim().to_string();
    if args.mode == "wsl" {
        let distro = args.wsl_distro.unwrap_or_default();
        let mut cmd = wsl(&distro);
        cmd.args(["--exec", "bash", "-c", WSL_SETUP, "bash", &linux_path(&bundle, &distro)?, &linux_path(&state, &distro)?, &args.backend, &models, wsl_prefix.unwrap_or(""), &uv_hash]);
        return Ok((cmd, Some(distro), files));
    }
    // Windows Desktop in WSL and Linux Desktop share one Linux engine/cache/library.
    let prefix = if cfg!(windows) { base.join("engine") } else {
        base.parent().ok_or("Local data directory has no parent")?.join("quintessentia")
    };
    let tools = prefix.join("tools");
    std::fs::create_dir_all(&tools).map_err(|e| e.to_string())?;
    let uv = tools.join(format!("uv-{}{}", &uv_hash[..16], if cfg!(windows) { ".exe" } else { "" }));
    if !uv.is_file() || sha256(&uv)? != uv_hash {
        let temporary = state.join(exe);
        std::fs::write(&temporary, &uv_bytes).map_err(|e| e.to_string())?;
        if let Err(error) = std::fs::rename(&temporary, &uv) {
            if !uv.is_file() || sha256(&uv)? != uv_hash { return Err(error.to_string()); }
            let _ = std::fs::remove_file(&temporary);
        }
    }
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?; }
    let mut cmd = Command::new(&uv);
    cmd.args(["run", "--no-project", "--isolated", "--python", "3.12"]).arg(bundle.join("bootstrap.py"))
        .arg("--bundle").arg(&bundle).arg("--prefix").arg(&prefix)
        .args(["--backend", &args.backend]).arg("--cancel").arg(&files.cancel).arg("--result").arg(&files.result)
        .current_dir(&prefix)
        .env("UV_BOOTSTRAP_EXECUTABLE", &uv).env("UV_PYTHON_INSTALL_DIR", prefix.join("python"))
        .env("UV_CACHE_DIR", prefix.join("cache")).env("UV_PYTHON_PREFERENCE", "only-managed").env("UV_NO_CONFIG", "1");
    if !models.is_empty() { cmd.arg("--models").arg(models); }
    hidden(&mut cmd);
    Ok((cmd, None, files))
}

#[tauri::command]
pub async fn setup_start(app: tauri::AppHandle, state: State<'_, SetupState>, args: SetupArgs) -> Result<String, String> {
    {
        let mut starting = state.starting.lock().map_err(|e| e.to_string())?;
        if *starting || engine::proc_status(&state.proc)?.running { return Err("Installation is already running".into()); }
        *starting = true;
    }
    *state.files.lock().map_err(|e| e.to_string())? = None;
    let prepared = tauri::async_runtime::spawn_blocking(move || prepare(&app, args)).await.map_err(|e| e.to_string());
    let result = (|| {
        let (cmd, distro, files) = prepared??;
        engine::proc_log_file(&state.proc, &files.log)?;
        let shown = engine::proc_start_command(&state.proc, cmd, distro, "Preparing the managed engine".into(), "Installation is already running")?;
        *state.files.lock().map_err(|e| e.to_string())? = Some(files);
        Ok(shown)
    })();
    *state.starting.lock().map_err(|e| e.to_string())? = false;
    result
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupStatus { status: engine::EngineStatus, result: Option<serde_json::Value> }
#[tauri::command]
pub fn setup_status(state: State<'_, SetupState>) -> Result<SetupStatus, String> {
    let status = engine::proc_status(&state.proc)?;
    let result = if !status.running && status.exit_code == Some(0) {
        state.files.lock().map_err(|e| e.to_string())?.as_ref().and_then(|f| {
            let mut value: serde_json::Value = serde_json::from_slice(&std::fs::read(&f.result).ok()?).ok()?;
            value["mode"] = f.mode.clone().into(); value["wslDistro"] = f.distro.clone().into(); Some(value)
        })
    } else { None };
    Ok(SetupStatus { status, result })
}
#[tauri::command]
pub fn setup_logs(state: State<'_, SetupState>, since: u64) -> Result<engine::LogChunk, String> { engine::proc_logs(&state.proc, since) }
pub fn cancel(state: &SetupState) -> Result<(), String> {
    if let Some(f) = state.files.lock().map_err(|e| e.to_string())?.as_ref() { std::fs::write(&f.cancel, "cancel").map_err(|e| e.to_string())?; }
    Ok(())
}
#[tauri::command]
pub fn setup_cancel(app: tauri::AppHandle, state: State<'_, SetupState>) -> Result<(), String> {
    let expected = state.files.lock().map_err(|e| e.to_string())?.as_ref().map(|f| f.cancel.clone());
    cancel(&state)?;
    if let Some(expected) = expected {
        std::thread::spawn(move || {
            // The bootstrap normally stops its dependency-install child within 250 ms.
            // Allow it to finish; the fallback also covers uv's initial Python download.
            std::thread::sleep(std::time::Duration::from_secs(3));
            let state = app.state::<SetupState>();
            let files = state.files.lock().ok();
            if files.as_ref().and_then(|f| f.as_ref()).is_some_and(|f| f.cancel == expected) {
                let _ = engine::stop_installation(&state.proc);
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn linux_bootstrap_envelope_restores_the_checked_original() {
        let dir = std::env::temp_dir().join(format!("q-uv-envelope-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let result = (|| {
            let original = b"\x7fELF-original-bootstrap";
            let stored = [b"QUV1".as_slice(), original.as_slice()].concat();
            std::fs::write(dir.join("uv-linux"), &stored).unwrap();
            let manifest = serde_json::json!({"executables":{"uv-linux":format!("{:x}",Sha256::digest(original))}});
            std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
            assert_eq!(executable_bytes(&dir, "uv-linux").unwrap(), original);
            std::fs::write(dir.join("uv-linux"), b"QUV1corrupted").unwrap();
            assert!(executable_bytes(&dir, "uv-linux").unwrap_err().contains("checksum"));
            std::fs::write(dir.join("uv-linux"), original).unwrap();
            assert!(executable_bytes(&dir, "uv-linux").unwrap_err().contains("envelope"));
        })();
        std::fs::remove_dir_all(&dir).unwrap();
        result
    }
    #[test]
    fn rejects_unknown_target_before_reading_resources() {
        let args = SetupArgs { mode: "shell".into(), backend: "cpu".into(), wsl_distro: None, models_dir: None };
        assert!(prepare_paths(Path::new("missing"), Path::new("missing"), args, None).err().unwrap().contains("Unknown"));
    }
    #[test]
    fn missing_payload_never_starts_an_installation() {
        assert!(verify_bundle(Path::new("missing-payload"), "uv").unwrap_err().contains("missing"));
    }
    // Deliberately opt-in: real downloads, subprocess supervision and installed CLI probes.
    // Run with QUINTESSENTIA_SETUP_TEST_DIR, optional QUINTESSENTIA_SETUP_TEST_MODE=wsl.
    #[test]
    #[ignore]
    fn managed_install_end_to_end() {
        let base = PathBuf::from(std::env::var_os("QUINTESSENTIA_SETUP_TEST_DIR").expect("isolated test prefix required"));
        let mode = std::env::var("QUINTESSENTIA_SETUP_TEST_MODE").unwrap_or("native".into());
        let backend = std::env::var("QUINTESSENTIA_SETUP_TEST_BACKEND").unwrap_or("cpu".into());
        let wsl_prefix = if mode == "wsl" { Some("~/.local/share/quintessentia-desktop-install-test") } else { None };
        let args = SetupArgs { mode, backend, wsl_distro: Some("Ubuntu".into()), models_dir: None };
        let bundle = std::env::var_os("QUINTESSENTIA_SETUP_TEST_BUNDLE").map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("bootstrap"));
        let (cmd, distro, files) = prepare_paths(&bundle, &base, args, wsl_prefix).unwrap();
        let proc = engine::Proc::default();
        engine::proc_log_file(&proc, &files.log).unwrap();
        engine::proc_start_command(&proc, cmd, distro, "installation smoke test".into(), "busy").unwrap();
        let started = std::time::Instant::now();
        loop {
            let s = engine::proc_status(&proc).unwrap();
            if !s.running {
                assert_eq!(s.exit_code, Some(0), "{}", serde_json::to_string(&engine::proc_logs(&proc, 0).unwrap()).unwrap());
                break;
            }
            if started.elapsed().as_secs() > 1200 {
                std::fs::write(&files.cancel, "cancel").unwrap();
                engine::stop_on_exit(&proc);
                panic!("installation exceeded test time budget");
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        let result: serde_json::Value = serde_json::from_slice(&std::fs::read(files.result).unwrap()).unwrap();
        assert!(result["python"].as_str().is_some());
        assert_eq!(result["engineSha256"].as_str().unwrap().len(), 64);
    }
}
