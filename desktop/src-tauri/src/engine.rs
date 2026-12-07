//! Starts and stops the Quintessentia engine (`quintessentia.py serve …`) and keeps its log.
//!
//! Windows: the engine runs inside WSL (`wsl.exe --exec bash -c …`), where CUDA works.
//! Linux:   the engine runs directly.
//! Stopping is graceful first: SIGINT (like Ctrl+C, the engine frees VRAM itself), then SIGTERM,
//! and only then a hard kill.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::State;

const MAX_LINES: usize = 3000;
const PID_MARK: &str = "QDESKTOP_PID:";

/// Script run by bash inside WSL. $1 = repo folder, the rest = engine arguments.
/// Python is found in the same order as launch_quintessentia_ui.sh.
const WSL_SCRIPT: &str = r#"
repo="${1/#\~/$HOME}"; explicit_python="$2"; shift 2
cd "$repo" 2>/dev/null || { echo "[desktop] engine folder not found: $repo"; exit 2; }
PY=""
if [ -n "$explicit_python" ]; then
  [ -x "$explicit_python" ] || { echo "[desktop] configured Python not found: $explicit_python"; exit 3; }
  PY="$explicit_python"
fi
for c in "$QUINTESSENTIA_PYTHON" "$QUINTESSENTIA_VENV/bin/python" ./.venv/bin/python ./ai_venv/bin/python "$HOME/ai_venv/bin/python"; do
  [ -n "$PY" ] && break
  if [ -n "$c" ] && [ -x "$c" ]; then PY="$c"; break; fi
done
[ -z "$PY" ] && PY="$(command -v python3 || command -v python)"
[ -z "$PY" ] && { echo "[desktop] python not found"; exit 3; }
shown=""; mask=0
for a in "$@"; do
  if [ "$mask" = 1 ]; then shown="$shown <api-key>"; mask=0
  elif [ "$a" = "--api-key" ]; then shown="$shown $a"; mask=1
  else shown="$shown $a"; fi
done
echo "[desktop] $PY quintessentia.py$shown"
echo "QDESKTOP_PID:$$"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
exec "$PY" -X utf8 -u quintessentia.py "$@"
"#;

#[derive(Default)]
struct Log {
    lines: VecDeque<String>,
    /// Index of `lines[0]` since the app started; lets the window ask only for new lines.
    first: u64,
    /// The line a progress bar keeps rewriting with "\r" (download %, etc.); shown live, not stored.
    progress: String,
    file: Option<std::fs::File>,
    path: Option<String>,
}

impl Log {
    fn push(&mut self, line: String) {
        if let Some(file) = self.file.as_mut() {
            let _ = writeln!(file, "{line}");
            let _ = file.flush();
        }
        self.lines.push_back(line);
        while self.lines.len() > MAX_LINES {
            self.lines.pop_front();
            self.first += 1;
        }
    }
}

pub(crate) fn proc_log_file(state: &Proc, path: &std::path::Path) -> Result<(), String> {
    let file = std::fs::OpenOptions::new().create_new(true).write(true).open(path).map_err(|e| e.to_string())?;
    let mut l = state.log.lock().map_err(|e| e.to_string())?;
    l.file = Some(file);
    l.path = Some(path.display().to_string());
    Ok(())
}

pub(crate) fn proc_log_file_rotate(state: &Proc, path: &std::path::Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    // Close any previous handle before rotating so Windows allows rename.
    if let Ok(mut l) = state.log.lock() {
        l.file = None;
    }
    if path.exists() {
        let prev = path.with_file_name("engine-prev.log");
        let _ = std::fs::remove_file(&prev);
        let _ = std::fs::rename(path, &prev);
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    let mut l = state.log.lock().map_err(|e| e.to_string())?;
    l.file = Some(file);
    l.path = Some(path.display().to_string());
    Ok(())
}

struct Running {
    child: Child,
    /// PID inside Linux (WSL or native), learned from the script's first line.
    pid: Arc<Mutex<Option<u32>>>,
    wsl_distro: Option<String>,
    started_at: u64,
    run_id: String,
    log_start: u64,
}

/// One supervised process with its log: the engine, or a one-off job (model download / prepare).
#[derive(Default)]
pub struct Proc {
    running: Mutex<Option<Running>>,
    log: Arc<Mutex<Log>>,
}

/// The engine (`serve`).
#[derive(Default)]
pub struct EngineProc(pub Proc);

/// A long one-off command with live output (download, prepare). One at a time.
#[derive(Default)]
pub struct JobProc(pub Proc);

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartArgs {
    /// Arguments after `quintessentia.py`, exactly as built by buildArgv (same as the TUI).
    argv: Vec<String>,
    /// "wsl" or "native".
    mode: String,
    wsl_distro: Option<String>,
    /// Engine folder inside WSL, e.g. ~/quintessentia
    wsl_repo: Option<String>,
    /// Engine folder for native mode.
    root: Option<String>,
    /// Python for native mode.
    python: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStatus {
    pub(crate) running: bool,
    pid: Option<u32>,
    pub(crate) exit_code: Option<i32>,
    started_at: Option<u64>,
    run_id: Option<String>,
    log_start: Option<u64>,
    log_path: Option<String>,
}

#[derive(Serialize)]
pub struct LogChunk {
    lines: Vec<String>,
    next: u64,
    progress: String,
}

fn now_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

/// Reads one output stream into the shared log. "\n" ends a line; "\r" (progress bars) only
/// updates the live progress line, so a download does not flood the log with thousands of lines.
fn pump<R: Read + Send + 'static>(src: R, log: Arc<Mutex<Log>>, pid: Arc<Mutex<Option<u32>>>) {
    thread::spawn(move || {
        let mut reader = BufReader::new(src);
        let mut cur: Vec<u8> = Vec::new();
        let mut after_cr = false;
        let mut chunk = [0u8; 4096];
        loop {
            let n = match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            for &b in &chunk[..n] {
                // A CRLF is one complete line. A bare CR followed by text replaces
                // the progress line. Do not discard Python's Windows CRLF output.
                if after_cr && b != b'\n' {
                    cur.clear();
                    after_cr = false;
                }
                match b {
                    b'\n' => {
                        let line = String::from_utf8_lossy(&cur).to_string();
                        cur.clear();
                        if let Some(rest) = line.strip_prefix(PID_MARK) {
                            if let (Ok(p), Ok(mut slot)) = (rest.trim().parse::<u32>(), pid.lock()) {
                                *slot = Some(p);
                            }
                            if let Ok(mut l) = log.lock() { l.progress.clear(); }
                            after_cr = false;
                            continue;
                        }
                        if let Ok(mut l) = log.lock() {
                            l.push(line);
                            l.progress.clear();
                        }
                        after_cr = false;
                    }
                    b'\r' => {
                        if !cur.is_empty() {
                            if let Ok(mut l) = log.lock() {
                                l.progress = String::from_utf8_lossy(&cur).to_string();
                            }
                        }
                        after_cr = true;
                    }
                    _ => cur.push(b),
                }
            }
        }
        if !cur.is_empty() {
            if let Ok(mut l) = log.lock() {
                l.push(String::from_utf8_lossy(&cur).to_string());
                l.progress.clear();
            }
        }
    });
}

fn find_native_root(explicit: Option<&str>) -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(r) = explicit.map(str::trim).filter(|r| !r.is_empty()) {
        let root = PathBuf::from(r);
        return if root.join("quintessentia.py").is_file() { Ok(root) }
            else { Err(format!("configured engine folder not found: {r}. Repair it on First launch or select another folder.")) };
    }
    if let Some(r) = std::env::var_os("QUINTESSENTIA_ROOT") {
        candidates.push(PathBuf::from(r));
    }
    if let Ok(exe) = std::env::current_exe() {
        candidates.extend(exe.ancestors().skip(1).map(|p| p.to_path_buf()));
    }
    // The usual place on Linux (and the WSL mode's default): ~/quintessentia.
    if !cfg!(windows) {
        if let Some(h) = std::env::var_os("HOME") {
            candidates.push(PathBuf::from(h).join("quintessentia"));
        }
    }
    candidates
        .into_iter()
        .find(|c| c.join("quintessentia.py").is_file())
        .ok_or_else(|| "engine folder not found: set it on the Server tab".to_string())
}

fn find_native_python(explicit: Option<&str>, root: &std::path::Path) -> Result<PathBuf, String> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit.map(str::trim).filter(|p| !p.is_empty()) {
        let path = PathBuf::from(p);
        if path.components().count() > 1 && !path.is_file() {
            return Err(format!("configured Python not found: {p}. Repair the engine on First launch."));
        }
        return Ok(path);
    }
    if let Some(p) = std::env::var_os("QUINTESSENTIA_PYTHON") {
        c.push(PathBuf::from(p));
    }
    if cfg!(windows) {
        c.push(root.join(".venv").join("Scripts").join("python.exe"));
    } else {
        c.push(root.join(".venv").join("bin").join("python"));
        c.push(root.join("ai_venv").join("bin").join("python"));
        if let Some(h) = std::env::var_os("HOME") {
            c.push(PathBuf::from(h).join("ai_venv").join("bin").join("python"));
        }
    }
    Ok(c.into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "python" } else { "python3" })))
}

/// `wsl.exe` for one distro; an empty name means the default distro (no `-d`).
fn wsl(distro: &str) -> Command {
    let mut c = Command::new("wsl.exe");
    if !distro.trim().is_empty() {
        c.args(["-d", distro.trim()]);
    }
    c
}

/// Builds `quintessentia.py <argv>` for WSL or native. Returns (command, WSL distro if any, label).
fn build_command(args: &StartArgs) -> Result<(Command, Option<String>, String), String> {
    let (mut cmd, distro, shown) = if args.mode == "wsl" {
        let distro = args.wsl_distro.clone().unwrap_or_default().trim().to_string();
        let repo = args.wsl_repo.clone().filter(|r| !r.trim().is_empty()).unwrap_or_else(|| "~/quintessentia".into());
        let mut c = wsl(&distro);
        // --exec: no default shell in between, every argument reaches bash unchanged.
        c.args(["--exec", "bash", "-c", WSL_SCRIPT, "bash", &repo, args.python.as_deref().unwrap_or("")]);
        c.args(&args.argv);
        let label = if distro.is_empty() { "default".to_string() } else { distro.clone() };
        (c, Some(distro), format!("WSL {label}: {repo}"))
    } else {
        let root = find_native_root(args.root.as_deref())?;
        let py = find_native_python(args.python.as_deref(), &root)?;
        let mut c = Command::new(&py);
        c.arg("-X").arg("utf8").arg("-u").arg(root.join("quintessentia.py")).args(&args.argv);
        c.current_dir(&root)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("PYTHONUTF8", "1");
        (c, None, format!("{} {}", py.display(), root.display()))
    };
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    no_window(&mut cmd);
    Ok((cmd, distro, shown))
}

#[derive(Serialize)]
pub struct RunOnce {
    code: Option<i32>,
    stdout: String,
    stderr: String,
    timed_out: bool,
}

fn read_all<R: Read + Send + 'static>(src: Option<R>) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = src {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    })
}

/// Runs a short CLI command (`models --json`, `doctor`, …) and returns its output.
/// Async so the window stays responsive; killed after `timeout_s` (including its Linux PID inside WSL).
#[tauri::command]
pub async fn engine_run_once(args: StartArgs, timeout_s: Option<u64>) -> Result<RunOnce, String> {
    tauri::async_runtime::spawn_blocking(move || run_once_blocking(args, timeout_s))
        .await
        .map_err(|e| e.to_string())?
}

fn run_once_blocking(args: StartArgs, timeout_s: Option<u64>) -> Result<RunOnce, String> {
    let (mut cmd, distro, _) = build_command(&args)?;
    let mut child = cmd.spawn().map_err(|e| format!("cannot start: {e}"))?;
    let linux_pid: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));
    let pid_slot = linux_pid.clone();
    let out_stream = child.stdout.take();
    let out = thread::spawn(move || {
        let mut kept: Vec<String> = Vec::new();
        if let Some(s) = out_stream {
            let mut reader = BufReader::new(s);
            let mut line_buf = Vec::new();
            while let Ok(n) = reader.read_until(b'\n', &mut line_buf) {
                if n == 0 {
                    break;
                }
                while matches!(line_buf.last(), Some(b'\n' | b'\r')) {
                    line_buf.pop();
                }
                let line = String::from_utf8_lossy(&line_buf).to_string();
                line_buf.clear();
                if let Some(rest) = line.strip_prefix(PID_MARK) {
                    if let (Ok(p), Ok(mut slot)) = (rest.trim().parse::<u32>(), pid_slot.lock()) {
                        *slot = Some(p);
                    }
                    continue;
                }
                if line.starts_with("[desktop] ") {
                    continue;
                }
                kept.push(line);
            }
        }
        kept.join("\n")
    });
    let err = read_all(child.stderr.take());
    let limit = Duration::from_secs(timeout_s.unwrap_or(60));
    let t0 = Instant::now();
    let mut timed_out = false;
    let code = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s.code(),
            Ok(None) if t0.elapsed() > limit => {
                timed_out = true;
                if let Some(d) = &distro {
                    if let Some(pid) = linux_pid.lock().ok().and_then(|p| *p) {
                        let mut k = wsl(d);
                        k.args(["--exec", "kill", "-KILL", &pid.to_string()])
                            .stdin(Stdio::null())
                            .stdout(Stdio::null())
                            .stderr(Stdio::null());
                        no_window(&mut k);
                        let _ = k.status();
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(e.to_string()),
        }
    };
    let stdout = out.join().unwrap_or_default();
    let stderr = String::from_utf8_lossy(&err.join().unwrap_or_default()).to_string();
    Ok(RunOnce { code, stdout, stderr, timed_out })
}

/// Opens the Desktop's engine log folder in the system file manager.
#[tauri::command]
pub fn open_logs_dir(app: tauri::AppHandle) -> Result<String, String> {
    use tauri::Manager;
    let dir = app.path().app_local_data_dir().map_err(|e| e.to_string())?.join("logs");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let shown = dir.display().to_string();
    #[cfg(windows)]
    {
        Command::new("explorer.exe").arg(&dir).spawn().map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open").arg(&dir).spawn().map_err(|e| e.to_string())?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open").arg(&dir).spawn().map_err(|e| e.to_string())?;
    }
    Ok(shown)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeleteModelArgs {
    model_name: String,
    mode: String,
    wsl_distro: Option<String>,
    wsl_repo: Option<String>,
    root: Option<String>,
    models_dir: Option<String>,
}

fn validate_model_folder_name(name: &str) -> Result<&str, String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('.')
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err("Invalid model folder name".into());
    }
    Ok(trimmed)
}

fn resolve_native_models_root(root: &std::path::Path, explicit_models_dir: Option<&str>) -> PathBuf {
    if let Some(m) = explicit_models_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(m);
    }
    if let Ok(raw) = std::fs::read_to_string(root.join("quintessentia.install.json")) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(m) = val.get("models_dir").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                return PathBuf::from(m);
            }
        }
    }
    root.join("models")
}

fn delete_native_model_dir(models_root: &std::path::Path, model_name: &str) -> Result<String, String> {
    let safe_name = validate_model_folder_name(model_name)?;
    let canon_root = std::fs::canonicalize(models_root).map_err(|e| format!("Models folder unavailable: {e}"))?;
    let target = canon_root.join(safe_name);
    let canon_target = std::fs::canonicalize(&target).map_err(|e| format!("Model folder not found: {e}"))?;
    if !canon_target.starts_with(&canon_root) || canon_target == canon_root || !canon_target.is_dir() {
        return Err("Refusing to delete path outside the model library".into());
    }
    std::fs::remove_dir_all(&canon_target).map_err(|e| format!("Cannot delete model folder: {e}"))?;
    Ok(canon_target.display().to_string())
}

const WSL_DELETE_MODEL_SCRIPT: &str = r#"
set -eu
repo="${1/#\~/$HOME}"; explicit_models="$2"; name="$3"
models="$explicit_models"
if [ -z "$models" ] && [ -f "$repo/quintessentia.install.json" ]; then
  models="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("models_dir",""))' "$repo/quintessentia.install.json" 2>/dev/null || true)"
fi
if [ -z "$models" ]; then models="$repo/models"; fi
models="${models/#\~/$HOME}"
root_real="$(realpath -e -- "$models")"
target_real="$(realpath -e -- "$root_real/$name")"
case "$target_real" in
  "$root_real"/*) ;;
  *) echo "Refusing to delete outside models dir" >&2; exit 2 ;;
esac
[ -d "$target_real" ] || { echo "Model folder not found" >&2; exit 3; }
rm -rf -- "$target_real"
printf '%s\n' "$target_real"
"#;

/// Safely deletes one local model folder inside the active engine's model library.
#[tauri::command]
pub async fn model_delete(state: State<'_, EngineProc>, args: DeleteModelArgs) -> Result<String, String> {
    let safe_name = validate_model_folder_name(&args.model_name)?.to_string();
    if proc_status(&state.0)?.running {
        return Err("Stop the engine before deleting a model".into());
    }
    if args.mode == "wsl" {
        if !cfg!(windows) {
            return Err("WSL is only available on Windows".into());
        }
        let distro = args.wsl_distro.unwrap_or_default();
        let repo = args.wsl_repo.filter(|r| !r.trim().is_empty()).unwrap_or_else(|| "~/quintessentia".into());
        let models = args.models_dir.unwrap_or_default();
        let mut cmd = wsl(&distro);
        cmd.args(["--exec", "bash", "-c", WSL_DELETE_MODEL_SCRIPT, "bash", &repo, &models, &safe_name])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        no_window(&mut cmd);
        let out = cmd.output().map_err(|e| format!("Cannot run WSL delete: {e}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        return Ok(String::from_utf8_lossy(&out.stdout).trim().to_string());
    }
    let root = find_native_root(args.root.as_deref())?;
    let models_root = resolve_native_models_root(&root, args.models_dir.as_deref());
    delete_native_model_dir(&models_root, &safe_name)
}

#[tauri::command]
pub fn engine_start(app: tauri::AppHandle, state: State<'_, EngineProc>, args: StartArgs) -> Result<String, String> {
    use tauri::Manager;
    if let Ok(base) = app.path().app_local_data_dir() {
        let log_path = base.join("logs").join("engine-last.log");
        let _ = proc_log_file_rotate(&state.0, &log_path);
    }
    proc_start(&state.0, args, "the engine is already running")
}

/// Starts a long one-off command (download / prepare) with live output.
#[tauri::command]
pub fn job_start(state: State<'_, JobProc>, args: StartArgs) -> Result<String, String> {
    if let Ok(mut l) = state.0.log.lock() {
        l.progress.clear();
    }
    proc_start(&state.0, args, "another job is still running")
}

#[tauri::command]
pub async fn job_stop(state: State<'_, JobProc>) -> Result<(), String> {
    proc_stop(&state.0)
}

#[tauri::command]
pub fn job_status(state: State<'_, JobProc>) -> Result<EngineStatus, String> {
    proc_status(&state.0)
}

#[tauri::command]
pub fn job_logs(state: State<'_, JobProc>, since: u64) -> Result<LogChunk, String> {
    proc_logs(&state.0, since)
}

fn proc_start(state: &Proc, args: StartArgs, busy_msg: &str) -> Result<String, String> {
    let (cmd, distro, shown) = build_command(&args)?;
    proc_start_command(state, cmd, distro, shown, busy_msg)
}

pub(crate) fn proc_start_command(state: &Proc, mut cmd: Command, distro: Option<String>, shown: String, busy_msg: &str) -> Result<String, String> {
    let mut guard = state.running.lock().map_err(|e| e.to_string())?;
    if let Some(r) = guard.as_mut() {
        if r.child.try_wait().map_err(|e| e.to_string())?.is_none() {
            return Err(busy_msg.into());
        }
    }

    let pid = Arc::new(Mutex::new(None));
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    no_window(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("cannot start the engine: {e}"))?;
    let log_start = {
        let mut l = state.log.lock().map_err(|e| e.to_string())?;
        let start = l.first + l.lines.len() as u64;
        l.push(format!("[desktop] starting: {shown}"));
        start
    };
    if distro.is_none() {
        *pid.lock().map_err(|e| e.to_string())? = Some(child.id());
    }
    if let Some(out) = child.stdout.take() {
        pump(out, state.log.clone(), pid.clone());
    }
    if let Some(err) = child.stderr.take() {
        pump(err, state.log.clone(), pid.clone());
    }
    *guard = Some(Running { child, pid, wsl_distro: distro, started_at: now_s(), run_id: uuid::Uuid::new_v4().to_string(), log_start });
    Ok(shown)
}

/// Sends a signal to the engine's Linux process (inside WSL or native).
fn signal(r: &Running, sig: &str) {
    let Some(pid) = r.pid.lock().ok().and_then(|p| *p) else { return };
    let pid = pid.to_string();
    let mut cmd = match &r.wsl_distro {
        Some(d) => {
            let mut c = wsl(d);
            c.args(["--exec", "kill", sig, &pid]);
            c
        }
        None if cfg!(unix) => {
            let mut c = Command::new("kill");
            c.args([sig, &pid]);
            c
        }
        None => return, // native Windows: only the hard kill below is available
    };
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    no_window(&mut cmd);
    let _ = cmd.status();
}

fn wait_exit(r: &mut Running, limit: Duration) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < limit {
        if matches!(r.child.try_wait(), Ok(Some(_))) {
            return true;
        }
        thread::sleep(Duration::from_millis(200));
    }
    false
}

fn stop_running(r: &mut Running, log: &Arc<Mutex<Log>>) {
    let note = |s: &str| {
        if let Ok(mut l) = log.lock() {
            l.push(format!("[desktop] {s}"));
        }
    };
    if matches!(r.child.try_wait(), Ok(Some(_))) {
        return;
    }
    note("stopping: SIGINT");
    signal(r, "-INT");
    if wait_exit(r, Duration::from_secs(8)) {
        return;
    }
    note("still running: SIGTERM");
    signal(r, "-TERM");
    if wait_exit(r, Duration::from_secs(5)) {
        return;
    }
    note("still running: SIGKILL");
    signal(r, "-KILL");
    if !wait_exit(r, Duration::from_secs(2)) {
        let _ = r.child.kill();
        let _ = r.child.wait();
    }
}

/// Async: stopping can take seconds and must not freeze the window.
#[tauri::command]
pub async fn engine_stop(state: State<'_, EngineProc>) -> Result<(), String> {
    proc_stop(&state.0)
}

fn proc_stop(state: &Proc) -> Result<(), String> {
    let mut guard = state.running.lock().map_err(|e| e.to_string())?;
    if let Some(r) = guard.as_mut() {
        stop_running(r, &state.log);
    }
    Ok(())
}

#[tauri::command]
pub fn engine_status(state: State<'_, EngineProc>) -> Result<EngineStatus, String> {
    proc_status(&state.0)
}

pub(crate) fn proc_status(state: &Proc) -> Result<EngineStatus, String> {
    let mut guard = state.running.lock().map_err(|e| e.to_string())?;
    let log_path = state.log.lock().ok().and_then(|l| l.path.clone());
    Ok(match guard.as_mut() {
        None => EngineStatus { running: false, pid: None, exit_code: None, started_at: None, run_id: None, log_start: None, log_path },
        Some(r) => {
            let exited = r.child.try_wait().ok().flatten();
            EngineStatus {
                running: exited.is_none(),
                pid: r.pid.lock().ok().and_then(|p| *p),
                exit_code: exited.and_then(|s| s.code()),
                started_at: Some(r.started_at),
                run_id: Some(r.run_id.clone()),
                log_start: Some(r.log_start),
                log_path,
            }
        }
    })
}

/// Lines after index `since`; the window keeps `next` and asks again.
#[tauri::command]
pub fn engine_logs(state: State<'_, EngineProc>, since: u64) -> Result<LogChunk, String> {
    proc_logs(&state.0, since)
}

pub(crate) fn proc_logs(state: &Proc, since: u64) -> Result<LogChunk, String> {
    let l = state.log.lock().map_err(|e| e.to_string())?;
    let start = since.max(l.first);
    let skip = (start - l.first) as usize;
    let lines: Vec<String> = l.lines.iter().skip(skip).cloned().collect();
    Ok(LogChunk { next: l.first + l.lines.len() as u64, lines, progress: l.progress.clone() })
}

#[derive(Serialize)]
pub struct WslDistros {
    list: Vec<String>,
    default: Option<String>,
}

fn wsl_default_from_listing(list: &[String], verbose: &str) -> Option<String> {
    let line = verbose.lines().find_map(|l| l.trim().strip_prefix('*').map(str::trim))?;
    // Match a known complete name, not localized column labels or the running state.
    list.iter().filter(|name| line.strip_prefix(name.as_str()).is_some_and(|tail| tail.starts_with(char::is_whitespace)))
        .max_by_key(|name| name.len()).cloned()
}

fn decode_wsl_utf16_lines(bytes: &[u8]) -> Vec<String> {
    let units: Vec<u16> = bytes.chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect();
    String::from_utf16_lossy(&units)
        .lines()
        .map(|l| l.trim().trim_matches('\u{feff}').to_string())
        .filter(|l| !l.is_empty() && !l.starts_with("docker-desktop"))
        .collect()
}

/// Checks host metadata (`wsl.exe --list --running`) without booting a stopped WSL2 VM.
pub(crate) fn wsl_distro_is_running(distro: &str) -> bool {
    if !cfg!(windows) {
        return false;
    }
    let run = |args: &[&str]| -> Option<Vec<u8>> {
        let mut c = Command::new("wsl.exe");
        c.args(args).stdin(Stdio::null()).stderr(Stdio::null());
        no_window(&mut c);
        c.output().ok().filter(|o| o.status.success()).map(|o| o.stdout)
    };
    let running = run(&["--list", "--running", "-q"])
        .map(|b| decode_wsl_utf16_lines(&b))
        .unwrap_or_default();
    if running.is_empty() {
        return false;
    }
    let wanted = distro.trim();
    if !wanted.is_empty() {
        return running.iter().any(|r| r.eq_ignore_ascii_case(wanted));
    }
    // Empty name = default distro: resolve its name from metadata without starting the VM.
    let all = run(&["-l", "-q"]).map(|b| decode_wsl_utf16_lines(&b)).unwrap_or_default();
    let default_name = run(&["--list", "--verbose"]).and_then(|b| {
        let units: Vec<u16> = b.chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect();
        wsl_default_from_listing(&all, &String::from_utf16_lossy(&units))
    });
    match default_name {
        Some(def) => running.iter().any(|r| r.eq_ignore_ascii_case(&def)),
        None => false,
    }
}

/// Installed WSL distributions (Docker's internal ones left out) and the default one.
/// Empty on Linux or when WSL is not installed.
#[tauri::command]
pub async fn wsl_distros() -> WslDistros {
    if !cfg!(windows) {
        return WslDistros { list: vec![], default: None };
    }
    let run = |args: &[&str]| -> Option<Vec<u8>> {
        let mut c = Command::new("wsl.exe");
        c.args(args).stdin(Stdio::null()).stderr(Stdio::null());
        no_window(&mut c);
        c.output().ok().filter(|o| o.status.success()).map(|o| o.stdout)
    };
    // `wsl -l -q` answers in UTF-16LE.
    let list: Vec<String> = run(&["-l", "-q"])
        .map(|b| decode_wsl_utf16_lines(&b))
        .unwrap_or_default();
    // Listing metadata must never boot WSL while the user is running native Windows.
    let default = run(&["--list", "--verbose"]).and_then(|b| {
        let units: Vec<u16> = b.chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect();
        wsl_default_from_listing(&list, &String::from_utf16_lossy(&units))
    });
    WslDistros { list, default }
}

#[derive(Serialize)]
pub struct PortStatus {
    /// Nothing holds the port on this OS (Windows side when the engine runs in WSL).
    host_free: bool,
    /// Nothing listens on the port inside WSL (None when not checked / native mode).
    wsl_free: Option<bool>,
}

/// Where a port is taken. On Windows a `netsh portproxy` may hold the port forever while
/// nobody listens in WSL: that is not a conflict for an engine started inside WSL.
/// Never boots a stopped WSL2 VM just to probe a port.
#[tauri::command]
pub async fn port_status(port: u16, wsl_distro: Option<String>) -> PortStatus {
    let host_free = std::net::TcpListener::bind(("127.0.0.1", port)).is_ok();
    // Some("") = the default distro; None = do not look inside WSL.
    let wsl_free = wsl_distro.and_then(|d| {
        if !cfg!(windows) {
            return None;
        }
        if !wsl_distro_is_running(&d) {
            return Some(true);
        }
        let mut c = wsl(&d);
        // `ss` prints a line only if something listens on that TCP port.
        c.args(["--exec", "sh", "-c", &format!("ss -Hltn 'sport = :{port}' | grep -q . && echo busy || echo free")]);
        c.stdin(Stdio::null()).stderr(Stdio::null());
        no_window(&mut c);
        Some(match c.output() {
            Ok(o) => !String::from_utf8_lossy(&o.stdout).contains("busy"),
            Err(_) => true,
        })
    });
    PortStatus { host_free, wsl_free }
}

/// Called when the app exits: the engine (and a running job) must not keep holding VRAM, RAM or the disk.
pub fn stop_on_exit(state: &Proc) {
    let _ = proc_stop(state);
}

/// Installer only: after cooperative cancellation, stop its owned process tree.
/// On Windows uv may still be fetching Python before the Python cancel loop exists.
pub(crate) fn stop_installation(state: &Proc) -> Result<(), String> {
    let mut guard = state.running.lock().map_err(|e| e.to_string())?;
    if let Some(r) = guard.as_mut() {
        if matches!(r.child.try_wait(), Ok(Some(_))) { return Ok(()); }
        if cfg!(windows) && r.wsl_distro.is_none() {
            let mut cmd = Command::new("taskkill.exe");
            cmd.args(["/PID", &r.child.id().to_string(), "/T", "/F"]);
            cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            no_window(&mut cmd);
            let _ = cmd.status();
            if !wait_exit(r, Duration::from_secs(5)) {
                return Err("Installer did not stop; wait for it before retrying".into());
            }
        } else {
            stop_running(r, &state.log);
        }
    }
    Ok(())
}

#[cfg(test)]
mod launch_tests {
    use super::*;
    use std::path::Path;
    #[test]
    fn default_wsl_distribution_is_metadata_only_and_localization_independent() {
        let names = vec!["Ubuntu".into(), "Ubuntu Dev".into()];
        assert_eq!(wsl_default_from_listing(&names, "  NAME STATE VERSION\n* Ubuntu Dev    Stopped    2\n  Ubuntu Running 2"), Some("Ubuntu Dev".into()));
        assert_eq!(wsl_default_from_listing(&names, "ИМЯ СОСТОЯНИЕ ВЕРСИЯ\n* Ubuntu    Остановлена    2"), Some("Ubuntu".into()));
        assert_eq!(wsl_default_from_listing(&names, "* UbuntuX Stopped 2"), None);
    }
    #[test]
    fn installer_stop_allows_retry_and_gives_each_job_its_own_log_cursor() {
        let state = Proc::default();
        let mut long = if cfg!(windows) { let mut c=Command::new("cmd.exe"); c.args(["/d", "/c", "ping -n 30 127.0.0.1 >nul"]); c }
            else { let mut c=Command::new("sh"); c.args(["-c", "exec sleep 30"]); c };
        long.stdin(Stdio::null());
        proc_start_command(&state, long, None, "owned cancellation fixture".into(), "busy").unwrap();
        let first = proc_status(&state).unwrap();
        assert!(first.running);
        stop_installation(&state).unwrap();
        assert!(!proc_status(&state).unwrap().running);
        let mut retry = if cfg!(windows) { let mut c=Command::new("cmd.exe"); c.args(["/d", "/c", "echo retry-ok"]); c }
            else { let mut c=Command::new("sh"); c.args(["-c", "echo retry-ok"]); c };
        retry.stdin(Stdio::null());
        proc_start_command(&state, retry, None, "owned retry fixture".into(), "busy").unwrap();
        let second = proc_status(&state).unwrap();
        assert_ne!(first.run_id, second.run_id);
        assert!(second.log_start.unwrap() > first.log_start.unwrap());
        for _ in 0..100 { if !proc_status(&state).unwrap().running { break; } thread::sleep(Duration::from_millis(20)); }
        assert_eq!(proc_status(&state).unwrap().exit_code, Some(0));
        let lines = proc_logs(&state, second.log_start.unwrap()).unwrap().lines;
        assert!(!lines.iter().any(|s| s.contains("cancellation fixture")));
    }
    #[test]
    fn windows_crlf_lines_and_bare_cr_progress_remain_distinct() {
        struct ByteReader(std::io::Cursor<Vec<u8>>);
        impl Read for ByteReader {
            fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
                // Force CR/LF and multibyte UTF-8 to cross read boundaries.
                self.0.read(&mut output[..1])
            }
        }
        let log = Arc::new(Mutex::new(Log::default()));
        let pid = Arc::new(Mutex::new(None));
        pump(ByteReader(std::io::Cursor::new("готово\r\n10%\r20%\r\nQDESKTOP_PID:42\r\nfinal\n".as_bytes().to_vec())), log.clone(), pid.clone());
        for _ in 0..200 {
            if log.lock().unwrap().lines.back().is_some_and(|s| s == "final") { break; }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(log.lock().unwrap().lines.iter().cloned().collect::<Vec<_>>(), ["готово", "20%", "final"]);
        assert_eq!(*pid.lock().unwrap(), Some(42));
        assert!(log.lock().unwrap().progress.is_empty());
    }
    #[test]
    fn explicit_missing_root_never_falls_back_to_a_different_engine() {
        assert!(find_native_root(Some("missing-explicit-engine-folder")).unwrap_err().contains("configured engine"));
    }
    #[test]
    fn explicit_missing_interpreter_never_falls_back_to_system_python() {
        assert!(find_native_python(Some("missing-interpreter-folder/python"), Path::new(".")).unwrap_err().contains("configured Python"));
        assert_eq!(find_native_python(Some("python3"), Path::new(".")).unwrap(), PathBuf::from("python3"));
    }
    #[test]
    fn engine_log_rotates_and_flushes_to_disk() {
        let dir = std::env::temp_dir().join(format!("q-engine-log-{}", uuid::Uuid::new_v4()));
        let last = dir.join("engine-last.log");
        let prev = dir.join("engine-prev.log");
        let state = Proc::default();
        proc_log_file_rotate(&state, &last).unwrap();
        state.log.lock().unwrap().push("first run line".into());
        assert_eq!(proc_status(&state).unwrap().log_path.as_deref(), Some(last.to_string_lossy().as_ref()));
        assert!(std::fs::read_to_string(&last).unwrap().contains("first run line"));
        proc_log_file_rotate(&state, &last).unwrap();
        state.log.lock().unwrap().push("second run line".into());
        assert!(std::fs::read_to_string(&prev).unwrap().contains("first run line"));
        assert!(std::fs::read_to_string(&last).unwrap().contains("second run line"));
        // Drop handle before removing temp directory on Windows.
        state.log.lock().unwrap().file = None;
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn model_delete_rejects_traversal_and_deletes_only_direct_model_folder() {
        for bad in ["", ".", "..", "../escape", "a/b", r"a\b", ".hidden"] {
            assert!(validate_model_folder_name(bad).is_err(), "expected reject for {bad:?}");
        }
        let dir = std::env::temp_dir().join(format!("q-models-del-{}", uuid::Uuid::new_v4()));
        let victim = dir.join("TinyModel-135M");
        let keep = dir.join("OtherModel");
        std::fs::create_dir_all(&victim).unwrap();
        std::fs::create_dir_all(&keep).unwrap();
        std::fs::write(victim.join("weights.bin"), b"abc").unwrap();
        delete_native_model_dir(&dir, "TinyModel-135M").unwrap();
        assert!(!victim.exists());
        assert!(keep.is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
