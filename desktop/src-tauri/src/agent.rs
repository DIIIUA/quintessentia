//! Workspace tools. The model never receives access to the approval commands.
//! Each execution consumes an exact, expiring grant issued by the trusted UI.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager};

const MAX_TEXT: usize = 2 * 1024 * 1024;
const MAX_SLICE_FILE: u64 = 16 * 1024 * 1024;
const IGNORED_DIRS: &[&str] = &[
    ".git", "node_modules", "target", ".venv", "venv", "__pycache__",
    ".quintessentia-trash", "dist", "build", ".pytest_cache", ".next",
];

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolRequest {
    pub run_id: String,
    pub workspace: String,
    pub tool: String,
    pub arguments: Value,
}

struct Grant { signature: String, issued: Instant }
#[derive(Default)]
struct Runtime {
    grants: Mutex<HashMap<String, Grant>>,
    cancelled: Mutex<HashSet<String>>,
    children: Mutex<HashMap<String, Arc<Mutex<Child>>>>,
}
#[derive(Default)]
pub struct AgentState(Arc<Runtime>);

fn signature(request: &ToolRequest) -> Result<String, String> {
    let mut bound = request.clone();
    bound.workspace = workspace(&request.workspace)?.to_string_lossy().into_owned();
    serde_json::to_string(&bound).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn agent_authorize(request: ToolRequest, state: tauri::State<'_, AgentState>) -> Result<String, String> {
    workspace(&request.workspace)?;
    let token = uuid::Uuid::new_v4().to_string();
    let mut grants = state.0.grants.lock().map_err(|e| e.to_string())?;
    grants.retain(|_, grant| grant.issued.elapsed() < Duration::from_secs(300));
    grants.insert(token.clone(), Grant { signature: signature(&request)?, issued: Instant::now() });
    Ok(token)
}

#[tauri::command]
pub fn agent_begin(run_id: String, state: tauri::State<'_, AgentState>) -> Result<(), String> {
    if state.0.children.lock().map_err(|e| e.to_string())?.contains_key(&run_id) {
        return Err("Previous command is still stopping".into());
    }
    state.0.cancelled.lock().map_err(|e| e.to_string())?.remove(&run_id);
    Ok(())
}

fn terminate(child: &mut Child) {
    if matches!(child.try_wait(),Ok(Some(_))){return;}
    let pid = child.id();
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill.exe").args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(0x08000000).stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
    #[cfg(unix)]
    { let _ = Command::new("kill").args(["-KILL", "--", &format!("-{pid}")]).status(); }
    let _ = child.kill();
    let _ = child.wait();
}

#[tauri::command]
pub fn agent_cancel(run_id: String, state: tauri::State<'_, AgentState>) -> Result<(), String> {
    state.0.cancelled.lock().map_err(|e| e.to_string())?.insert(run_id.clone());
    let child = state.0.children.lock().map_err(|e| e.to_string())?.get(&run_id).cloned();
    if let Some(child) = child { let mut locked=child.lock().map_err(|e| e.to_string())?; terminate(&mut locked); }
    Ok(())
}

pub fn stop_all(state: &AgentState) {
    if let Ok(children) = state.0.children.lock() {
        for child in children.values() { if let Ok(mut child) = child.lock() { terminate(&mut child); } }
    }
}

pub fn workspace(value: &str) -> Result<PathBuf, String> {
    if value.trim().is_empty() { return Err("Choose a working folder first".into()); }
    let root = fs::canonicalize(value).map_err(|e| format!("Working folder: {e}"))?;
    if !root.is_dir() { return Err("Working folder must be a directory".into()); }
    Ok(root)
}

pub fn resolve(root: &Path, value: &str, missing: bool) -> Result<PathBuf, String> {
    let path = Path::new(value);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err("Parent traversal is not allowed in workspace tools".into());
    }
    let target = if path.is_absolute() { path.to_path_buf() } else { root.join(path) };
    let mut ancestor = target.clone();
    let mut tail = Vec::new();
    while !ancestor.exists() {
        if !missing { return Err(format!("File does not exist: {value}")); }
        tail.push(ancestor.file_name().ok_or("Invalid path")?.to_os_string());
        if !ancestor.pop() { return Err("Invalid path".into()); }
    }
    let mut canonical = fs::canonicalize(&ancestor).map_err(|e| e.to_string())?;
    if !canonical.starts_with(root) { return Err("Path is outside the working folder".into()); }
    for part in tail.into_iter().rev() { canonical.push(part); }
    Ok(canonical)
}

fn text_arg<'a>(args: &'a Value, name: &str) -> Result<&'a str, String> {
    args.get(name).and_then(Value::as_str).ok_or_else(|| format!("Missing string: {name}"))
}

fn read_text(path: &Path) -> Result<String, String> {
    if fs::metadata(path).map_err(|e| e.to_string())?.len() > MAX_TEXT as u64 {
        return Err("Text file exceeds 2 MiB; pass start_line/end_line to read a slice".into());
    }
    fs::read_to_string(path).map_err(|e| format!("Cannot read UTF-8 text: {e}"))
}

fn read_file_sliced(path: &Path, start_line: Option<usize>, end_line: Option<usize>, line_numbers: bool) -> Result<Value, String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    let is_sliced = start_line.is_some() || end_line.is_some();
    let max_bytes = if is_sliced { MAX_SLICE_FILE } else { MAX_TEXT as u64 };
    if meta.len() > max_bytes {
        return Err(if is_sliced {
            "File exceeds 16 MiB even for sliced reading".into()
        } else {
            "Text file exceeds 2 MiB; pass start_line and end_line to read a slice".into()
        });
    }
    let full = fs::read_to_string(path).map_err(|e| format!("Cannot read UTF-8 text: {e}"))?;
    let lines: Vec<&str> = full.lines().collect();
    let total_lines = lines.len();
    if !is_sliced && !line_numbers {
        return Ok(json!({
            "path": path.to_string_lossy(),
            "text": full,
            "total_lines": total_lines,
            "start_line": if total_lines == 0 { 0 } else { 1 },
            "end_line": total_lines,
            "truncated": false
        }));
    }
    let s = start_line.unwrap_or(1).max(1);
    let e = end_line.unwrap_or(total_lines).max(s);
    if total_lines == 0 || s > total_lines {
        return Ok(json!({
            "path": path.to_string_lossy(),
            "text": "",
            "total_lines": total_lines,
            "start_line": s,
            "end_line": s.saturating_sub(1),
            "truncated": false
        }));
    }
    let clamped_end = e.min(total_lines);
    let mut out = String::new();
    let mut actual_end = s - 1;
    let mut truncated = false;
    for idx in (s - 1)..clamped_end {
        let piece = if line_numbers {
            format!("{:>5}: {}\n", idx + 1, lines[idx])
        } else {
            format!("{}\n", lines[idx])
        };
        if out.len() + piece.len() > MAX_TEXT {
            truncated = true;
            break;
        }
        out.push_str(&piece);
        actual_end = idx + 1;
    }
    Ok(json!({
        "path": path.to_string_lossy(),
        "text": out,
        "total_lines": total_lines,
        "start_line": s,
        "end_line": actual_end,
        "truncated": truncated || clamped_end < total_lines
    }))
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let s: Vec<char> = text.to_ascii_lowercase().chars().collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star, mut match_si) = (None::<usize>, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            pi += 1;
            match_si = si;
        } else if let Some(st) = star {
            pi = st + 1;
            match_si += 1;
            si = match_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn matches_glob(pattern: &str, rel_path: &str, file_name: &str) -> bool {
    let norm = rel_path.replace('\\', "/");
    let pat = pattern.trim().replace('\\', "/");
    if pat.is_empty() || pat == "*" {
        return true;
    }
    if pat.contains('/') {
        glob_match(&pat, &norm)
    } else {
        glob_match(&pat, file_name) || glob_match(&pat, &norm)
    }
}

fn list_dir_recursive(root: &Path, dir: &Path, max_depth: usize, limit: usize) -> Result<Value, String> {
    let mut entries = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(dir.to_path_buf(), 1)];
    let mut truncated = false;
    while let Some((cur, depth)) = stack.pop() {
        let mut items: Vec<_> = fs::read_dir(&cur).map_err(|e| e.to_string())?.filter_map(Result::ok).collect();
        items.sort_by_key(|e| e.file_name());
        for item in items {
            let Ok(ft) = item.file_type() else { continue };
            let name = item.file_name().to_string_lossy().to_string();
            let is_dir = ft.is_dir();
            if depth > 1 && is_dir && IGNORED_DIRS.contains(&name.as_str()) {
                continue;
            }
            let rel = item.path().strip_prefix(root).unwrap_or(&item.path()).to_string_lossy().replace('\\', "/");
            let size = if is_dir { None } else { item.metadata().ok().map(|m| m.len()) };
            entries.push(json!({
                "name": if max_depth > 1 { rel } else { name.clone() },
                "directory": is_dir,
                "size": size
            }));
            if entries.len() >= limit {
                truncated = true;
                break;
            }
            if is_dir && !ft.is_symlink() && depth < max_depth && !IGNORED_DIRS.contains(&name.as_str()) {
                stack.push((item.path(), depth + 1));
            }
        }
        if truncated {
            break;
        }
    }
    Ok(json!({"truncated": truncated, "entries": entries}))
}

fn find_files(root: &Path, start_dir: &Path, pattern: &str, limit: usize) -> Result<Value, String> {
    if pattern.trim().is_empty() {
        return Err("File search pattern is empty".into());
    }
    let mut stack = vec![start_dir.to_path_buf()];
    let mut files = Vec::new();
    let mut visited = 0usize;
    while let Some(dir) = stack.pop() {
        let Ok(read) = fs::read_dir(&dir) else { continue };
        let mut items: Vec<_> = read.flatten().collect();
        items.sort_by_key(|e| e.file_name());
        for item in items {
            let Ok(kind) = item.file_type() else { continue };
            if kind.is_symlink() { continue; }
            let name = item.file_name().to_string_lossy().to_string();
            if kind.is_dir() {
                if !IGNORED_DIRS.contains(&name.as_str()) {
                    stack.push(item.path());
                }
            } else if kind.is_file() {
                visited += 1;
                if visited > 15000 {
                    return Ok(json!({"files": files, "truncated": true, "files_scanned": visited - 1}));
                }
                let rel = item.path().strip_prefix(root).unwrap_or(&item.path()).to_string_lossy().replace('\\', "/");
                if matches_glob(pattern, &rel, &name) {
                    let size = item.metadata().ok().map(|m| m.len()).unwrap_or(0);
                    files.push(json!({"path": rel, "size": size}));
                    if files.len() >= limit {
                        return Ok(json!({"files": files, "truncated": true, "files_scanned": visited}));
                    }
                }
            }
        }
    }
    Ok(json!({"files": files, "truncated": false, "files_scanned": visited}))
}

fn run_git_readonly(root: &Path, args: &[&str]) -> Result<Value, String> {
    let mut cmd = Command::new("git");
    cmd.args(args).current_dir(root).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd.spawn().map_err(|e| format!("git unavailable: {e}"))?;
    let started = Instant::now();
    let mut out_pipe = child.stdout.take().ok_or("git stdout unavailable")?;
    let mut err_pipe = child.stderr.take().ok_or("git stderr unavailable")?;
    let out_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.by_ref().take(512 * 1024 + 1).read_to_end(&mut buf);
        buf
    });
    let err_h = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.by_ref().take(64 * 1024).read_to_end(&mut buf);
        buf
    });
    let status = loop {
        if started.elapsed() > Duration::from_secs(15) {
            terminate(&mut child);
            return Err("git command timed out after 15s".into());
        }
        if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
            break st;
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    let mut stdout = out_h.join().unwrap_or_default();
    let truncated = stdout.len() > 512 * 1024;
    stdout.truncate(512 * 1024);
    let stderr = err_h.join().unwrap_or_default();
    Ok(json!({
        "exit_code": status.code(),
        "stdout": String::from_utf8_lossy(&stdout),
        "stderr": String::from_utf8_lossy(&stderr),
        "truncated": truncated
    }))
}

fn atomic_text(path: &Path, content: &str) -> Result<(), String> {
    if content.len() > MAX_TEXT { return Err("Text exceeds 2 MiB".into()); }
    let parent = path.parent().ok_or("Invalid target")?;
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let tmp = parent.join(format!(".quint-{}.tmp", uuid::Uuid::new_v4()));
    fs::write(&tmp, content).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| { let _=fs::remove_file(&tmp); e.to_string() })
}

fn search(root: &Path, start_dir: &Path, query: &str, glob_pat: Option<&str>, case_insensitive: bool, limit: usize) -> Result<Value, String> {
    if query.is_empty() { return Err("Search query is empty".into()); }
    let needle = if case_insensitive { query.to_lowercase() } else { query.to_string() };
    let mut stack = vec![start_dir.to_path_buf()];
    let mut hits = Vec::new();
    let mut visited = 0usize;
    while let Some(dir) = stack.pop() {
        for item in fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
            let kind = item.file_type().map_err(|e| e.to_string())?;
            if kind.is_symlink() { continue; }
            let name = item.file_name().to_string_lossy().to_string();
            if kind.is_dir() {
                if !IGNORED_DIRS.contains(&name.as_str()) {
                    stack.push(item.path());
                }
            } else if kind.is_file() {
                let rel = item.path().strip_prefix(root).unwrap_or(&item.path()).to_string_lossy().replace('\\', "/");
                if let Some(pat) = glob_pat {
                    if !matches_glob(pat, &rel, &name) {
                        continue;
                    }
                }
                visited += 1;
                if visited > 5000 { return Ok(json!({"matches": hits, "truncated": true, "files_scanned": visited - 1})); }
                if let Ok(text) = read_text(&item.path()) {
                    for (line, value) in text.lines().enumerate() {
                        let matched = if case_insensitive {
                            value.to_lowercase().contains(&needle)
                        } else {
                            value.contains(&needle)
                        };
                        if matched {
                            hits.push(json!({"path": rel, "line": line + 1, "text": value.chars().take(500).collect::<String>()}));
                            if hits.len() >= limit { return Ok(json!({"matches": hits, "truncated": true, "files_scanned": visited})); }
                        }
                    }
                }
            }
        }
    }
    Ok(json!({"matches": hits, "truncated": false, "files_scanned": visited}))
}

fn capture(mut stream: impl Read + Send + 'static, app: tauri::AppHandle, run: String, channel: &'static str) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut saved=Vec::new();let mut buffer=[0u8;4096];
        while let Ok(count)=stream.read(&mut buffer) {
            if count==0 {break;}
            let available=MAX_TEXT.saturating_sub(saved.len());
            let chunk=&buffer[..count.min(available)];saved.extend_from_slice(chunk);
            if !chunk.is_empty() { let _=app.emit("agent-output",json!({"runId":run,"channel":channel,"text":String::from_utf8_lossy(chunk)})); }
        }
        String::from_utf8_lossy(&saved).into_owned()
    })
}

fn shell(request: &ToolRequest, root: &Path, runtime: &Runtime, app: &tauri::AppHandle) -> Result<Value,String> {
    let line=text_arg(&request.arguments,"command")?;
    let timeout=request.arguments.get("timeout_s").and_then(Value::as_u64).unwrap_or(60).clamp(1,3600);
    let mut command=if cfg!(windows) {
        let mut c=Command::new("powershell.exe");c.args(["-NoProfile","-NonInteractive","-Command",line]);c
    } else {let mut c=Command::new("bash");c.args(["-lc",line]);c};
    #[cfg(windows)] { use std::os::windows::process::CommandExt;command.creation_flags(0x08000000); }
    #[cfg(unix)] { use std::os::unix::process::CommandExt;command.process_group(0); }
    let mut child=command.current_dir(root).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e|e.to_string())?;
    let stdout=capture(child.stdout.take().ok_or("stdout unavailable")?,app.clone(),request.run_id.clone(),"stdout");
    let stderr=capture(child.stderr.take().ok_or("stderr unavailable")?,app.clone(),request.run_id.clone(),"stderr");
    let child=Arc::new(Mutex::new(child));
    runtime.children.lock().map_err(|e|e.to_string())?.insert(request.run_id.clone(),child.clone());
    let started=Instant::now();let mut reason=None;
    let status=loop {
        let cancelled=runtime.cancelled.lock().map_err(|e|e.to_string())?.contains(&request.run_id);
        if cancelled || started.elapsed()>Duration::from_secs(timeout) {
            reason=Some(if cancelled {"cancelled"} else {"timeout"});
            let mut c=child.lock().map_err(|e|e.to_string())?;terminate(&mut c);break c.try_wait().map_err(|e|e.to_string())?;
        }
        if let Some(code)=child.lock().map_err(|e|e.to_string())?.try_wait().map_err(|e|e.to_string())? {break Some(code);}
        std::thread::sleep(Duration::from_millis(40));
    };
    runtime.children.lock().map_err(|e|e.to_string())?.remove(&request.run_id);
    Ok(json!({"exit_code":status.and_then(|c|c.code()),"stdout":stdout.join().unwrap_or_default(),"stderr":stderr.join().unwrap_or_default(),"stop_reason":reason,"output_limit_bytes":MAX_TEXT}))
}

fn execute(request: ToolRequest, runtime: Arc<Runtime>, app: tauri::AppHandle) -> Result<Value,String> {
    if runtime.cancelled.lock().map_err(|e|e.to_string())?.contains(&request.run_id) {return Err("Run cancelled".into());}
    let root=workspace(&request.workspace)?;let args=&request.arguments;
    match request.tool.as_str() {
        "list_directory" => {
            let dir = resolve(&root, args.get("path").and_then(Value::as_str).unwrap_or("."), false)?;
            let depth = args.get("depth").and_then(Value::as_u64).unwrap_or(1).clamp(1, 4) as usize;
            list_dir_recursive(&root, &dir, depth, 500)
        }
        "read_file" => {
            let p = resolve(&root, text_arg(args, "path")?, false)?;
            let start_line = args.get("start_line").and_then(Value::as_u64).map(|v| v as usize);
            let end_line = args.get("end_line").and_then(Value::as_u64).map(|v| v as usize);
            let line_numbers = args.get("line_numbers").and_then(Value::as_bool).unwrap_or(false);
            read_file_sliced(&p, start_line, end_line, line_numbers)
        }
        "file_info" => {
            let p = resolve(&root, text_arg(args, "path")?, true)?;
            if !p.exists() {
                Ok(json!({"path": p.to_string_lossy(), "exists": false}))
            } else {
                let meta = fs::metadata(&p).map_err(|e| e.to_string())?;
                let is_dir = meta.is_dir();
                let lines = if !is_dir && meta.len() <= MAX_TEXT as u64 {
                    fs::read_to_string(&p).ok().map(|s| s.lines().count())
                } else { None };
                let modified_ms = meta.modified().ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_millis() as u64);
                Ok(json!({
                    "path": p.to_string_lossy(),
                    "exists": true,
                    "directory": is_dir,
                    "size": meta.len(),
                    "lines": lines,
                    "modified_ms": modified_ms
                }))
            }
        }
        "write_file" => {let p=resolve(&root,text_arg(args,"path")?,true)?;atomic_text(&p,text_arg(args,"content")?)?;Ok(json!({"written":p.to_string_lossy()}))}
        "edit_file" => {
            let p=resolve(&root,text_arg(args,"path")?,false)?;let old=text_arg(args,"old_text")?;let new=text_arg(args,"new_text")?;
            if old.is_empty(){return Err("old_text cannot be empty".into());}
            let content=read_text(&p)?;let count=content.matches(old).count();
            if count!=1 {return Err(format!("Expected exactly one match, found {count}; file was not changed"));}
            atomic_text(&p,&content.replacen(old,new,1))?;Ok(json!({"edited":p.to_string_lossy(),"replacements":1}))
        }
        "move_file" => {
            let from = resolve(&root, text_arg(args, "from")?, false)?;
            let to = resolve(&root, text_arg(args, "to")?, true)?;
            let overwrite = args.get("overwrite").and_then(Value::as_bool).unwrap_or(false);
            if !from.is_file() { return Err("Only individual files can be moved or renamed".into()); }
            if to.exists() && !overwrite { return Err(format!("Destination already exists: {}", to.to_string_lossy())); }
            if let Some(parent) = to.parent() { fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
            fs::rename(&from, &to).map_err(|e| e.to_string())?;
            Ok(json!({"moved_from": from.to_string_lossy(), "moved_to": to.to_string_lossy()}))
        }
        "create_directory" => {let p=resolve(&root,text_arg(args,"path")?,true)?;fs::create_dir_all(&p).map_err(|e|e.to_string())?;Ok(json!({"created":p.to_string_lossy()}))}
        "delete_file" => {
            let p=resolve(&root,text_arg(args,"path")?,false)?;if !p.is_file(){return Err("Only individual files can be moved to trash".into());}
            let trash=resolve(&root,&format!(".quintessentia-trash/{}",uuid::Uuid::new_v4()),true)?;
            fs::create_dir_all(&trash).map_err(|e|e.to_string())?;
            let dest=trash.join(p.file_name().ok_or("Invalid file name")?);fs::rename(&p,&dest).map_err(|e|e.to_string())?;
            Ok(json!({"trashed":p.to_string_lossy(),"restore_from":dest.to_string_lossy()}))
        }
        "search_files" => {
            let dir = resolve(&root, args.get("path").and_then(Value::as_str).unwrap_or("."), false)?;
            let glob_pat = args.get("glob").and_then(Value::as_str);
            let ci = args.get("case_insensitive").and_then(Value::as_bool).unwrap_or(false);
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(100).clamp(1, 300) as usize;
            search(&root, &dir, text_arg(args, "query")?, glob_pat, ci, limit)
        }
        "find_files" => {
            let dir = resolve(&root, args.get("path").and_then(Value::as_str).unwrap_or("."), false)?;
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(200).clamp(1, 500) as usize;
            find_files(&root, &dir, text_arg(args, "pattern")?, limit)
        }
        "git_status" => run_git_readonly(&root, &["status", "--porcelain=v1", "-b"]),
        "git_diff" => {
            let staged = args.get("staged").and_then(Value::as_bool).unwrap_or(false);
            let target_path = if let Some(p) = args.get("path").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                let resolved = resolve(&root, p, false)?;
                Some(resolved.strip_prefix(&root).unwrap_or(&resolved).to_string_lossy().replace('\\', "/"))
            } else { None };
            let mut g_args: Vec<String> = vec!["diff".into(), "--no-color".into()];
            if staged { g_args.push("--cached".into()); }
            if let Some(rel) = target_path {
                g_args.push("--".into());
                g_args.push(rel);
            }
            let refs: Vec<&str> = g_args.iter().map(String::as_str).collect();
            run_git_readonly(&root, &refs)
        }
        "run_shell"=>shell(&request,&root,&runtime,&app),
        "fetch_url"=>crate::http::fetch_text(text_arg(args,"url")?),
        "mcp_call"=>crate::mcp::call(&app.state::<crate::mcp::McpState>(),text_arg(args,"server_id")?,text_arg(args,"name")?,args.get("arguments").cloned().unwrap_or(json!({}))),
        _=>Err(format!("Unknown workspace tool: {}",request.tool)),
    }
}

#[tauri::command]
pub async fn agent_execute(request: ToolRequest, grant: String, state: tauri::State<'_,AgentState>, app: tauri::AppHandle) -> Result<Value,String> {
    consume_grant(&state.0,&request,&grant)?;
    let runtime=state.0.clone();
    tauri::async_runtime::spawn_blocking(move||execute(request,runtime,app)).await.map_err(|e|e.to_string())?
}
fn consume_grant(runtime:&Runtime,request:&ToolRequest,grant:&str)->Result<(),String>{
    let approved=runtime.grants.lock().map_err(|e|e.to_string())?.remove(grant).ok_or("Approval is missing or already consumed")?;
    if approved.issued.elapsed()>Duration::from_secs(300) || approved.signature!=signature(request)? {return Err("Approval expired or arguments changed".into());}Ok(())
}

#[tauri::command]
pub fn workspace_info(path: String) -> Result<Value,String> {
    let root=workspace(&path)?;Ok(json!({"path":root.to_string_lossy(),"exists":true}))
}

fn collect_skills_in_dir(root: &Path, dir: &Path, seen: &mut HashSet<PathBuf>, out: &mut Vec<Value>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.take(200).flatten() {
        let p = entry.path();
        let skill = if p.is_dir() { p.join("SKILL.md") } else { p.clone() };
        if skill.file_name().is_some_and(|n| n == "SKILL.md") && skill.is_file() {
            if let Ok(valid) = resolve(root, &skill.to_string_lossy(), false) {
                if seen.insert(valid.clone()) {
                    if let Ok(content) = read_text(&valid) {
                        let name = if p.is_dir() {
                            entry.file_name().to_string_lossy().into_owned()
                        } else {
                            valid.parent().and_then(|pp| pp.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "SKILL.md".into())
                        };
                        out.push(json!({"name": name, "path": valid.to_string_lossy(), "content": content}));
                    }
                }
            }
        }
    }
}

#[tauri::command]
pub fn workspace_skills(path: String) -> Result<Value, String> {
    let root = workspace(&path)?;
    let mut skills = Vec::new();
    let mut seen = HashSet::new();
    for rel in [".", "skills", ".claude/skills", ".codex/skills", ".agents/skills", ".agent/skills"] {
        let candidate = root.join(rel);
        if candidate.is_dir() {
            collect_skills_in_dir(&root, &candidate, &mut seen, &mut skills);
        }
    }
    Ok(json!({"skills": skills}))
}

/// Read-only declarative scan of a plugin directory (Quintessentia, Claude Code, Codex, Antigravity).
/// Never executes any hooks, scripts, or binaries; returns raw declarative text + detected unsupported files.
#[tauri::command]
pub fn workspace_scan_plugin(path: String) -> Result<Value, String> {
    let root = workspace(&path)?;
    let mut files: Vec<Value> = Vec::new();
    let mut unsupported_paths: Vec<String> = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.clone(), 0)];
    let mut scanned = 0usize;
    while let Some((dir, depth)) = stack.pop() {
        if depth > 4 { continue; }
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() { continue; }
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if ft.is_dir() {
                if ["node_modules", "target", ".venv", "__pycache__", ".git"].contains(&name.as_str()) {
                    continue;
                }
                stack.push((p, depth + 1));
                continue;
            }
            if !ft.is_file() { continue; }
            scanned += 1;
            if scanned > 400 { break; }
            let rel = p.strip_prefix(&root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
            let low = rel.to_ascii_lowercase();
            let is_declarative = low == "plugin.json"
                || low == ".claude-plugin/plugin.json"
                || low == ".mcp.json"
                || low == "mcp.json"
                || low == "mcp_config.json"
                || low == "config.toml"
                || low == "quintessentia-plugin.json"
                || low == "agents.md"
                || low == "claude.md"
                || low.ends_with("/skill.md")
                || low == "skill.md"
                || (low.starts_with("rules/") && low.ends_with(".md"))
                || (low.starts_with("commands/") && low.ends_with(".md"));
            let is_unsupported = low.starts_with("hooks/")
                || low == "hooks.json"
                || low.starts_with("scripts/")
                || low.starts_with("bin/")
                || low.ends_with(".sh")
                || low.ends_with(".ps1")
                || low.ends_with(".cmd")
                || low.ends_with(".bat")
                || low.ends_with(".py")
                || low.ends_with(".js")
                || low.ends_with(".ts");
            if is_declarative {
                if let Ok(content) = read_text(&p) {
                    files.push(json!({"path": rel, "content": content}));
                }
            } else if is_unsupported {
                unsupported_paths.push(rel);
            }
        }
    }
    Ok(json!({
        "root": root.to_string_lossy(),
        "name": root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "plugin".into()),
        "files": files,
        "unsupported_paths": unsupported_paths
    }))
}

#[tauri::command]
pub fn workspace_browse(path: String, subpath: Option<String>, depth: Option<u64>) -> Result<Value, String> {
    let root = workspace(&path)?;
    let target = resolve(&root, subpath.as_deref().unwrap_or("."), false)?;
    if target.is_file() {
        return read_file_sliced(&target, Some(1), Some(400), true);
    }
    list_dir_recursive(&root, &target, depth.unwrap_or(2).clamp(1, 3) as usize, 300)
}

#[tauri::command]
pub fn workspace_trash_list(path: String) -> Result<Value, String> {
    let root = workspace(&path)?;
    let trash_root = root.join(".quintessentia-trash");
    if !trash_root.is_dir() {
        return Ok(json!({"items": []}));
    }
    let mut items = Vec::new();
    for entry in fs::read_dir(&trash_root).map_err(|e| e.to_string())?.flatten() {
        let id = entry.file_name().to_string_lossy().into_owned();
        if entry.path().is_dir() {
            if let Ok(sub) = fs::read_dir(entry.path()) {
                for f in sub.flatten() {
                    if f.path().is_file() {
                        let size = f.metadata().ok().map(|m| m.len()).unwrap_or(0);
                        let rel = f.path().strip_prefix(&root).unwrap_or(&f.path()).to_string_lossy().replace('\\', "/");
                        items.push(json!({
                            "id": id,
                            "name": f.file_name().to_string_lossy(),
                            "trash_path": rel,
                            "size": size
                        }));
                    }
                }
            }
        }
    }
    Ok(json!({"items": items}))
}

#[tauri::command]
pub fn workspace_trash_restore(path: String, trash_path: String, restore_to: String) -> Result<Value, String> {
    let root = workspace(&path)?;
    let src = resolve(&root, &trash_path, false)?;
    let trash_dir = root.join(".quintessentia-trash");
    if !src.starts_with(&trash_dir) || !src.is_file() {
        return Err("Can only restore files located inside .quintessentia-trash".into());
    }
    let dst = resolve(&root, &restore_to, true)?;
    if dst.exists() {
        return Err(format!("Target already exists: {}", dst.to_string_lossy()));
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::rename(&src, &dst).map_err(|e| e.to_string())?;
    if let Some(parent) = src.parent() {
        if parent != trash_dir {
            let _ = fs::remove_dir(parent);
        }
    }
    Ok(json!({"restored": dst.to_string_lossy()}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]fn grants_cannot_be_replayed_retargeted_or_used_after_expiry(){
        let root=std::env::temp_dir().join(format!("quint-grants-{}",uuid::Uuid::new_v4()));fs::create_dir(&root).unwrap();
        let request=ToolRequest{run_id:"test".into(),workspace:root.to_string_lossy().into_owned(),tool:"read_file".into(),arguments:json!({"path":"a.txt"})};let runtime=Runtime::default();
        for(token,age)in [("once",0),("changed",0),("expired",301)]{runtime.grants.lock().unwrap().insert(token.into(),Grant{signature:signature(&request).unwrap(),issued:Instant::now()-Duration::from_secs(age)});}
        assert!(consume_grant(&runtime,&request,"once").is_ok());assert!(consume_grant(&runtime,&request,"once").is_err());
        let mut changed=request.clone();changed.arguments=json!({"path":"different.txt"});assert!(consume_grant(&runtime,&changed,"changed").is_err());assert!(consume_grant(&runtime,&request,"changed").is_err());assert!(consume_grant(&runtime,&request,"expired").is_err());fs::remove_dir(root).unwrap();
    }
    #[test]
    fn workspace_rejects_parent_escape_and_nonexistent_escape() {
        let root=std::env::temp_dir().join(format!("quint-tools-{}",uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();let canonical=workspace(root.to_str().unwrap()).unwrap();
        assert!(resolve(&canonical,"../outside.txt",true).is_err());
        assert!(resolve(&canonical,"nested/file.txt",true).unwrap().starts_with(&canonical));
        fs::remove_dir(root).unwrap();
    }
    #[test]
    fn sliced_read_find_search_glob_and_nested_skills_work() {
        let root = std::env::temp_dir().join(format!("quint-tools-adv-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join(".claude/skills/my-skill")).unwrap();
        fs::write(root.join("src/app.py"), "line1\nHello World\nline3\nline4\n").unwrap();
        fs::write(root.join("src/readme.md"), "hello markdown\n").unwrap();
        fs::write(root.join(".claude/skills/my-skill/SKILL.md"), "# My Skill\nDo stuff.\n").unwrap();
        let canonical = workspace(root.to_str().unwrap()).unwrap();

        let sliced = read_file_sliced(&canonical.join("src/app.py"), Some(2), Some(3), true).unwrap();
        assert_eq!(sliced["total_lines"], 4);
        assert_eq!(sliced["start_line"], 2);
        assert_eq!(sliced["end_line"], 3);
        assert!(sliced["text"].as_str().unwrap().contains("2: Hello World"));
        assert!(sliced["text"].as_str().unwrap().contains("3: line3"));

        let found = find_files(&canonical, &canonical, "*.py", 50).unwrap();
        assert_eq!(found["files"].as_array().unwrap().len(), 1);
        assert_eq!(found["files"][0]["path"], "src/app.py");

        let hits = search(&canonical, &canonical, "hello", Some("*.py"), true, 50).unwrap();
        assert_eq!(hits["matches"].as_array().unwrap().len(), 1);
        assert_eq!(hits["matches"][0]["line"], 2);

        let skills = workspace_skills(canonical.to_string_lossy().into_owned()).unwrap();
        assert_eq!(skills["skills"].as_array().unwrap().len(), 1);
        assert_eq!(skills["skills"][0]["name"], "my-skill");

        let _ = fs::remove_dir_all(root);
    }
    #[cfg(unix)]
    #[test]
    fn symlink_cannot_escape_workspace() {
        let root=std::env::temp_dir().join(format!("quint-tools-{}",uuid::Uuid::new_v4()));fs::create_dir(&root).unwrap();
        std::os::unix::fs::symlink("/tmp",root.join("escape")).unwrap();
        assert!(resolve(&workspace(root.to_str().unwrap()).unwrap(),"escape/secret.txt",true).is_err());
        fs::remove_file(root.join("escape")).unwrap();fs::remove_dir(root).unwrap();
    }
}
