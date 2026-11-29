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
        return Err("Text file exceeds 2 MiB; read a smaller file".into());
    }
    fs::read_to_string(path).map_err(|e| format!("Cannot read UTF-8 text: {e}"))
}

fn atomic_text(path: &Path, content: &str) -> Result<(), String> {
    if content.len() > MAX_TEXT { return Err("Text exceeds 2 MiB".into()); }
    let parent = path.parent().ok_or("Invalid target")?;
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let tmp = parent.join(format!(".quint-{}.tmp", uuid::Uuid::new_v4()));
    fs::write(&tmp, content).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| { let _=fs::remove_file(&tmp); e.to_string() })
}

fn search(root: &Path, query: &str, limit: usize) -> Result<Value, String> {
    if query.is_empty() { return Err("Search query is empty".into()); }
    let mut stack=vec![root.to_path_buf()]; let mut hits=Vec::new(); let mut visited=0;
    while let Some(dir)=stack.pop() {
        for item in fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
            let kind=item.file_type().map_err(|e| e.to_string())?;
            if kind.is_symlink() { continue; }
            let name=item.file_name().to_string_lossy().to_string();
            if kind.is_dir() {
                if ![".git","node_modules","target",".venv","__pycache__",".quintessentia-trash"].contains(&name.as_str()) {
                    stack.push(item.path());
                }
            } else if kind.is_file() {
                visited+=1;
                if visited>5000 { return Ok(json!({"matches":hits,"truncated":true,"files_scanned":visited-1})); }
                if let Ok(text)=read_text(&item.path()) {
                    for (line,value) in text.lines().enumerate() {
                        if value.contains(query) {
                            hits.push(json!({"path":item.path().strip_prefix(root).unwrap_or(&item.path()).to_string_lossy(),"line":line+1,"text":value.chars().take(500).collect::<String>()}));
                            if hits.len()>=limit { return Ok(json!({"matches":hits,"truncated":true,"files_scanned":visited})); }
                        }
                    }
                }
            }
        }
    }
    Ok(json!({"matches":hits,"truncated":false,"files_scanned":visited}))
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
            let dir=resolve(&root,args.get("path").and_then(Value::as_str).unwrap_or("."),false)?;
            let entries:Vec<_>=fs::read_dir(dir).map_err(|e|e.to_string())?.take(501).filter_map(Result::ok).map(|entry|json!({"name":entry.file_name().to_string_lossy(),"directory":entry.file_type().map(|t|t.is_dir()).unwrap_or(false)})).collect();
            Ok(json!({"truncated":entries.len()>500,"entries":entries.into_iter().take(500).collect::<Vec<_>>()}))
        }
        "read_file" => {let p=resolve(&root,text_arg(args,"path")?,false)?;Ok(json!({"path":p.to_string_lossy(),"text":read_text(&p)?}))}
        "write_file" => {let p=resolve(&root,text_arg(args,"path")?,true)?;atomic_text(&p,text_arg(args,"content")?)?;Ok(json!({"written":p.to_string_lossy()}))}
        "edit_file" => {
            let p=resolve(&root,text_arg(args,"path")?,false)?;let old=text_arg(args,"old_text")?;let new=text_arg(args,"new_text")?;
            if old.is_empty(){return Err("old_text cannot be empty".into());}
            let content=read_text(&p)?;let count=content.matches(old).count();
            if count!=1 {return Err(format!("Expected exactly one match, found {count}; file was not changed"));}
            atomic_text(&p,&content.replacen(old,new,1))?;Ok(json!({"edited":p.to_string_lossy(),"replacements":1}))
        }
        "create_directory" => {let p=resolve(&root,text_arg(args,"path")?,true)?;fs::create_dir_all(&p).map_err(|e|e.to_string())?;Ok(json!({"created":p.to_string_lossy()}))}
        "delete_file" => {
            let p=resolve(&root,text_arg(args,"path")?,false)?;if !p.is_file(){return Err("Only individual files can be moved to trash".into());}
            let trash=resolve(&root,&format!(".quintessentia-trash/{}",uuid::Uuid::new_v4()),true)?;
            fs::create_dir_all(&trash).map_err(|e|e.to_string())?;
            let dest=trash.join(p.file_name().ok_or("Invalid file name")?);fs::rename(&p,&dest).map_err(|e|e.to_string())?;
            Ok(json!({"trashed":p.to_string_lossy(),"restore_from":dest.to_string_lossy()}))
        }
        "search_files"=>search(&root,text_arg(args,"query")?,100),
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

#[tauri::command]
pub fn workspace_skills(path: String) -> Result<Value,String> {
    let root=workspace(&path)?;let mut skills=Vec::new();
    for entry in fs::read_dir(&root).map_err(|e|e.to_string())?.take(200).flatten() {
        let p=entry.path();let skill=if p.is_dir(){p.join("SKILL.md")}else{p.clone()};
        if skill.file_name().is_some_and(|n|n=="SKILL.md") && skill.is_file() {
            let valid=resolve(&root,&skill.to_string_lossy(),false)?;
            skills.push(json!({"name":entry.file_name().to_string_lossy(),"path":valid.to_string_lossy(),"content":read_text(&valid)?}));
        }
    }
    Ok(json!({"skills":skills}))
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
    #[cfg(unix)]
    #[test]
    fn symlink_cannot_escape_workspace() {
        let root=std::env::temp_dir().join(format!("quint-tools-{}",uuid::Uuid::new_v4()));fs::create_dir(&root).unwrap();
        std::os::unix::fs::symlink("/tmp",root.join("escape")).unwrap();
        assert!(resolve(&workspace(root.to_str().unwrap()).unwrap(),"escape/secret.txt",true).is_err());
        fs::remove_file(root.join("escape")).unwrap();fs::remove_dir(root).unwrap();
    }
}
