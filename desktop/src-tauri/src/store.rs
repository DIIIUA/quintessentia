//! Small file store in the app's data folder: chats, their index, settings.
//! Every write is atomic (temp file + rename), so a crash mid-write never corrupts a chat.
//! "Delete" moves the file to `trash/`, so it can be undone.

use std::fs;
use std::path::PathBuf;

use tauri::Manager;
use std::sync::Mutex;
static WRITES:Mutex<()>=Mutex::new(());

fn root(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?.join("store");
    fs::create_dir_all(dir.join("trash")).map_err(|e| e.to_string())?;
    Ok(dir)
}

/// Only plain names: no folders, no "..", nothing outside the store.
fn safe(name: &str) -> Result<&str, String> {
    let ok = !name.is_empty()
        && name.len() <= 120
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        && !name.starts_with('.');
    if ok { Ok(name) } else { Err(format!("bad name: {name}")) }
}

#[tauri::command]
pub fn store_read(app: tauri::AppHandle, name: String) -> Result<Option<String>, String> {
    let p = root(&app)?.join(safe(&name)?);
    match fs::read_to_string(&p) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

#[tauri::command]
pub fn store_write(app: tauri::AppHandle, name: String, content: String) -> Result<(), String> {
    let _lock=WRITES.lock().map_err(|e|e.to_string())?;
    let dir = root(&app)?;
    let name = safe(&name)?;
    let tmp = dir.join(format!("{name}.{}.tmp",uuid::Uuid::new_v4()));
    fs::write(&tmp, content.as_bytes()).map_err(|e| e.to_string())?;
    fs::rename(&tmp, dir.join(name)).map_err(|e| e.to_string())
}

/// Moves the file to trash/ (kept until `store_purge`), so deleting is reversible.
#[tauri::command]
pub fn store_delete(app: tauri::AppHandle, name: String) -> Result<(), String> {
    let _lock=WRITES.lock().map_err(|e|e.to_string())?;
    let dir = root(&app)?;
    let name = safe(&name)?;
    let src = dir.join(name);
    if src.exists() {
        fs::rename(&src, dir.join("trash").join(name)).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
pub fn store_restore(app: tauri::AppHandle, name: String) -> Result<(), String> {
    let _lock=WRITES.lock().map_err(|e|e.to_string())?;
    let dir = root(&app)?;
    let name = safe(&name)?;
    let src = dir.join("trash").join(name);
    if src.exists() {
        fs::rename(&src, dir.join(name)).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Saves an exported chat (Markdown) into the user's Downloads folder; returns the full path.
/// Never overwrites: "name.md", "name (2).md", …
#[tauri::command]
pub fn export_text(app: tauri::AppHandle, name: String, content: String) -> Result<String, String> {
    let dir = app.path().download_dir().map_err(|e| e.to_string())?;
    let base: String = name
        .chars()
        .map(|c| if c.is_alphanumeric() || " -_.()".contains(c) { c } else { '_' })
        .take(80)
        .collect::<String>()
        .trim()
        .to_string();
    let base = if base.is_empty() { "chat".to_string() } else { base };
    let mut path = dir.join(format!("{base}.md"));
    let mut n = 2;
    while path.exists() {
        path = dir.join(format!("{base} ({n}).md"));
        n += 1;
    }
    fs::write(&path, content.as_bytes()).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

/// Folder shown to the user ("where are my chats").
#[tauri::command]
pub fn store_dir(app: tauri::AppHandle) -> Result<String, String> {
    Ok(root(&app)?.display().to_string())
}

fn backup_root(app:&tauri::AppHandle)->Result<PathBuf,String>{let p=app.path().app_data_dir().map_err(|e|e.to_string())?.join("backups");fs::create_dir_all(&p).map_err(|e|e.to_string())?;Ok(p)}
fn make_backup(app:&tauri::AppHandle,keep:usize)->Result<serde_json::Value,String>{
    make_backup_in(&root(app)?,&backup_root(app)?,keep)
}
fn make_backup_in(source:&std::path::Path,root:&std::path::Path,keep:usize)->Result<serde_json::Value,String>{
    let id=format!("{}-{}",std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e|e.to_string())?.as_millis(),uuid::Uuid::new_v4());
    let pending=root.join(format!(".pending-{id}"));fs::create_dir(&pending).map_err(|e|e.to_string())?;
    let store=pending.join("store");fs::create_dir(&store).map_err(|e|e.to_string())?;
    let mut files=Vec::new();
    for entry in fs::read_dir(source).map_err(|e|e.to_string())?.flatten(){
        let name=entry.file_name().to_string_lossy().to_string();
        if entry.file_type().map_err(|e|e.to_string())?.is_file() && name.ends_with(".json") && safe(&name).is_ok(){
            let bytes=fs::copy(entry.path(),store.join(&name)).map_err(|e|e.to_string())?;files.push(serde_json::json!({"name":name,"bytes":bytes}));
        }
    }
    let manifest=serde_json::json!({"format":"quintessentia-backup-v1","id":id,"files":files});
    fs::write(pending.join("manifest.json"),manifest.to_string()).map_err(|e|e.to_string())?;
    fs::rename(&pending,root.join(&id)).map_err(|e|e.to_string())?;
    let mut snapshots=fs::read_dir(&root).map_err(|e|e.to_string())?.flatten().filter(|e|e.file_type().map(|t|t.is_dir()&&!t.is_symlink()).unwrap_or(false)&&!e.file_name().to_string_lossy().starts_with('.')).collect::<Vec<_>>();
    snapshots.retain(|entry|fs::read_to_string(entry.path().join("manifest.json")).ok().and_then(|text|serde_json::from_str::<serde_json::Value>(&text).ok()).is_some_and(|m|m["format"]=="quintessentia-backup-v1"&&m["id"]==entry.file_name().to_string_lossy().as_ref()));
    snapshots.sort_by_key(|e|e.file_name());snapshots.reverse();
    for old in snapshots.into_iter().skip(keep.clamp(1,100)){
        let path=old.path();let canonical=fs::canonicalize(&path).map_err(|e|e.to_string())?;
        let marker=fs::read_to_string(path.join("manifest.json")).ok().and_then(|s|serde_json::from_str::<serde_json::Value>(&s).ok());
        if canonical.starts_with(fs::canonicalize(&root).map_err(|e|e.to_string())?) && marker.as_ref().is_some_and(|m|m["format"]=="quintessentia-backup-v1"&&m["id"]==old.file_name().to_string_lossy().as_ref()) {fs::remove_dir_all(canonical).map_err(|e|e.to_string())?;}
    }
    Ok(manifest)
}
#[tauri::command]
pub async fn store_backup(app:tauri::AppHandle,keep:Option<usize>)->Result<serde_json::Value,String>{tauri::async_runtime::spawn_blocking(move||{let _lock=WRITES.lock().map_err(|e|e.to_string())?;make_backup(&app,keep.unwrap_or(7))}).await.map_err(|e|e.to_string())?}
#[tauri::command]
pub fn store_backups(app:tauri::AppHandle)->Result<Vec<serde_json::Value>,String>{
    let mut snapshots=Vec::new();for entry in fs::read_dir(backup_root(&app)?).map_err(|e|e.to_string())?.flatten(){if entry.file_type().map(|t|t.is_dir()&&!t.is_symlink()).unwrap_or(false){if let Ok(text)=fs::read_to_string(entry.path().join("manifest.json")){if let Ok(value)=serde_json::from_str::<serde_json::Value>(&text){if value["format"]=="quintessentia-backup-v1"{snapshots.push(value);}}}}}snapshots.sort_by_key(|v|std::cmp::Reverse(v["id"].as_str().unwrap_or("").to_string()));Ok(snapshots)
}
#[tauri::command]
pub async fn store_restore_backup(app:tauri::AppHandle,id:String)->Result<(),String>{
    tauri::async_runtime::spawn_blocking(move||{let _lock=WRITES.lock().map_err(|e|e.to_string())?;
        restore_in(&root(&app)?,&backup_root(&app)?,&id)
    }).await.map_err(|e|e.to_string())?
}
fn restore_in(destination:&std::path::Path,base:&std::path::Path,id:&str)->Result<(),String>{
        let source=fs::canonicalize(base.join(safe(id)?)).map_err(|e|e.to_string())?;
        if !source.starts_with(fs::canonicalize(&base).map_err(|e|e.to_string())?){return Err("Invalid backup path".into());}
        let manifest:serde_json::Value=serde_json::from_str(&fs::read_to_string(source.join("manifest.json")).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        if manifest["format"]!="quintessentia-backup-v1" || manifest["id"]!=id{return Err("Invalid backup manifest".into());}
        // Validate every byte length and JSON before replacing anything; keep a recovery snapshot.
        let mut contents=Vec::new();for file in manifest["files"].as_array().ok_or("Invalid backup files")?{let name=safe(file["name"].as_str().ok_or("Missing file name")?)?;let p=fs::canonicalize(source.join("store").join(name)).map_err(|e|e.to_string())?;if !p.starts_with(&source){return Err("Backup file escapes snapshot".into());}let bytes=fs::read(&p).map_err(|e|e.to_string())?;if Some(bytes.len() as u64)!=file["bytes"].as_u64(){return Err("Backup size mismatch".into());}serde_json::from_slice::<serde_json::Value>(&bytes).map_err(|e|e.to_string())?;contents.push((name.to_string(),bytes));}
        // Do not prune while the source snapshot is in use.
        make_backup_in(destination,base,100)?;
        let wanted:std::collections::HashSet<&str>=contents.iter().map(|(n,_)|n.as_str()).collect();
        let trash_dir=destination.join("trash");
        let _=fs::create_dir_all(&trash_dir);
        if let Ok(entries)=fs::read_dir(destination){
            for entry in entries.flatten(){
                let name=entry.file_name().to_string_lossy().to_string();
                if entry.file_type().map(|t|t.is_file()).unwrap_or(false) && name.ends_with(".json") && safe(&name).is_ok() && !wanted.contains(name.as_str()){
                    let _=fs::rename(entry.path(),trash_dir.join(&name));
                }
            }
        }
        for(name,bytes)in contents{let tmp=destination.join(format!("{}.tmp",uuid::Uuid::new_v4()));fs::write(&tmp,bytes).map_err(|e|e.to_string())?;fs::rename(tmp,destination.join(name)).map_err(|e|e.to_string())?;}Ok(())
}

pub fn purge_trash_in(store_dir:&std::path::Path,older_than:Option<std::time::Duration>)->Result<u64,String>{
    let trash=store_dir.join("trash");
    if !trash.is_dir(){return Ok(0);}
    let mut freed=0u64;
    let now=std::time::SystemTime::now();
    for entry in fs::read_dir(&trash).map_err(|e|e.to_string())?.flatten(){
        let Ok(meta)=entry.metadata() else{continue;};
        if !meta.is_file(){continue;}
        if let Some(limit)=older_than{
            let fresh=meta.modified().ok().and_then(|m|now.duration_since(m).ok()).is_none_or(|age|age<limit);
            if fresh{continue;}
        }
        let len=meta.len();
        if fs::remove_file(entry.path()).is_ok(){freed+=len;}
    }
    Ok(freed)
}

pub fn auto_prune_trash(app:&tauri::AppHandle){
    if let Ok(dir)=root(app){
        let _=purge_trash_in(&dir,Some(std::time::Duration::from_secs(7*24*3600)));
    }
    if let Ok(local)=app.path().app_local_data_dir(){
        let runs=local.join("setup-runs");
        if let Ok(entries)=fs::read_dir(runs){
            let now=std::time::SystemTime::now();
            for e in entries.flatten(){
                if let Ok(m)=e.metadata(){
                    if m.is_dir() && m.modified().ok().and_then(|t|now.duration_since(t).ok()).is_some_and(|age|age>std::time::Duration::from_secs(24*3600)){
                        let _=fs::remove_dir_all(e.path());
                    }
                }
            }
        }
    }
}

#[tauri::command]
pub fn store_purge(app:tauri::AppHandle)->Result<u64,String>{
    let _lock=WRITES.lock().map_err(|e|e.to_string())?;
    let mut freed=purge_trash_in(&root(&app)?,None)?;
    if let Ok(local)=app.path().app_local_data_dir(){
        let runs=local.join("setup-runs");
        if let Ok(entries)=fs::read_dir(runs){
            let now=std::time::SystemTime::now();
            for e in entries.flatten(){
                if let Ok(m)=e.metadata(){
                    if m.is_dir() && m.modified().ok().and_then(|t|now.duration_since(t).ok()).is_some_and(|age|age>std::time::Duration::from_secs(3600)){
                        let _=fs::remove_dir_all(e.path());
                        freed+=m.len();
                    }
                }
            }
        }
    }
    Ok(freed)
}

#[cfg(test)]mod tests{use super::*;
    #[test]fn restore_validates_before_changes_and_preserves_current_state(){
        let base=std::env::temp_dir().join(format!("quint-restore-{}",uuid::Uuid::new_v4()));let store=base.join("store");let backups=base.join("backups");fs::create_dir_all(&store).unwrap();fs::create_dir(&backups).unwrap();
        fs::write(store.join("chat.json"),"{\"text\":\"A\"}").unwrap();let a=make_backup_in(&store,&backups,7).unwrap();let id=a["id"].as_str().unwrap();
        fs::write(store.join("chat.json"),"{\"text\":\"B\"}").unwrap();
        fs::write(store.join("chat-after.json"),"{\"text\":\"orphan\"}").unwrap();
        restore_in(&store,&backups,id).unwrap();
        assert_eq!(fs::read_to_string(store.join("chat.json")).unwrap(),"{\"text\":\"A\"}");
        assert!(!store.join("chat-after.json").exists());
        assert!(store.join("trash/chat-after.json").is_file());
        assert!(purge_trash_in(&store,None).unwrap()>0);
        assert!(!store.join("trash/chat-after.json").exists());
        assert!(fs::read_dir(&backups).unwrap().flatten().any(|entry|entry.file_name()!=id&&fs::read_to_string(entry.path().join("store/chat.json")).ok().as_deref()==Some("{\"text\":\"B\"}")));
        fs::write(backups.join(id).join("store/chat.json"),"corrupt").unwrap();assert!(restore_in(&store,&backups,id).is_err());assert_eq!(fs::read_to_string(store.join("chat.json")).unwrap(),"{\"text\":\"A\"}");
        let canonical=fs::canonicalize(&base).unwrap();assert!(canonical.starts_with(fs::canonicalize(std::env::temp_dir()).unwrap()));fs::remove_dir_all(canonical).unwrap();
    }
    #[test]fn backup_keeps_snapshot_bytes_and_does_not_prune_unowned_directories(){
        let base=std::env::temp_dir().join(format!("quint-backup-{}",uuid::Uuid::new_v4()));let source=base.join("store");let backups=base.join("backups");
        fs::create_dir_all(&source).unwrap();fs::create_dir(&backups).unwrap();fs::create_dir(backups.join("foreign-folder")).unwrap();
        fs::write(source.join("chat-one.json"),"{\"text\":\"before\"}").unwrap();let a=make_backup_in(&source,&backups,7).unwrap();
        fs::write(source.join("chat-one.json"),"{\"text\":\"after\"}").unwrap();
        assert_eq!(fs::read_to_string(backups.join(a["id"].as_str().unwrap()).join("store/chat-one.json")).unwrap(),"{\"text\":\"before\"}");
        std::thread::sleep(std::time::Duration::from_millis(2));let b=make_backup_in(&source,&backups,1).unwrap();
        assert!(backups.join(b["id"].as_str().unwrap()).join("store/chat-one.json").is_file());
        assert!(backups.join("foreign-folder").is_dir());assert!(!backups.join(a["id"].as_str().unwrap()).exists());
        assert!(safe("../outside.json").is_err());
        let canonical=fs::canonicalize(&base).unwrap();assert!(canonical.starts_with(fs::canonicalize(std::env::temp_dir()).unwrap()));fs::remove_dir_all(canonical).unwrap();
    }
}
