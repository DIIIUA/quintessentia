//! Bounded HTTP reads and streamed media downloads, never executable plug-ins.
use reqwest::blocking::Client;
use serde_json::{Value,json};
use std::collections::HashMap;
use std::fs;
use std::io::{Read,Write};
use std::time::Duration;
use tauri::Manager;
use std::sync::{Arc,Mutex,atomic::{AtomicBool,Ordering}};
struct Transfer { cancelled:AtomicBool, notify:tokio::sync::Notify }
impl Transfer {
    fn new()->Self{Self{cancelled:AtomicBool::new(false),notify:tokio::sync::Notify::new()}}
    fn cancel(&self){self.cancelled.store(true,Ordering::Relaxed);self.notify.notify_one();}
    fn check(&self)->Result<(),String>{if self.cancelled.load(Ordering::Relaxed){Err("Media download cancelled".into())}else{Ok(())}}
}
#[derive(Default)]
pub struct HttpState(Mutex<HashMap<String,Arc<Transfer>>>);
struct Artifact { path:std::path::PathBuf, file:Option<fs::File>, complete:bool }
impl Drop for Artifact {fn drop(&mut self){drop(self.file.take());if !self.complete{let _=fs::remove_file(&self.path);}}}

pub fn client() -> Result<Client,String> {
    Client::builder().connect_timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::limited(5))
        .user_agent(concat!("Quintessentia/",env!("CARGO_PKG_VERSION")))
        .build().map_err(|e|e.to_string())
}

pub fn url(value:&str) -> Result<reqwest::Url,String> {
    let result=reqwest::Url::parse(value).map_err(|e|e.to_string())?;
    if !["http","https"].contains(&result.scheme()) {return Err("Only HTTP and HTTPS are supported".into());}
    if !result.username().is_empty() || result.password().is_some() {return Err("Use authentication headers, not credentials in the URL".into());}
    Ok(result)
}

fn check_public_ip(ip: std::net::IpAddr) -> Result<(), String> {
    let blocked = match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || (o[0] == 100 && (o[1] & 0b1100_0000) == 64)
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return check_public_ip(std::net::IpAddr::V4(v4));
            }
            let s0 = v6.segments()[0];
            v6.is_loopback()
                || v6.is_unspecified()
                || (s0 & 0xfe00) == 0xfc00
                || (s0 & 0xffc0) == 0xfe80
        }
    };
    if blocked {
        Err("fetch_url blocks private and loopback addresses".into())
    } else {
        Ok(())
    }
}

pub fn public_url(value: &str) -> Result<reqwest::Url, String> {
    let u = url(value)?;
    let raw_host = u.host_str().ok_or_else(|| "URL host is required".to_string())?;
    let host = raw_host.trim_matches(|c| c == '[' || c == ']').to_ascii_lowercase();
    if host.is_empty() || host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return Err("fetch_url blocks local network hosts".into());
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        check_public_ip(ip)?;
    }
    Ok(u)
}

pub fn fetch_text(value:&str) -> Result<Value,String> {
    use std::net::ToSocketAddrs;
    let target = public_url(value)?;
    let host = target.host_str().ok_or("URL host is required")?.trim_matches(|c| c == '[' || c == ']');
    let port = target.port_or_known_default().unwrap_or(80);
    if let Ok(addrs) = (host, port).to_socket_addrs() {
        for addr in addrs {
            check_public_ip(addr.ip())?;
        }
    }
    let safe_client = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if attempt.previous().len() >= 5 {
                attempt.error("Too many redirects")
            } else if let Err(msg) = public_url(attempt.url().as_str()) {
                attempt.error(msg)
            } else {
                attempt.follow()
            }
        }))
        .user_agent(concat!("Quintessentia/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    let response=safe_client.get(target).timeout(Duration::from_secs(30)).send().map_err(|e|e.without_url().to_string())?;
    let status=response.status().as_u16();
    let mut bytes=Vec::new();response.take(1024*1024+1).read_to_end(&mut bytes).map_err(|e|e.to_string())?;
    let truncated=bytes.len()>1024*1024;bytes.truncate(1024*1024);
    Ok(json!({"status":status,"text":String::from_utf8_lossy(&bytes),"truncated":truncated}))
}

#[tauri::command]
pub async fn download_asset(app:tauri::AppHandle,url:String,headers:Option<HashMap<String,String>>,id:Option<String>,state:tauri::State<'_,HttpState>) -> Result<Value,String> {
    let id=id.unwrap_or_else(||uuid::Uuid::new_v4().to_string());
    if id.len()>128{return Err("Invalid transfer ID".into());}
    let directory=app.path().app_data_dir().map_err(|e|e.to_string())?.join("artifacts");
    let transfer=Arc::new(Transfer::new());
    {
        let mut transfers=state.0.lock().map_err(|e|e.to_string())?;
        if let Some(prior)=transfers.get(&id){prior.check()?;return Err("Duplicate media transfer ID".into());}
        transfers.insert(id.clone(),transfer.clone());
    }
    let result=download_to(directory,url,headers.unwrap_or_default(),transfer).await;
    state.0.lock().map_err(|e|e.to_string())?.remove(&id);
    result
}
async fn download_to(dir:std::path::PathBuf,url:String,headers:HashMap<String,String>,transfer:Arc<Transfer>)->Result<Value,String>{
        transfer.check()?;
        let client=reqwest::Client::builder().connect_timeout(Duration::from_secs(15)).redirect(reqwest::redirect::Policy::limited(5)).build().map_err(|e|e.to_string())?;
        let mut request=client.get(self::url(&url)?).timeout(Duration::from_secs(600));
        for (name,value) in headers{request=request.header(name,value);}
        let mut response=tokio::select!{response=request.send()=>response.map_err(|e|e.without_url().to_string())?,_=transfer.notify.notified()=>return Err("Media download cancelled".into())};
        transfer.check()?;
        if !response.status().is_success(){return Err(format!("Media download returned HTTP {}",response.status()));}
        let content_type=response.headers().get(reqwest::header::CONTENT_TYPE).and_then(|h|h.to_str().ok()).unwrap_or("").split(';').next().unwrap_or("").to_string();
        let ext=match content_type.as_str(){
            "image/png"=>"png","image/jpeg"=>"jpg","image/webp"=>"webp","image/gif"=>"gif",
            "video/mp4"=>"mp4","video/webm"=>"webm","video/quicktime"=>"mov",
            "audio/wav"|"audio/x-wav"=>"wav","audio/mpeg"=>"mp3","audio/ogg"=>"ogg","audio/flac"=>"flac",
            _=>return Err(format!("Unsupported media content type: {content_type}")),
        };
        fs::create_dir_all(&dir).map_err(|e|e.to_string())?;
        let path=dir.join(format!("{}.{}",uuid::Uuid::new_v4(),ext));
        let limit=512u64*1024*1024;
        if response.content_length().is_some_and(|n|n>limit){return Err("Media exceeds the 512 MiB download limit".into());}
        let file=fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e|e.to_string())?;
        let mut artifact=Artifact{path:path.clone(),file:Some(file),complete:false};
        let mut total=0u64;
        let copied=async {loop{
            transfer.check()?;
            let chunk=tokio::select!{chunk=response.chunk()=>chunk.map_err(|e|e.without_url().to_string())?,_=transfer.notify.notified()=>return Err("Media download cancelled".into())};
            let Some(bytes)=chunk else{break;};total+=bytes.len() as u64;
            if total>limit{return Err("Media exceeds the 512 MiB download limit".into());}
            artifact.file.as_mut().ok_or("Media file closed")?.write_all(&bytes).map_err(|e|e.to_string())?;
        }artifact.file.as_mut().ok_or("Media file closed")?.sync_all().map_err(|e|e.to_string())?;Ok::<(),String>(())}.await;
        copied?;artifact.complete=true;drop(artifact.file.take());
        Ok(json!({"path":path.to_string_lossy(),"mime":content_type,"bytes":total}))
}
#[tauri::command]
pub fn cancel_download(id:String,state:tauri::State<'_,HttpState>)->Result<(),String>{
    if id.len()>128{return Err("Invalid transfer ID".into());}
    let mut transfers=state.0.lock().map_err(|e|e.to_string())?;
    // Preserve a bounded cancellation tombstone if IPC cancellation arrives before startup.
    if transfers.len()>=256 {transfers.retain(|_,t|!t.cancelled.load(Ordering::Relaxed));}
    transfers.entry(id).or_insert_with(||Arc::new(Transfer::new())).cancel();Ok(())
}
pub fn stop_all(state:&HttpState){if let Ok(mut transfers)=state.0.lock(){for transfer in transfers.values(){transfer.cancel();}transfers.clear();}}

#[cfg(test)]mod tests{
    use super::*;
    use std::io::{BufRead,BufReader};
    fn fixture(delay:bool)->(String,std::thread::JoinHandle<()>) {
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let address=listener.local_addr().unwrap();
        let thread=std::thread::spawn(move||{let(mut socket,_)=listener.accept().unwrap();let mut input=BufReader::new(socket.try_clone().unwrap());
            loop{let mut line=String::new();input.read_line(&mut line).unwrap();if line=="\r\n"||line.is_empty(){break;}}
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 11\r\nConnection: close\r\n\r\n").unwrap();
            if delay{std::thread::sleep(Duration::from_millis(200));}let _=socket.write_all(b"png-fixture");
        });(format!("http://{address}/image"),thread)
    }
    #[tokio::test(flavor="current_thread")]
    async fn download_copies_exact_bytes_into_owned_artifact(){
        let root=std::env::temp_dir().join(format!("quint-download-{}",uuid::Uuid::new_v4()));let(url,server)=fixture(false);
        let result=download_to(root.clone(),url,HashMap::new(),Arc::new(Transfer::new())).await.unwrap();
        let path=std::path::Path::new(result["path"].as_str().unwrap());assert!(path.starts_with(&root));assert_eq!(result["bytes"],11);assert_eq!(fs::read(path).unwrap(),b"png-fixture");
        server.join().unwrap();fs::remove_file(path).unwrap();fs::remove_dir(root).unwrap();
    }
    #[tokio::test(flavor="current_thread")]
    async fn cancellation_aborts_stalled_body_and_removes_partial_file(){
        let root=std::env::temp_dir().join(format!("quint-download-{}",uuid::Uuid::new_v4()));let(url,server)=fixture(true);let transfer=Arc::new(Transfer::new());let cancelled=transfer.clone();
        tokio::spawn(async move{tokio::time::sleep(Duration::from_millis(50)).await;cancelled.cancel();});
        assert!(download_to(root.clone(),url,HashMap::new(),transfer).await.unwrap_err().contains("cancelled"));
        if root.exists(){assert_eq!(fs::read_dir(&root).unwrap().count(),0);fs::remove_dir(root).unwrap();}server.join().unwrap();
    }
    #[tokio::test(flavor="current_thread")]
    async fn dropping_download_task_also_removes_partial_file(){
        let root=std::env::temp_dir().join(format!("quint-download-{}",uuid::Uuid::new_v4()));let(url,server)=fixture(true);
        let task=tokio::spawn(download_to(root.clone(),url,HashMap::new(),Arc::new(Transfer::new())));
        for _ in 0..15{if root.exists()&&fs::read_dir(&root).unwrap().count()>0{break;}tokio::time::sleep(Duration::from_millis(5)).await;}
        assert!(root.exists());task.abort();assert!(task.await.is_err());assert_eq!(fs::read_dir(&root).unwrap().count(),0);fs::remove_dir(root).unwrap();server.join().unwrap();
    }
    #[test]
    fn public_url_blocks_loopback_private_and_metadata_endpoints() {
        for blocked in [
            "http://127.0.0.1:8787/api/info",
            "http://localhost:8787/",
            "http://[::1]:8787/",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/",
            "http://10.0.0.5/",
            "http://172.20.0.1/",
            "http://box.local/api",
        ] {
            assert!(public_url(blocked).is_err(), "expected blocked: {blocked}");
        }
        assert!(public_url("https://huggingface.co/models").is_ok());
        assert!(public_url("https://8.8.8.8/").is_ok());
    }
}
