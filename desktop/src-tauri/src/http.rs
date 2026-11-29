//! Bounded HTTP reads and streamed media downloads, never executable plug-ins.
use reqwest::blocking::Client;
use serde_json::{Value,json};
use std::collections::HashMap;
use std::fs;
use std::io::{Read,Write};
use std::time::Duration;
use tauri::Manager;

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

pub fn fetch_text(value:&str) -> Result<Value,String> {
    let response=client()?.get(url(value)?).timeout(Duration::from_secs(30)).send().map_err(|e|e.without_url().to_string())?;
    let status=response.status().as_u16();
    let mut bytes=Vec::new();response.take(1024*1024+1).read_to_end(&mut bytes).map_err(|e|e.to_string())?;
    let truncated=bytes.len()>1024*1024;bytes.truncate(1024*1024);
    Ok(json!({"status":status,"text":String::from_utf8_lossy(&bytes),"truncated":truncated}))
}

#[tauri::command]
pub async fn download_asset(app:tauri::AppHandle,url:String,headers:Option<HashMap<String,String>>) -> Result<Value,String> {
    tauri::async_runtime::spawn_blocking(move||{
        let mut request=client()?.get(self::url(&url)?).timeout(Duration::from_secs(600));
        for (name,value) in headers.unwrap_or_default(){request=request.header(name,value);}
        let mut response=request.send().map_err(|e|e.without_url().to_string())?;
        if !response.status().is_success(){return Err(format!("Media download returned HTTP {}",response.status()));}
        let content_type=response.headers().get(reqwest::header::CONTENT_TYPE).and_then(|h|h.to_str().ok()).unwrap_or("").split(';').next().unwrap_or("").to_string();
        let ext=match content_type.as_str(){
            "image/png"=>"png","image/jpeg"=>"jpg","image/webp"=>"webp","image/gif"=>"gif",
            "video/mp4"=>"mp4","video/webm"=>"webm","video/quicktime"=>"mov",
            "audio/wav"|"audio/x-wav"=>"wav","audio/mpeg"=>"mp3","audio/ogg"=>"ogg","audio/flac"=>"flac",
            _=>return Err(format!("Unsupported media content type: {content_type}")),
        };
        let dir=app.path().app_data_dir().map_err(|e|e.to_string())?.join("artifacts");
        fs::create_dir_all(&dir).map_err(|e|e.to_string())?;
        let path=dir.join(format!("{}.{}",uuid::Uuid::new_v4(),ext));
        let limit=512u64*1024*1024;
        if response.content_length().is_some_and(|n|n>limit){return Err("Media exceeds the 512 MiB download limit".into());}
        let mut file=fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e|e.to_string())?;
        let mut buffer=[0u8;65536];let mut total=0u64;
        let copied=(||->Result<(),String>{loop{
            let n=response.read(&mut buffer).map_err(|e|e.to_string())?;
            if n==0{break;}total+=n as u64;
            if total>limit{return Err("Media exceeds the 512 MiB download limit".into());}
            file.write_all(&buffer[..n]).map_err(|e|e.to_string())?;
        }file.sync_all().map_err(|e|e.to_string())?;Ok(())})();
        drop(file);
        if let Err(e)=copied{let _=fs::remove_file(&path);return Err(e);}
        Ok(json!({"path":path.to_string_lossy(),"mime":content_type,"bytes":total}))
    }).await.map_err(|e|e.to_string())?
}
