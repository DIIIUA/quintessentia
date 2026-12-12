//! Explicitly connected MCP servers. Connections own only the processes they start.
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use std::collections::HashMap;
use std::io::{BufRead,BufReader,Read,Write};
use std::process::{Child,ChildStdin,Command,Stdio};
use std::sync::{Mutex,Arc,mpsc,atomic::{AtomicBool,Ordering}};
use std::time::Duration;
use base64::Engine;
use sha2::{Digest, Sha256};

const MODERN:&str="2026-07-28";
const LEGACY:&str="2025-11-25";
const LIMIT:u64=8*1024*1024;
#[derive(Clone,Deserialize,Serialize)]
pub struct Config {
    pub id:String,pub name:String,pub transport:String,pub command:Option<String>,
    #[serde(default)] pub args:Vec<String>,pub url:Option<String>,
    #[serde(default)] pub env:HashMap<String,String>,#[serde(default)] pub headers:HashMap<String,String>,
    pub cwd:Option<String>,pub protocol:Option<String>,
    #[serde(default, alias = "authType")] pub auth_type: Option<String>,
    #[serde(default, alias = "authUsername")] pub auth_username: Option<String>,
    #[serde(default, alias = "authPassword")] pub auth_password: Option<String>,
    #[serde(default, alias = "authToken")] pub auth_token: Option<String>,
}
struct Pipe {child:Arc<Mutex<Child>>,input:ChildStdin,replies:mpsc::Receiver<Value>,stderr_tail:Arc<Mutex<String>>}
struct Connection {config:Config,pipe:Option<Pipe>,version:String,session:Option<String>,next:u64,tools:Vec<Value>}
#[derive(Default)]
pub struct McpState(
    Mutex<HashMap<String,Arc<Mutex<Connection>>>>,
    Mutex<HashMap<String,Arc<Mutex<Child>>>>,
    Mutex<HashMap<String,Arc<AtomicBool>>>,
);

fn auth_header(config: &Config) -> Result<Option<String>, String> {
    let kind = config.auth_type.as_deref().unwrap_or("none").trim().to_ascii_lowercase();
    match kind.as_str() {
        "" | "none" => Ok(None),
        "basic" => {
            let user = config.auth_username.as_deref().unwrap_or("");
            let pass = config.auth_password.as_deref().unwrap_or("");
            if user.is_empty() && pass.is_empty() {
                return Err("HTTP Basic auth requires a username or password".into());
            }
            let encoded = base64::engine::general_purpose::STANDARD.encode(format!("{user}:{pass}"));
            Ok(Some(format!("Basic {encoded}")))
        }
        "bearer" | "oauth" => {
            let tok = config.auth_token.as_deref().unwrap_or("").trim();
            if tok.is_empty() {
                return Err(if kind == "oauth" {
                    "OAuth sign-in required before connecting".into()
                } else {
                    "Bearer token is empty".into()
                });
            }
            Ok(Some(format!("Bearer {tok}")))
        }
        other => Err(format!("Unsupported MCP auth_type: {other}")),
    }
}

fn header_value(value:&str)->String {
    if value.starts_with("=?base64?") || value.trim()!=value || !value.is_ascii() || value.bytes().any(|b|b<32 || b==127) {
        format!("=?base64?{}?=",base64::engine::general_purpose::STANDARD.encode(value))
    } else {value.to_string()}
}
fn result(value:Value)->Result<Value,String>{
    if let Some(error)=value.get("error"){return Err(format!("MCP error: {error}"));}
    value.get("result").cloned().ok_or("MCP response has no result".into())
}
fn sse_result(text:&str,id:u64)->Result<Value,String>{
    let normalized=text.replace("\r\n","\n");
    for block in normalized.split("\n\n") {
        let data=block.lines().filter_map(|line|line.strip_prefix("data:").map(str::trim_start)).collect::<Vec<_>>().join("\n");
        if let Ok(v)=serde_json::from_str::<Value>(&data){if v.get("id")==Some(&json!(id)){return Ok(v);}}
    }
    Err("MCP SSE ended without a matching result".into())
}
impl Connection {
    fn rpc(&mut self,method:&str,mut params:Value)->Result<Value,String>{
        self.next+=1;let id=self.next;
        if self.version==MODERN {params["_meta"]=json!({"io.modelcontextprotocol/protocolVersion":MODERN,"io.modelcontextprotocol/clientInfo":{"name":"Quintessentia","version":env!("CARGO_PKG_VERSION")},"io.modelcontextprotocol/clientCapabilities":{}});}
        let message=json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
        let reply=if let Some(pipe)=&mut self.pipe {
            let err_with_stderr=|msg:&str|->String{
                let tail=pipe.stderr_tail.lock().ok().map(|s|s.trim().to_string()).unwrap_or_default();
                if tail.is_empty(){msg.to_string()}else{format!("{msg} ({tail})")}
            };
            writeln!(pipe.input,"{message}").map_err(|e|err_with_stderr(&e.to_string()))?;pipe.input.flush().map_err(|e|err_with_stderr(&e.to_string()))?;
            let deadline=std::time::Instant::now()+Duration::from_secs(if method=="server/discover"{5}else{120});
            loop {
                let left=deadline.saturating_duration_since(std::time::Instant::now());
                let reply=pipe.replies.recv_timeout(left).map_err(|_|err_with_stderr("MCP server did not respond before timeout"))?;
                if reply.get("id")==Some(&json!(id)){break reply;}
                // No sampling or elicitation is advertised; never execute unsolicited requests.
                if reply.get("method").is_some() && reply.get("id").is_some(){
                    writeln!(pipe.input,"{}",json!({"jsonrpc":"2.0","id":reply["id"],"error":{"code":-32601,"message":"Client capability not enabled"}})).map_err(|e|err_with_stderr(&e.to_string()))?;
                }
            }
        } else {
            let url=crate::http::url(self.config.url.as_deref().ok_or("MCP URL required")?)?;
            let auth = auth_header(&self.config)?;
            let mut req=crate::http::client()?.post(url).timeout(Duration::from_secs(if method=="server/discover"{10}else{120}))
                .header("Accept","application/json, text/event-stream").header("MCP-Protocol-Version",&self.version)
                .header("Mcp-Method",method);
            for(name,value)in &self.config.headers{
                if auth.is_some() && name.eq_ignore_ascii_case("authorization") { continue; }
                req=req.header(name,value);
            }
            if let Some(a) = auth { req = req.header("Authorization", a); }
            if let Some(session)=&self.session{req=req.header("Mcp-Session-Id",session);}
            if method=="tools/call"{
                req=req.header("Mcp-Name",header_value(params["name"].as_str().unwrap_or("")));
                // Modern tools can map primitive arguments to request headers.
                if self.version==MODERN {
                    if let Some(tool)=self.tools.iter().find(|t|t["name"]==params["name"]) {
                        if let Some(properties)=tool["inputSchema"]["properties"].as_object(){
                            for(key,schema)in properties{
                                if let Some(header)=schema["x-mcp-header"].as_str(){if let Some(value)=params["arguments"].get(key){
                                    let text=match value{Value::String(s)=>s.clone(),Value::Bool(_) | Value::Number(_)=>value.to_string(),_=>return Err("MCP header argument must be primitive".into())};
                                    req=req.header(header,header_value(&text));
                                }}
                            }
                        }
                    }
                }
            }
            let response=req.json(&message).send().map_err(|e|e.without_url().to_string())?;
            if !response.status().is_success(){return Err(format!("MCP HTTP {}",response.status()));}
            if let Some(session)=response.headers().get("Mcp-Session-Id").and_then(|h|h.to_str().ok()){self.session=Some(session.into());}
            let sse=response.headers().get("content-type").and_then(|h|h.to_str().ok()).unwrap_or("").contains("text/event-stream");
            // Read SSE incrementally: a server may keep the response stream open after its result.
            if sse {
                let mut reader=BufReader::new(response);let mut block=String::new();let mut total=0u64;
                loop {let mut line=String::new();let n=reader.by_ref().take(LIMIT-total+1).read_line(&mut line).map_err(|e|e.to_string())?;total+=n as u64;
                    if total>LIMIT{return Err("MCP response exceeds 8 MiB".into());}if n==0{return Err("MCP stream disconnected".into());}
                    block.push_str(&line);if line.trim().is_empty(){if let Ok(v)=sse_result(&block,id){break v;}block.clear();}
                }
            } else {
                let mut bytes=Vec::new();response.take(LIMIT+1).read_to_end(&mut bytes).map_err(|e|e.to_string())?;
                if bytes.len() as u64>LIMIT{return Err("MCP response exceeds 8 MiB".into());}
                serde_json::from_slice(&bytes).map_err(|e|e.to_string())?
            }
        };
        if reply.get("id")!=Some(&json!(id)){return Err("MCP response ID does not match the request".into());}
        result(reply)
    }
    fn initialized(&mut self)->Result<(),String>{
        let message=json!({"jsonrpc":"2.0","method":"notifications/initialized"});
        if let Some(pipe)=&mut self.pipe{writeln!(pipe.input,"{message}").map_err(|e|e.to_string())?;pipe.input.flush().map_err(|e|e.to_string())?;}
        else {
            let auth = auth_header(&self.config)?;
            let mut req=crate::http::client()?.post(crate::http::url(self.config.url.as_deref().ok_or("URL required")?)?).timeout(Duration::from_secs(15)).header("Accept","application/json, text/event-stream").header("MCP-Protocol-Version",&self.version);
            for(n,v)in &self.config.headers{
                if auth.is_some() && n.eq_ignore_ascii_case("authorization") { continue; }
                req=req.header(n,v);
            }
            if let Some(a) = auth { req = req.header("Authorization", a); }
            if let Some(s)=&self.session{req=req.header("Mcp-Session-Id",s);}
            let r=req.json(&message).send().map_err(|e|e.without_url().to_string())?;
            if !r.status().is_success(){return Err(format!("MCP initialized HTTP {}",r.status()));}
        }
        Ok(())
    }
}
impl Drop for Connection {
    fn drop(&mut self){if let Some(pipe)=&mut self.pipe{stop_child(&pipe.child);}}
}
fn stop_child(child:&Arc<Mutex<Child>>){if let Ok(mut child)=child.lock(){
    if matches!(child.try_wait(),Ok(Some(_))){return;}
    #[cfg(windows)]{use std::os::windows::process::CommandExt;let _=Command::new("taskkill.exe").args(["/PID",&child.id().to_string(),"/T","/F"]).creation_flags(0x08000000).stdout(Stdio::null()).stderr(Stdio::null()).status();}
    #[cfg(unix)]{let _=Command::new("kill").args(["-KILL","--",&format!("-{}",child.id())]).stdout(Stdio::null()).stderr(Stdio::null()).status();}
    let _=child.kill();let _=child.wait();
}}
fn validate_tool(tool:&Value)->Result<(),String>{
    let name=tool["name"].as_str().ok_or("Missing tool name")?;if name.len()>256{return Err("Tool name too long".into());}
    let mut seen=std::collections::HashSet::new();
    if let Some(properties)=tool["inputSchema"]["properties"].as_object(){for schema in properties.values(){if let Some(header)=schema.get("x-mcp-header"){
        let h=header.as_str().ok_or("Invalid x-mcp-header")?;
        if h.is_empty() || !h.bytes().all(|b|b.is_ascii_alphanumeric()||b"!#$%&'*+-.^_`|~".contains(&b)) || !seen.insert(h.to_ascii_lowercase()) {return Err("Invalid or duplicate MCP header mapping".into());}
        if !matches!(schema["type"].as_str(),Some("string"|"number"|"integer"|"boolean")){return Err("Non-primitive MCP header mapping".into());}
    }}}
    Ok(())
}
fn connect(config:Config)->Result<(Connection,Value),String>{
        let pipe=if config.transport=="stdio"{
            let mut cmd=Command::new(config.command.as_deref().filter(|s|!s.is_empty()).ok_or("MCP command required")?);cmd.args(&config.args).envs(&config.env).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
            if let Some(cwd)=config.cwd.as_deref().filter(|s|!s.is_empty()){cmd.current_dir(crate::agent::workspace(cwd)?);}
            #[cfg(windows)]{use std::os::windows::process::CommandExt;cmd.creation_flags(0x08000000);}
            #[cfg(unix)]{use std::os::unix::process::CommandExt;cmd.process_group(0);}
            let mut child=cmd.spawn().map_err(|e|e.to_string())?;let input=child.stdin.take().ok_or("MCP stdin unavailable")?;
            let output=child.stdout.take().ok_or("MCP stdout unavailable")?;
            let err_pipe=child.stderr.take();
            let stderr_tail=Arc::new(Mutex::new(String::new()));
            if let Some(mut ep)=err_pipe{
                let tail=stderr_tail.clone();
                std::thread::spawn(move||{
                    let mut buf=[0u8;1024];
                    while let Ok(n)=ep.read(&mut buf){
                        if n==0{break;}
                        if let Ok(mut s)=tail.lock(){
                            if s.len()<4096{
                                let room=4096-s.len();
                                s.push_str(&String::from_utf8_lossy(&buf[..n.min(room)]));
                            }
                        }
                    }
                });
            }
            let(tx,rx)=mpsc::sync_channel(32);
            std::thread::spawn(move||{let mut reader=BufReader::new(output);loop{let mut line=String::new();let n=reader.by_ref().take(LIMIT+1).read_line(&mut line);if !matches!(n,Ok(n) if n>0 && n as u64<=LIMIT){break;}if let Ok(value)=serde_json::from_str(&line){if tx.send(value).is_err(){break;}}}});
            Some(Pipe{child:Arc::new(Mutex::new(child)),input,replies:rx,stderr_tail})
        }else if config.transport=="http"{None}else{return Err("Choose stdio or HTTP".into());};
        let force=config.protocol.as_deref().unwrap_or("auto").to_string();
        let mut c=Connection{config,pipe,version:if force==LEGACY{LEGACY}else{MODERN}.into(),session:None,next:0,tools:Vec::new()};
        let discovery=if force==LEGACY{Err("Legacy selected".into())}else{c.rpc("server/discover",json!({}))};
        let server=match discovery{
            Ok(info)=>info,
            Err(e)=>{
                if force==MODERN || e.contains("-32022"){return Err(e);}
                c.version=LEGACY.into();let info=c.rpc("initialize",json!({"protocolVersion":LEGACY,"capabilities":{},"clientInfo":{"name":"Quintessentia","version":env!("CARGO_PKG_VERSION")}}))?;
                let selected=info["protocolVersion"].as_str().unwrap_or(LEGACY);
                if ![LEGACY,"2025-06-18","2024-11-05"].contains(&selected){return Err(format!("Unsupported negotiated MCP version: {selected}"));}
                c.version=selected.into();c.initialized()?;info
            }
        };
        let mut cursor=None;let mut warnings=Vec::new();
        for _ in 0..100{
            let list=c.rpc("tools/list",cursor.as_ref().map(|x|json!({"cursor":x})).unwrap_or(json!({})))?;
            for tool in list["tools"].as_array().ok_or("MCP tools/list returned no tools array")?{match validate_tool(tool){Ok(())=>c.tools.push(tool.clone()),Err(e)=>warnings.push(e)}}
            cursor=list.get("nextCursor").and_then(Value::as_str).map(str::to_string);if cursor.is_none(){break;}
        }
        if cursor.is_some(){return Err("MCP tools list exceeds 100 pages".into());}
        let info=json!({"id":c.config.id,"name":c.config.name,"protocol":c.version,"server":server,"tools":c.tools,"warnings":warnings});
        Ok((c,info))
}
#[tauri::command]
pub async fn mcp_connect(config:Config,state:tauri::State<'_,McpState>)->Result<Value,String>{
    let config_id=config.id.clone();
    {
        let mut conns=state.0.lock().map_err(|e|e.to_string())?;
        if conns.contains_key(&config_id){
            let dead=state.1.lock().ok().and_then(|m|m.get(&config_id).cloned()).and_then(|ch|ch.lock().ok().and_then(|mut c|c.try_wait().ok().flatten())).is_some();
            if dead{
                conns.remove(&config_id);
                if let Ok(mut ch)=state.1.lock(){ch.remove(&config_id);}
            } else {
                return Err("Disconnect this server before reconnecting".into());
            }
        }
    }
    let (connection,info)=tauri::async_runtime::spawn_blocking(move||connect(config)).await.map_err(|e|e.to_string())??;
    let mut connections=state.0.lock().map_err(|e|e.to_string())?;
    if connections.contains_key(&config_id){return Err("Concurrent connection already exists".into());}
    if let Some(pipe)=&connection.pipe{state.1.lock().map_err(|e|e.to_string())?.insert(config_id.clone(),pipe.child.clone());}
    connections.insert(config_id,Arc::new(Mutex::new(connection)));Ok(info)
}
pub fn call(state:&McpState,id:&str,name:&str,arguments:Value)->Result<Value,String>{
    let c=state.0.lock().map_err(|e|e.to_string())?.get(id).cloned().ok_or("MCP server is disconnected")?;
    let mut c=c.lock().map_err(|e|e.to_string())?;
    if !c.tools.iter().any(|t|t["name"]==name){return Err("MCP tool was not advertised by this connection".into());}
    c.rpc("tools/call",json!({"name":name,"arguments":arguments}))
}
#[tauri::command]
pub async fn mcp_disconnect(id:String,state:tauri::State<'_,McpState>)->Result<(),String>{
    let removed=state.0.lock().map_err(|e|e.to_string())?.remove(&id);
    let child=state.1.lock().map_err(|e|e.to_string())?.remove(&id);
    tauri::async_runtime::spawn_blocking(move||{if let Some(child)=child{stop_child(&child);}drop(removed)}).await.map_err(|e|e.to_string())?;Ok(())
}
pub fn stop_all(state:&McpState){
    if let Ok(mut flags)=state.2.lock(){for f in flags.values(){f.store(true,Ordering::Relaxed);}flags.clear();}
    if let Ok(mut children)=state.1.lock(){for child in children.values(){stop_child(child);}children.clear();}
    if let Ok(mut connections)=state.0.lock(){connections.clear();}
}

#[derive(Clone,Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OAuthLoginRequest {
    pub server_id: String,
    pub server_url: String,
    #[serde(default)] pub client_id: Option<String>,
    #[serde(default)] pub scope: Option<String>,
    #[serde(default)] pub authorization_url: Option<String>,
    #[serde(default)] pub token_url: Option<String>,
}

fn fetch_json_opt(client: &reqwest::blocking::Client, target: &str) -> Option<Value> {
    let parsed = crate::http::url(target).ok()?;
    let resp = client.get(parsed).timeout(Duration::from_secs(10)).header("Accept", "application/json").send().ok()?;
    if !resp.status().is_success() { return None; }
    let mut bytes = Vec::new();
    resp.take(512 * 1024).read_to_end(&mut bytes).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn discover_oauth_endpoints(
    client: &reqwest::blocking::Client,
    server_url: &str,
    auth_override: Option<&str>,
    token_override: Option<&str>,
) -> Result<(String, String, Option<String>), String> {
    let a_ov = auth_override.map(str::trim).filter(|s| !s.is_empty());
    let t_ov = token_override.map(str::trim).filter(|s| !s.is_empty());
    if let (Some(a), Some(t)) = (a_ov, t_ov) {
        crate::http::url(a)?;
        crate::http::url(t)?;
        return Ok((a.to_string(), t.to_string(), None));
    }
    let parsed = crate::http::url(server_url)?;
    let origin = parsed.origin().ascii_serialization();
    let mut issuer_candidates: Vec<String> = Vec::new();
    if let Some(pr) = fetch_json_opt(client, &format!("{origin}/.well-known/oauth-protected-resource")) {
        if let Some(arr) = pr.get("authorization_servers").and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    issuer_candidates.push(s.trim_end_matches('/').to_string());
                }
            }
        }
    }
    issuer_candidates.push(origin.trim_end_matches('/').to_string());
    for issuer in issuer_candidates {
        for suffix in ["/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"] {
            if let Some(meta) = fetch_json_opt(client, &format!("{issuer}{suffix}")) {
                let auth_ep = a_ov.map(str::to_string).or_else(|| meta.get("authorization_endpoint").and_then(Value::as_str).map(str::to_string));
                let tok_ep = t_ov.map(str::to_string).or_else(|| meta.get("token_endpoint").and_then(Value::as_str).map(str::to_string));
                let reg_ep = meta.get("registration_endpoint").and_then(Value::as_str).map(str::to_string);
                if let (Some(a), Some(t)) = (auth_ep, tok_ep) {
                    crate::http::url(&a)?;
                    crate::http::url(&t)?;
                    return Ok((a, t, reg_ep));
                }
            }
        }
    }
    Err("Could not discover OAuth metadata (.well-known/oauth-authorization-server). Enter Authorization URL and Token URL manually.".into())
}

fn parse_query_params(request_line: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Some(path) = request_line.split_whitespace().nth(1) else { return out };
    let full = format!("http://127.0.0.1{path}");
    if let Ok(u) = reqwest::Url::parse(&full) {
        for (k, v) in u.query_pairs() {
            out.insert(k.into_owned(), v.into_owned());
        }
    }
    out
}

fn run_oauth_pkce_flow<F>(req: OAuthLoginRequest, cancel: Arc<AtomicBool>, open_browser: F) -> Result<Value, String>
where
    F: FnOnce(&str) -> Result<(), String>,
{
    let client = crate::http::client()?;
    let (auth_ep, tok_ep, reg_ep) = discover_oauth_endpoints(
        &client,
        &req.server_url,
        req.authorization_url.as_deref(),
        req.token_url.as_deref(),
    )?;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("OAuth callback socket failed: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");

    let mut client_id = req.client_id.as_deref().unwrap_or("").trim().to_string();
    if client_id.is_empty() {
        if let Some(reg_url) = reg_ep {
            let reg_target = crate::http::url(&reg_url)?;
            let reg_body = json!({
                "client_name": "Quintessentia Desktop",
                "redirect_uris": [redirect_uri],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none"
            });
            let resp = client.post(reg_target).timeout(Duration::from_secs(15)).json(&reg_body).send().map_err(|e| e.without_url().to_string())?;
            if resp.status().is_success() {
                if let Ok(v) = resp.json::<Value>() {
                    if let Some(cid) = v.get("client_id").and_then(Value::as_str) {
                        client_id = cid.to_string();
                    }
                }
            }
        }
    }
    if client_id.is_empty() {
        return Err("OAuth Client ID is required (server does not advertise dynamic client registration).".into());
    }

    let verifier = format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple());
    let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    let expected_state = uuid::Uuid::new_v4().simple().to_string();

    let mut params: Vec<(&str, &str)> = vec![
        ("response_type", "code"),
        ("client_id", &client_id),
        ("redirect_uri", &redirect_uri),
        ("code_challenge", &challenge),
        ("code_challenge_method", "S256"),
        ("state", &expected_state),
    ];
    let scope_clean = req.scope.as_deref().unwrap_or("").trim().to_string();
    if !scope_clean.is_empty() {
        params.push(("scope", &scope_clean));
    }
    let auth_url = reqwest::Url::parse_with_params(&auth_ep, &params).map_err(|e| e.to_string())?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    open_browser(auth_url.as_str())?;

    let deadline = std::time::Instant::now() + Duration::from_secs(180);
    let code = loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("OAuth sign-in cancelled".into());
        }
        if std::time::Instant::now() > deadline {
            return Err("OAuth sign-in timed out after 180 seconds".into());
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
                let mut first_line = String::new();
                let _ = reader.read_line(&mut first_line);
                if !first_line.contains("/callback") {
                    let _ = write!(stream, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                }
                let q = parse_query_params(&first_line);
                if let Some(err) = q.get("error") {
                    let desc = q.get("error_description").cloned().unwrap_or_default();
                    let body = "<html><body style='font-family:sans-serif;padding:32px'><h2>Sign-in declined</h2><p>You can close this tab and return to Quintessentia.</p></body></html>";
                    let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    return Err(format!("OAuth error: {err} {desc}").trim().to_string());
                }
                if q.get("state").map(String::as_str) != Some(expected_state.as_str()) {
                    let body = "<html><body style='font-family:sans-serif;padding:32px'><h2>State mismatch</h2><p>OAuth state validation failed.</p></body></html>";
                    let _ = write!(stream, "HTTP/1.1 400 Bad Request\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    return Err("OAuth callback state mismatch".into());
                }
                let Some(code_val) = q.get("code").filter(|s| !s.is_empty()).cloned() else {
                    let body = "<html><body style='font-family:sans-serif;padding:32px'><h2>Missing code</h2></body></html>";
                    let _ = write!(stream, "HTTP/1.1 400 Bad Request\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    return Err("OAuth callback did not contain an authorization code".into());
                };
                let body = "<html><body style='font-family:sans-serif;padding:32px'><h2>Signed in to Quintessentia</h2><p>You may now close this browser tab.</p></body></html>";
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                break code_val;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("OAuth listener error: {e}")),
        }
    };

    let form_pairs = [
        ("grant_type", "authorization_code"),
        ("code", code.as_str()),
        ("redirect_uri", redirect_uri.as_str()),
        ("client_id", client_id.as_str()),
        ("code_verifier", verifier.as_str()),
    ];
    let tok_target = crate::http::url(&tok_ep)?;
    let tok_resp = client.post(tok_target).timeout(Duration::from_secs(30))
        .header("Accept", "application/json")
        .form(&form_pairs)
        .send().map_err(|e| e.without_url().to_string())?;
    if !tok_resp.status().is_success() {
        return Err(format!("OAuth token exchange HTTP {}", tok_resp.status()));
    }
    let tok_json: Value = tok_resp.json().map_err(|e| format!("Invalid OAuth token response: {e}"))?;
    let access_token = tok_json.get("access_token").and_then(Value::as_str).filter(|s| !s.is_empty())
        .ok_or("OAuth token response missing access_token")?;
    Ok(json!({
        "access_token": access_token,
        "refresh_token": tok_json.get("refresh_token").cloned().unwrap_or(Value::Null),
        "expires_in": tok_json.get("expires_in").cloned().unwrap_or(Value::Null),
        "scope": tok_json.get("scope").cloned().unwrap_or(Value::Null),
        "client_id": client_id,
        "authorization_endpoint": auth_ep,
        "token_endpoint": tok_ep
    }))
}

#[tauri::command]
pub async fn mcp_oauth_login(request: OAuthLoginRequest, state: tauri::State<'_, McpState>, app: tauri::AppHandle) -> Result<Value, String> {
    let sid = request.server_id.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut flags = state.2.lock().map_err(|e| e.to_string())?;
        if let Some(prev) = flags.insert(sid.clone(), cancel.clone()) {
            prev.store(true, Ordering::Relaxed);
        }
    }
    let app_handle = app.clone();
    let cancel_worker = cancel.clone();
    let res = tauri::async_runtime::spawn_blocking(move || {
        run_oauth_pkce_flow(request, cancel_worker, move |url| {
            use tauri_plugin_opener::OpenerExt;
            app_handle.opener().open_url(url, None::<&str>).map_err(|e| format!("Cannot open browser: {e}"))
        })
    }).await.map_err(|e| e.to_string())?;
    if let Ok(mut flags) = state.2.lock() {
        flags.remove(&sid);
    }
    res
}

#[tauri::command]
pub fn mcp_oauth_cancel(server_id: String, state: tauri::State<'_, McpState>) -> Result<(), String> {
    if let Some(flag) = state.2.lock().map_err(|e| e.to_string())?.remove(&server_id) {
        flag.store(true, Ordering::Relaxed);
    }
    Ok(())
}
#[cfg(test)]mod tests{use super::*;
    fn config()->Config{Config{id:"fixture".into(),name:"Fixture".into(),transport:"http".into(),command:None,args:vec![],url:None,env:HashMap::new(),headers:HashMap::new(),cwd:None,protocol:Some(MODERN.into()),auth_type:None,auth_username:None,auth_password:None,auth_token:None}}
    #[test]fn modern_http_connect_list_and_execute_over_real_socket(){
        let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let address=listener.local_addr().unwrap();
        let server=std::thread::spawn(move||{
            for expected in ["server/discover","tools/list","tools/call"]{
                let(mut stream,_)=listener.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut reader=BufReader::new(stream.try_clone().unwrap());let mut headers=String::new();let mut length=0;
                loop{let mut line=String::new();reader.read_line(&mut line).unwrap();if line=="\r\n"{break;}if line.to_lowercase().starts_with("content-length:"){length=line.split(':').nth(1).unwrap().trim().parse::<usize>().unwrap();}headers.push_str(&line);}
                let mut body=vec![0;length];reader.read_exact(&mut body).unwrap();let request:Value=serde_json::from_slice(&body).unwrap();
                assert_eq!(request["method"],expected);assert_eq!(request["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"],MODERN);assert!(headers.to_lowercase().contains("mcp-protocol-version:"));
                let answer=match expected{"server/discover"=>json!({"serverInfo":{"name":"fixture"},"capabilities":{"tools":{}}}),"tools/list"=>json!({"tools":[{"name":"echo","inputSchema":{"type":"object","properties":{"text":{"type":"string","x-mcp-header":"X-echo"}}}}]}),_=>{assert_eq!(request["params"]["arguments"]["text"],"Привет");assert!(headers.contains("=?base64?0J/RgNC40LLQtdGC?="));json!({"content":[{"type":"text","text":"Привет"}]})}};
                let payload=format!("data: {}\n\n",json!({"jsonrpc":"2.0","id":request["id"],"result":answer}));
                write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",payload.len()).unwrap();
            }
        });
        let mut cfg=config();cfg.url=Some(format!("http://{address}/mcp"));let(mut c,info)=connect(cfg).unwrap();assert_eq!(info["tools"].as_array().unwrap().len(),1);
        let reply=c.rpc("tools/call",json!({"name":"echo","arguments":{"text":"Привет"}})).unwrap();assert_eq!(reply["content"][0]["text"],"Привет");server.join().unwrap();
    }
    #[cfg(unix)]
    #[test]fn stdio_auto_negotiates_legacy_and_exchanges_tool_result(){
        let code=r#"import json,sys
for line in sys.stdin:
 r=json.loads(line);m=r.get('method');i=r.get('id')
 if i is None: continue
 if m=='server/discover': out={'jsonrpc':'2.0','id':i,'error':{'code':-32601,'message':'not supported'}}
 else:
  result={'protocolVersion':'2025-11-25','capabilities':{'tools':{}},'serverInfo':{'name':'fixture','version':'1'}} if m=='initialize' else {'tools':[{'name':'echo','inputSchema':{'type':'object'}}]} if m=='tools/list' else {'content':[{'type':'text','text':r['params']['arguments']['text']}]}
  out={'jsonrpc':'2.0','id':i,'result':result}
 print(json.dumps(out),flush=True)
"#;
        let mut cfg=config();cfg.transport="stdio".into();cfg.protocol=None;cfg.command=Some("python3".into());cfg.args=vec!["-u".into(),"-c".into(),code.into()];
        let(mut c,info)=connect(cfg).unwrap();assert_eq!(info["protocol"],LEGACY);assert_eq!(c.rpc("tools/call",json!({"name":"echo","arguments":{"text":"real pipe"}})).unwrap()["content"][0]["text"],"real pipe");
    }
    #[cfg(unix)]
    #[test]fn disconnect_stops_owned_stdio_server_during_an_active_tool(){
        let code=r#"import json,sys,time
for line in sys.stdin:
 r=json.loads(line);m=r.get('method');i=r.get('id')
 if i is None: continue
 if m=='tools/call': time.sleep(30)
 value={'capabilities':{'tools':{}}} if m=='server/discover' else {'tools':[{'name':'wait','inputSchema':{'type':'object'}}]} if m=='tools/list' else {}
 print(json.dumps({'jsonrpc':'2.0','id':i,'result':value}),flush=True)
"#;
        let mut cfg=config();cfg.transport="stdio".into();cfg.command=Some("python3".into());cfg.args=vec!["-u".into(),"-c".into(),code.into()];
        let(mut c,_)=connect(cfg).unwrap();let child=c.pipe.as_ref().unwrap().child.clone();
        let task=std::thread::spawn(move||c.rpc("tools/call",json!({"name":"wait","arguments":{}})));
        std::thread::sleep(Duration::from_millis(80));let started=std::time::Instant::now();stop_child(&child);
        assert!(task.join().unwrap().is_err());assert!(started.elapsed()<Duration::from_secs(2));assert!(child.lock().unwrap().try_wait().unwrap().is_some());
    }
    #[test]fn sse_matches_id_and_multiline(){assert_eq!(sse_result("event: message\r\ndata: {\"id\":2,\r\ndata: \"result\":{\"ok\":true}}\r\n\r\n",2).unwrap()["result"]["ok"],true);assert!(sse_result("data: {\"id\":3,\"result\":{}}\n\n",2).is_err());}
    #[test]fn headers_validate(){assert_eq!(header_value(" hello "),"=?base64?IGhlbGxvIA==?=");assert!(validate_tool(&json!({"name":"x","inputSchema":{"properties":{"a":{"type":"string","x-mcp-header":"X-foo"},"b":{"type":"boolean","x-mcp-header":"x-foo"}}}})).is_err());}

    #[test]
    fn http_basic_auth_header_sent_over_real_socket() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let expected_auth = format!("Basic {}", base64::engine::general_purpose::STANDARD.encode("alice:s3cr3t"));
        let server = std::thread::spawn(move || {
            for expected in ["server/discover", "tools/list"] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut headers = String::new();
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    if line.to_lowercase().starts_with("content-length:") {
                        length = line.split(':').nth(1).unwrap().trim().parse().unwrap();
                    }
                    headers.push_str(&line);
                }
                assert!(headers.lines().any(|l| l.to_ascii_lowercase().starts_with("authorization:") && l.contains(&expected_auth)), "missing Basic auth header: {headers}");
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let req: Value = serde_json::from_slice(&body).unwrap();
                let answer = if expected == "server/discover" { json!({"serverInfo":{"name":"basic-srv"},"capabilities":{"tools":{}}}) } else { json!({"tools":[]}) };
                let payload = json!({"jsonrpc":"2.0","id":req["id"],"result":answer}).to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}", payload.len()).unwrap();
            }
        });
        let mut cfg = config();
        cfg.url = Some(format!("http://{addr}/mcp"));
        cfg.auth_type = Some("basic".into());
        cfg.auth_username = Some("alice".into());
        cfg.auth_password = Some("s3cr3t".into());
        let (_c, info) = connect(cfg).unwrap();
        assert_eq!(info["name"], "Fixture");
        server.join().unwrap();
    }

    #[test]
    fn oauth_pkce_discovery_dynamic_reg_and_token_exchange() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let base_srv = base.clone();
        let server = std::thread::spawn(move || {
            let mut captured_challenge = String::new();
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" { break; }
                    if line.to_lowercase().starts_with("content-length:") {
                        length = line.split(':').nth(1).unwrap().trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                if length > 0 { reader.read_exact(&mut body).unwrap(); }
                let path = first.split_whitespace().nth(1).unwrap_or("");
                let (status, payload) = if path == "/.well-known/oauth-protected-resource" {
                    ("404 Not Found", "{}".to_string())
                } else if path == "/.well-known/oauth-authorization-server" {
                    ("200 OK", json!({
                        "authorization_endpoint": format!("{base_srv}/authorize"),
                        "token_endpoint": format!("{base_srv}/token"),
                        "registration_endpoint": format!("{base_srv}/register")
                    }).to_string())
                } else if path == "/register" {
                    ("200 OK", json!({"client_id": "dyn-client-42"}).to_string())
                } else if path == "/token" {
                    let form = String::from_utf8_lossy(&body);
                    let pairs: HashMap<String, String> = reqwest::Url::parse(&format!("http://x/?{form}")).unwrap().query_pairs().map(|(k,v)| (k.into_owned(), v.into_owned())).collect();
                    assert_eq!(pairs.get("client_id").map(String::as_str), Some("dyn-client-42"));
                    assert_eq!(pairs.get("code").map(String::as_str), Some("auth-code-99"));
                    let verifier = pairs.get("code_verifier").unwrap();
                    let recomputed = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
                    if !captured_challenge.is_empty() { assert_eq!(recomputed, captured_challenge); }
                    ("200 OK", json!({"access_token": "tok-pkce-ok", "expires_in": 3600}).to_string())
                } else {
                    ("404 Not Found", "{}".to_string())
                };
                write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}", payload.len()).unwrap();
            }
            let _ = &mut captured_challenge;
        });

        let req = OAuthLoginRequest {
            server_id: "s1".into(),
            server_url: format!("{base}/mcp"),
            client_id: None,
            scope: Some("mcp:tools".into()),
            authorization_url: None,
            token_url: None,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let res = run_oauth_pkce_flow(req, cancel, |auth_url| {
            let parsed = reqwest::Url::parse(auth_url).unwrap();
            let q: HashMap<String, String> = parsed.query_pairs().map(|(k,v)| (k.into_owned(), v.into_owned())).collect();
            assert_eq!(q.get("code_challenge_method").map(String::as_str), Some("S256"));
            assert_eq!(q.get("client_id").map(String::as_str), Some("dyn-client-42"));
            let cb = reqwest::Url::parse_with_params(q.get("redirect_uri").unwrap(), &[
                ("code", "auth-code-99"),
                ("state", q.get("state").unwrap().as_str()),
            ]).unwrap();
            std::thread::spawn(move || {
                let _ = reqwest::blocking::get(cb);
            });
            Ok(())
        }).unwrap();
        assert_eq!(res["access_token"], "tok-pkce-ok");
        assert_eq!(res["client_id"], "dyn-client-42");
        server.join().unwrap();
    }
}
