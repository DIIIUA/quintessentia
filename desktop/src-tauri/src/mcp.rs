//! Explicitly connected MCP servers. Connections own only the processes they start.
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use std::collections::HashMap;
use std::io::{BufRead,BufReader,Read,Write};
use std::process::{Child,ChildStdin,Command,Stdio};
use std::sync::{Mutex,Arc,mpsc};
use std::time::Duration;
use base64::Engine;

const MODERN:&str="2026-07-28";
const LEGACY:&str="2025-11-25";
const LIMIT:u64=8*1024*1024;
#[derive(Clone,Deserialize,Serialize)]
pub struct Config {
    pub id:String,pub name:String,pub transport:String,pub command:Option<String>,
    #[serde(default)] pub args:Vec<String>,pub url:Option<String>,
    #[serde(default)] pub env:HashMap<String,String>,#[serde(default)] pub headers:HashMap<String,String>,
    pub cwd:Option<String>,pub protocol:Option<String>,
}
struct Pipe {child:Arc<Mutex<Child>>,input:ChildStdin,replies:mpsc::Receiver<Value>,stderr_tail:Arc<Mutex<String>>}
struct Connection {config:Config,pipe:Option<Pipe>,version:String,session:Option<String>,next:u64,tools:Vec<Value>}
#[derive(Default)]
pub struct McpState(Mutex<HashMap<String,Arc<Mutex<Connection>>>>,Mutex<HashMap<String,Arc<Mutex<Child>>>>);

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
            let mut req=crate::http::client()?.post(url).timeout(Duration::from_secs(if method=="server/discover"{10}else{120}))
                .header("Accept","application/json, text/event-stream").header("MCP-Protocol-Version",&self.version)
                .header("Mcp-Method",method);
            for(name,value)in &self.config.headers{req=req.header(name,value);}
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
        else {let mut req=crate::http::client()?.post(crate::http::url(self.config.url.as_deref().ok_or("URL required")?)?).timeout(Duration::from_secs(15)).header("Accept","application/json, text/event-stream").header("MCP-Protocol-Version",&self.version);for(n,v)in &self.config.headers{req=req.header(n,v);}if let Some(s)=&self.session{req=req.header("Mcp-Session-Id",s);}let r=req.json(&message).send().map_err(|e|e.without_url().to_string())?;if !r.status().is_success(){return Err(format!("MCP initialized HTTP {}",r.status()));}}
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
pub fn stop_all(state:&McpState){if let Ok(mut children)=state.1.lock(){for child in children.values(){stop_child(child);}children.clear();}if let Ok(mut connections)=state.0.lock(){connections.clear();}}
#[cfg(test)]mod tests{use super::*;
    fn config()->Config{Config{id:"fixture".into(),name:"Fixture".into(),transport:"http".into(),command:None,args:vec![],url:None,env:HashMap::new(),headers:HashMap::new(),cwd:None,protocol:Some(MODERN.into())}}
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
}
