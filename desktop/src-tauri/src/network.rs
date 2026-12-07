//! Which address other devices on the LAN should use to reach the engine.
//!
//! Linux (native engine): the engine runs on this machine and sees the real LAN address itself;
//!   we only list this machine's addresses.
//! Windows + WSL engine: the engine sees only the WSL-internal address. LAN devices reach it through
//!   a `netsh portproxy` on Windows that must point at the *current* WSL address
//!   (it changes after a WSL restart). Those checks exist only on Windows.

use serde::Serialize;

#[derive(Serialize, Default)]
pub struct NetInfo {
    /// This machine's LAN IPv4 addresses, best first (virtual WSL/Hyper-V/VPN ranked last or dropped).
    host_ips: Vec<String>,
    /// WSL side (Windows only, WSL mode).
    wsl_ip: Option<String>,
    /// Windows end of the WSL virtual network (excluded from host_ips).
    wsl_gateway: Option<String>,
    /// portproxy rules for the port: (listen address, target address, target port).
    forwards: Vec<(String, String, u16)>,
}

/// Lower is better: home/office networks first, then other private ranges, VPN/CGNAT last.
fn rank(ip: &std::net::Ipv4Addr) -> u8 {
    let o = ip.octets();
    match o {
        [192, 168, ..] => 0,
        [10, ..] => 1,
        [172, b, ..] if (16..=31).contains(&b) => 2, // Docker/Hyper-V switches usually
        [100, b, ..] if (64..=127).contains(&b) => 4, // CGNAT / VPN tunnels
        _ => 3,
    }
}

fn host_ips(exclude: Option<&str>) -> Vec<String> {
    let mut ips: Vec<std::net::Ipv4Addr> = if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .filter(|i| !i.is_loopback())
        .filter_map(|i| match i.ip() {
            std::net::IpAddr::V4(v4) if !v4.is_link_local() => Some(v4),
            _ => None,
        })
        .filter(|v4| Some(v4.to_string().as_str()) != exclude)
        .collect();
    ips.sort_by_key(rank);
    ips.dedup();
    ips.into_iter().map(|i| i.to_string()).collect()
}

#[cfg(windows)]
fn quiet(cmd: &mut std::process::Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null());
}

/// WSL address and the Windows end of its network, asked from inside the distro.
#[cfg(windows)]
fn wsl_addresses(distro: &str) -> (Option<String>, Option<String>) {
    let mut c = std::process::Command::new("wsl.exe");
    if !distro.trim().is_empty() {
        c.args(["-d", distro.trim()]);
    }
    c.args(["--exec", "sh", "-c", "hostname -I; ip route show default"]);
    quiet(&mut c);
    let Ok(out) = c.output() else { return (None, None) };
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let mut lines = text.lines();
    let ip = lines.next().and_then(|l| l.split_whitespace().find(|t| t.parse::<std::net::Ipv4Addr>().is_ok())).map(String::from);
    let gw = text
        .lines()
        .find(|l| l.starts_with("default via "))
        .and_then(|l| l.split_whitespace().nth(2))
        .map(String::from);
    (ip, gw)
}

/// `netsh interface portproxy show v4tov4`: the header is localized, the rows are just
/// four columns of addresses and ports, so rows are recognised by shape.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn parse_portproxy_output(text: &str, port: u16) -> Vec<(String, String, u16)> {
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() != 4 {
                return None;
            }
            let lport: u16 = f[1].parse().ok()?;
            let cport: u16 = f[3].parse().ok()?;
            (lport == port).then(|| (f[0].to_string(), f[2].to_string(), cport))
        })
        .collect()
}

#[cfg(windows)]
fn portproxy_rules(port: u16) -> Vec<(String, String, u16)> {
    let mut c = std::process::Command::new("netsh");
    c.args(["interface", "portproxy", "show", "v4tov4"]);
    quiet(&mut c);
    let Ok(out) = c.output() else { return vec![] };
    parse_portproxy_output(&String::from_utf8_lossy(&out.stdout), port)
}

/// `wsl_distro`: Some (even "") = engine runs in WSL; None = native engine (Linux, or Windows native).
/// Never boots a stopped WSL2 VM just to inspect LAN addresses.
#[tauri::command]
pub async fn network_info(port: u16, wsl_distro: Option<String>) -> NetInfo {
    #[cfg(windows)]
    if let Some(d) = wsl_distro {
        let (wsl_ip, wsl_gateway) = if crate::engine::wsl_distro_is_running(&d) {
            wsl_addresses(&d)
        } else {
            (None, None)
        };
        return NetInfo {
            host_ips: host_ips(wsl_gateway.as_deref()),
            wsl_ip,
            wsl_gateway,
            forwards: portproxy_rules(port),
        };
    }
    let _ = (port, wsl_distro);
    NetInfo { host_ips: host_ips(None), ..Default::default() }
}

/// Points the LAN forward for `port` at the current WSL address and best-effort ensures
/// an inbound TCP rule exists for fresh Windows installs (without failing if a 3rd-party
/// firewall manages rules or if LAN discovery already works).
/// Needs admin rights: Windows asks the user through UAC; nothing happens without their consent.
#[tauri::command]
pub async fn fix_portproxy(port: u16, target: String) -> Result<(), String> {
    #[cfg(windows)]
    {
        if target.parse::<std::net::Ipv4Addr>().is_err() {
            return Err("bad target address".into());
        }
        // Zero embedded double-quotes so PowerShell -> RunAs -> cmd.exe argument parsing cannot misfire.
        let rule = format!("Quintessentia_LAN_TCP_{port}");
        let cmd_args = format!(
            "/c netsh interface portproxy delete v4tov4 listenport={port} listenaddress=0.0.0.0 >nul 2>&1 & \
             netsh interface portproxy add v4tov4 listenport={port} listenaddress=0.0.0.0 connectport={port} connectaddress={target} && \
             (netsh advfirewall firewall show rule name={rule} >nul 2>&1 || \
              netsh advfirewall firewall add rule name={rule} dir=in action=allow protocol=TCP localport={port} profile=private >nul 2>&1 || \
              ver >nul)"
        );
        let ps = format!(
            "$p = Start-Process -FilePath cmd.exe -ArgumentList '{cmd_args}' -Verb RunAs -WindowStyle Hidden -Wait -PassThru; exit $p.ExitCode"
        );
        return tauri::async_runtime::spawn_blocking(move || {
            let mut c = std::process::Command::new("powershell.exe");
            c.args(["-NoProfile", "-NonInteractive", "-Command", &ps]);
            quiet(&mut c);
            let status = c.status().map_err(|e| e.to_string())?;
            if status.success() {
                Ok(())
            } else {
                Err(format!("netsh failed or was cancelled ({status})"))
            }
        })
        .await
        .map_err(|e| e.to_string())?;
    }
    #[cfg(not(windows))]
    {
        let _ = (port, target);
        Err("only needed on Windows".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_localized_portproxy_table_and_ranks_lan_ips_first() {
        let ru_output = "\nСлушать ipv4:                 Подключиться к ipv4:\n\
                         Адрес           Порт        Адрес           Порт\n\
                         --------------- ----------  --------------- ----------\n\
                         0.0.0.0         8787        172.24.112.45   8787\n\
                         0.0.0.0         9000        172.24.112.45   9000\n";
        let rules = parse_portproxy_output(ru_output, 8787);
        assert_eq!(rules, vec![("0.0.0.0".to_string(), "172.24.112.45".to_string(), 8787)]);
        assert!(parse_portproxy_output(ru_output, 8080).is_empty());

        let lan: std::net::Ipv4Addr = "192.168.1.219".parse().unwrap();
        let wsl_sw: std::net::Ipv4Addr = "172.24.112.1".parse().unwrap();
        let tailscale: std::net::Ipv4Addr = "100.88.1.5".parse().unwrap();
        assert!(rank(&lan) < rank(&wsl_sw));
        assert!(rank(&wsl_sw) < rank(&tailscale));
    }
}
