import { useEffect, useState } from "react";
import { EngineConfig } from "../config";
import { NetInfo, fixPortproxy, isNative, networkInfo } from "../native";
import { launchMode } from "../setupConfig";
import { EngineState } from "../useEngine";
import { useT } from "../i18n";

/**
 * The address other devices (phone, another PC, a browser) should use.
 * Linux: the engine runs on this machine and reports the right address itself.
 * Windows + WSL: the engine sees only its WSL-internal address; LAN devices come through a
 * Windows forward that must point at the current WSL address. This card checks exactly that.
 */
export function LanAccess({ engine, cfg }: { engine: EngineState; cfg: EngineConfig }) {
  const t = useT();
  const native = isNative();
  const mode = launchMode(cfg);
  const inWsl = mode === "wsl";
  const port = engine.info?.http_port ?? cfg.port;
  const [net, setNet] = useState<NetInfo | null>(null);
  const [fixing, setFixing] = useState(false);
  const [msg, setMsg] = useState<{ err: boolean; text: string } | null>(null);
  const [copied, setCopied] = useState(false);
  const [tick, setTick] = useState(0);

  // Asks wsl.exe/netsh, so: on open, when the engine changes, and every 30 s while visible.
  useEffect(() => {
    if (!native) return;
    let alive = true;
    networkInfo(port, inWsl ? cfg.wsl_distro : undefined)
      .then((n) => alive && setNet(n))
      .catch(() => {});
    const id = window.setTimeout(() => setTick((x) => x + 1), 30000);
    return () => {
      alive = false;
      window.clearTimeout(id);
    };
  }, [native, port, inWsl, cfg.wsl_distro, engine.status, tick]);

  if (!native) return null;

  const hostIp = net?.host_ips[0];
  const lanUrl = hostIp ? `http://${hostIp}:${port}` : engine.info?.lan_web_url;
  const fwd = net?.forwards.find((f) => f[0] === "0.0.0.0" || f[0] === "*") ?? net?.forwards[0];
  const fwdState: "none" | "ok" | "stale" | "na" = !inWsl ? "na" : !fwd ? "none" : fwd[1] === net?.wsl_ip ? "ok" : "stale";

  const copy = async () => {
    if (!lanUrl) return;
    try {
      await navigator.clipboard.writeText(lanUrl);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      /* clipboard blocked */
    }
  };

  const fix = async () => {
    if (!net?.wsl_ip) return;
    setFixing(true);
    setMsg(null);
    try {
      await fixPortproxy(port, net.wsl_ip);
      setMsg({ err: false, text: t("Forwarding updated.") });
      setTick((x) => x + 1);
    } catch (e) {
      setMsg({ err: true, text: String(e) });
    } finally {
      setFixing(false);
    }
  };

  return (
    <section className="card">
      <h2>{t("Access from other devices")}</h2>
      <div className="row gap wrap">
        <span className="mono lanurl">{lanUrl || "—"}</span>
        <button className="btn ghost" disabled={!lanUrl} onClick={copy}>{copied ? t("Copied") : t("Copy")}</button>
      </div>
      <p className="muted small" style={{ marginTop: 6 }}>
        {t("Open it on a phone or another computer in the same network; add /v1 for OpenAI-compatible apps.")}
      </p>
      {net && net.host_ips.length > 1 && (
        <p className="muted small">{t("Other addresses of this PC: {a}", { a: net.host_ips.slice(1).join(", ") })}</p>
      )}

      {inWsl && net && (
        <div className={`fwd ${fwdState}`}>
          {fwdState === "ok" && (
            <span>
              {t("Windows forwards {p} to WSL ({ip}) — devices in the network reach the engine.", { p: port, ip: net.wsl_ip ?? "?" })}
            </span>
          )}
          {fwdState === "stale" && (
            <span>
              {t("The Windows forward for {p} points to {old}, but WSL is now {ip}. Devices in the network cannot reach the engine.", {
                p: port,
                old: fwd![1],
                ip: net.wsl_ip ?? "?",
              })}
            </span>
          )}
          {fwdState === "none" && (
            <span>{t("No Windows forward for port {p}: only this PC reaches the engine.", { p: port })}</span>
          )}
          {(fwdState === "stale" || fwdState === "none") && net.wsl_ip && (
            <button className="btn primary" disabled={fixing} onClick={fix}>
              {fixing ? t("Waiting for permission…") : t("Fix (asks for admin rights)")}
            </button>
          )}
        </div>
      )}
      {inWsl && engine.info?.lan_ip && net?.wsl_ip && engine.info.lan_ip === net.wsl_ip && (
        <p className="muted small">{t("The engine itself reports {ip}: that is its address inside WSL, not in your network.", { ip: engine.info.lan_ip })}</p>
      )}
      {msg && <p className={`small ${msg.err ? "err" : "muted"}`}>{msg.text}</p>}
    </section>
  );
}
