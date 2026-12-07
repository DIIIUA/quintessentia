import { useEffect, useRef, useState } from "react";
import { Json } from "../api";
import { EngineConfig, previewCommand } from "../config";
import { connectToLaunched, launchArgs } from "../engineActions";
import { IconCheck, IconCopy, IconFolder } from "../icons";
import { launchMode } from "../setupConfig";
import { EngineStatus, GpuProcess, engineLogs, engineStart, engineStatus, engineStop, gpuProcesses, isNative, openLogsDir, portStatus } from "../native";
import { fmtGiB, useLocalModels, useWslDistros } from "../useLocalModels";
import { useT } from "../i18n";
import { WslMemoryCard } from "./WslMemoryCard";

type PortState = "checking" | "free" | "forwarded" | "busy" | "unknown";

/**
 * Start / stop the engine and show its log. Polls only while this card is on screen.
 * The engine runs in WSL (Windows) or directly (Linux).
 */
export function EngineControl({
  cfg,
  onChange,
  externalOnline = false,
  preflight = null,
  engineFailed = false,
  failureReason,
  partialLayers = false,
}: {
  cfg: EngineConfig;
  onChange: (c: EngineConfig) => void;
  externalOnline?: boolean;
  preflight?: Json | null;
  engineFailed?: boolean;
  failureReason?: string;
  partialLayers?: boolean;
}) {
  const t = useT();
  const [status, setStatus] = useState<EngineStatus>({ running: false });
  const [lines, setLines] = useState<string[]>([]);
  const [busy, setBusy] = useState<"" | "starting" | "stopping">("");
  const [note, setNote] = useState<{ kind: "err" | "warn" | "ok"; text: string } | null>(null);
  const [follow, setFollow] = useState(true);
  const [copiedWhat, setCopiedWhat] = useState<"" | "cmd" | "log">("");
  const [port, setPort] = useState<PortState>("unknown");
  const [vramHogs, setVramHogs] = useState<GpuProcess[]>([]);
  const next = useRef(0);
  const logBox = useRef<HTMLPreElement>(null);
  const native = isNative();
  const mode = launchMode(cfg);
  const models = useLocalModels(cfg);
  const distros = useWslDistros();

  // Engine status + log, once a second while this card is visible.
  useEffect(() => {
    if (!native) return;
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const [s, chunk] = await Promise.all([engineStatus(), engineLogs(next.current)]);
        if (!alive) return;
        setStatus(s);
        if (chunk.lines.length) setLines((old) => [...old, ...chunk.lines].slice(-1500));
        next.current = chunk.next;
      } catch {
        /* ignore one failed poll */
      } finally {
        if (alive) timer = window.setTimeout(tick, 1000);
      }
    };
    tick();
    return () => {
      alive = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [native]);

  useEffect(() => {
    if (follow && logBox.current) logBox.current.scrollTop = logBox.current.scrollHeight;
  }, [lines, follow]);

  // A port conflicts only where the engine will listen: inside WSL in WSL mode
  // (a Windows portproxy that forwards into WSL is fine), on this OS otherwise.
  const checkPort = async (p: number): Promise<PortState> => {
    const s = await portStatus(p, mode === "wsl" ? cfg.wsl_distro : undefined);
    if (mode === "wsl") return s.wsl_free === false ? "busy" : s.host_free ? "free" : "forwarded";
    return s.host_free ? "free" : "busy";
  };

  // Live port badge: on change (after a short pause in typing) and every 10 s while stopped.
  useEffect(() => {
    if (!native || status.running) return;
    let alive = true;
    let timer: number | undefined;
    const run = async () => {
      try {
        const st = await checkPort(cfg.port);
        if (alive) setPort(st);
      } catch {
        if (alive) setPort("unknown");
      } finally {
        if (alive) timer = window.setTimeout(run, 10000);
      }
    };
    setPort("checking");
    timer = window.setTimeout(run, 400);
    return () => {
      alive = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [native, status.running, cfg.port, mode, cfg.wsl_distro]); // eslint-disable-line react-hooks/exhaustive-deps

  async function findFreePort(from: number): Promise<number | null> {
    // Skip 8788: the engine's own LAN beacon uses it by default.
    for (let p = from; p < from + 20; p++) {
      if (p === 8788) continue;
      const st = await checkPort(p);
      if (st === "free" || st === "forwarded") return p;
    }
    return null;
  }

  async function start() {
    setNote(null);
    if (!cfg.model) {
      setNote({ kind: "warn", text: t("Choose a model first.") });
      return;
    }
    const st = await checkPort(cfg.port);
    setPort(st);
    if (st === "busy") {
      const alt = await findFreePort(cfg.port + 1);
      setNote({
        kind: "warn",
        text: alt
          ? t("Port {p} is busy (another engine may be running there). Free port: {a}.", { p: cfg.port, a: alt })
          : t("Port {p} is busy.", { p: cfg.port }),
      });
      if (alt) onChange({ ...cfg, port: alt });
      return;
    }
    setBusy("starting");
    try {
      await engineStart(await launchArgs(cfg));
      // The app talks to the engine it just started.
      connectToLaunched(cfg);
      setNote({ kind: "ok", text: t("Starting. Loading a model can take a while; the log shows progress.") });
    } catch (e) {
      setNote({ kind: "err", text: String(e) });
    } finally {
      setBusy("");
    }
  }

  async function stop() {
    setBusy("stopping");
    try {
      await engineStop();
    } catch (e) {
      setNote({ kind: "err", text: String(e) });
    } finally {
      setBusy("");
    }
  }

  const refreshVramHogs = () => {
    if (!native) return;
    void gpuProcesses().then(setVramHogs).catch(() => setVramHogs([]));
  };

  useEffect(() => {
    if (!native || (status.running && !partialLayers)) {
      setVramHogs([]);
      return;
    }
    refreshVramHogs();
  }, [native, status.running, status.exitCode, partialLayers]); // eslint-disable-line react-hooks/exhaustive-deps

  const exited = !status.running && status.exitCode != null;
  const hogTotalMib = vramHogs.reduce((s, p) => s + p.used_mib, 0);
  const vramLowWarn =
    vramHogs.length > 0 &&
    ((!status.running &&
      (hogTotalMib >= 1024 ||
        lines.slice(-15).some((l) => /Not enough free VRAM/i.test(l)) ||
        (Array.isArray(preflight?.warnings) && preflight.warnings.some((w: unknown) => /Not enough free VRAM/i.test(String(w)))))) ||
      (partialLayers && hogTotalMib >= 1024));
  const portLabel: Record<PortState, string> = {
    checking: t("checking…"),
    free: t("free"),
    forwarded: t("forwarded to WSL, OK"),
    busy: t("busy"),
    unknown: "—",
  };
  const showDistroPicker = mode === "wsl" && (distros?.list.length ?? 0) > 1;
  const modelKnown = models.list.some((m) => m.name === cfg.model);

  return (
    <section className="card">
      <div className="row between">
        <h2>{t("Engine")}</h2>
        <span className={`pill ${engineFailed ? "bad" : status.running || externalOnline ? "ok" : exited ? "bad" : ""}`}>
          <i />
          {engineFailed
            ? t("engine error") + (status.pid ? ` · PID ${status.pid}` : "")
            : status.running
              ? t("running") + (status.pid ? ` · PID ${status.pid}` : "")
              : externalOnline
                ? t("running outside the app")
                : exited
                  ? t("exited with code {c}", { c: status.exitCode ?? "?" })
                  : t("not running")}
        </span>
      </div>

      {!native && <p className="muted small">{t("Starting the engine works in the desktop app, not in a browser preview.")}</p>}

      <div className="row gap wrap">
        <label className="field-inline grow">
          <span>{t("Model")}</span>
          <select
            className="grow"
            value={cfg.model || ""}
            disabled={status.running}
            onChange={(e) => onChange({ ...cfg, model: e.target.value || null })}
          >
            <option value="">{models.status === "loading" ? t("loading list…") : t("— choose a model —")}</option>
            {models.list.map((m) => (
              <option key={m.name} value={m.name} disabled={m.status !== "available"}>
                {m.name} · {(m.format || "?").toUpperCase()} · {fmtGiB(m.weight_bytes)}
                {m.status !== "available" ? ` · ${m.status}` : ""}
              </option>
            ))}
            {cfg.model && !modelKnown && <option value={cfg.model}>{cfg.model}</option>}
          </select>
        </label>
        <button className="btn ghost" onClick={models.reload} disabled={models.status === "loading"} title={t("Refresh the list")} aria-label={t("Refresh the list")}>
          ⟳
        </button>
      </div>
      {models.status === "error" && <p className="err small">{t("Could not read the model list: {e}", { e: models.error || "" })}</p>}

      <div className="row gap wrap" style={{ marginTop: 12 }}>
        <label className="field-inline">
          <span>{t("Port")}</span>
          <input type="number" value={cfg.port} disabled={status.running} onChange={(e) => onChange({ ...cfg, port: Number(e.target.value) || 8787 })} />
          {!status.running && <span className={`portbadge ${port}`}>{portLabel[port]}</span>}
        </label>
        <label className="field-inline">
          <span>{t("Address")}</span>
          <select value={cfg.host} disabled={status.running} onChange={(e) => onChange({ ...cfg, host: e.target.value })}>
            <option value="0.0.0.0">{t("0.0.0.0: whole local network")}</option>
            <option value="127.0.0.1">{t("127.0.0.1: this PC only")}</option>
          </select>
        </label>
        <span className="grow" />
        {status.running ? (
          <button className="btn danger" disabled={!native || busy !== ""} onClick={stop}>
            {busy === "stopping" ? t("Stopping…") : t("Stop engine")}
          </button>
        ) : (
          <button className="btn primary" disabled={!native || busy !== "" || !cfg.model} onClick={start}>
            {busy === "starting" ? t("Starting…") : t("Start engine")}
          </button>
        )}
      </div>

      <details className="advanced">
        <summary>{t("Launch command")}</summary>
        <pre className="cmd">{previewCommand(cfg, "serve")}</pre>
        <button
          className="btn ghost sm"
          onClick={() => {
            void navigator.clipboard.writeText(previewCommand(cfg, "serve")).then(() => {
              setCopiedWhat("cmd");
              window.setTimeout(() => setCopiedWhat(""), 1500);
            }).catch(() => {});
          }}
        >
          {copiedWhat === "cmd" ? <><IconCheck small /> {t("Copied")}</> : <><IconCopy small /> {t("Copy command")}</>}
        </button>
      </details>

      {showDistroPicker && (
        <div className="row gap wrap" style={{ marginTop: 10 }}>
          <label className="field-inline">
            <span>{t("WSL distro")}</span>
            <select value={cfg.wsl_distro} disabled={status.running} onChange={(e) => onChange({ ...cfg, wsl_distro: e.target.value })}>
              <option value="">{t("default ({d})", { d: distros?.default || "?" })}</option>
              {distros!.list.map((d) => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>
          </label>
        </div>
      )}

      {mode === "wsl" && <WslMemoryCard disabled={status.running} />}

      {engineFailed && (
        <p className="err small" style={{ marginTop: 8 }}>
          {t("Engine runtime hit an internal error. Restart the engine.")}
          {failureReason ? ` (${failureReason})` : ""}
        </p>
      )}

      {vramLowWarn && (
        <div className="row wrap gap small warn-text" style={{ marginTop: 8 }}>
          <span>
            <b>{t("VRAM used by other apps")}:</b>{" "}
            {vramHogs
              .slice(0, 4)
              .map((p) => `${p.name} (${p.used_mib} MiB)`)
              .join(", ")}
          </span>
          <button className="btn ghost sm" onClick={refreshVramHogs} title={t("Refresh the list")} aria-label={t("Refresh the list")}>
            ⟳
          </button>
        </div>
      )}

      {preflight && (
        <div className="small muted" style={{ marginTop: 8 }}>
          <span>
            {t("Doctor preflight (advisory)")}:{" "}
            <b className={preflight.warnings?.length ? "warn-text" : ""}>
              {preflight.ok ? t("ready") : t("notes")}
            </b>
            {preflight.comparison?.predicted_ram_requested_mib != null &&
              ` · RAM ~${(Number(preflight.comparison.predicted_ram_requested_mib) / 1024).toFixed(1)} GiB`}
            {preflight.comparison?.predicted_resident_layers != null &&
              ` · ${preflight.comparison.predicted_resident_layers}/${preflight.comparison.layers_total ?? "?"} ${t("layers")}`}
          </span>
          {Array.isArray(preflight.warnings) && preflight.warnings.length > 0 && (
            <p className="warn-text small" style={{ marginTop: 4 }}>{preflight.warnings[0]}</p>
          )}
        </div>
      )}

      <details className="advanced">
        <summary>{t("Advanced")}</summary>
        <div className="row gap wrap">
          <label className="field-inline">
            <span>{t("Run in")}</span>
            <select value={cfg.launch_mode} onChange={(e) => onChange({ ...cfg, launch_mode: e.target.value as EngineConfig["launch_mode"] })}>
              <option value="">{t("auto ({m})", { m: launchMode({ ...cfg, launch_mode: "" }) === "wsl" ? "WSL" : t("directly") })}</option>
              <option value="wsl">WSL</option>
              <option value="native">{t("directly")}</option>
            </select>
          </label>
          {mode === "wsl" && (
            <label className="field-inline grow">
              <span>{t("Engine folder in WSL")}</span>
              <input className="mono grow" defaultValue={cfg.wsl_repo} onBlur={(e) => onChange({ ...cfg, wsl_repo: e.target.value.trim() || "~/quintessentia" })} />
            </label>
          )}
          {mode === "wsl" && (
            <label className="field-inline grow">
              <span>{t("Python in WSL (optional)")}</span>
              <input className="mono grow" value={cfg.wsl_python} placeholder={t("empty = find automatically")} onChange={(e) => onChange({ ...cfg, wsl_python: e.target.value })} />
            </label>
          )}
        </div>
      </details>

      {note && <p className={`small ${note.kind === "err" ? "err" : note.kind === "warn" ? "warn-text" : "muted"}`} style={{ marginTop: 10 }}>{note.text}</p>}

      <div className="row between wrap gap" style={{ marginTop: 12 }}>
        <span className="muted small" title={status.logPath || undefined}>
          {t("Engine log")}
          {status.logPath ? ` · ${status.logPath}` : ""}
        </span>
        <div className="row gap">
          {native && (
            <button
              className="btn ghost sm"
              onClick={() => void openLogsDir().catch((e) => setNote({ kind: "err", text: String(e) }))}
              title={status.logPath || t("Open log folder")}
            >
              <IconFolder small /> {t("Open folder")}
            </button>
          )}
          <button
            className="btn ghost sm"
            disabled={!lines.length}
            onClick={() => {
              void navigator.clipboard.writeText(lines.join("\n")).then(() => {
                setCopiedWhat("log");
                window.setTimeout(() => setCopiedWhat(""), 1500);
              }).catch(() => {});
            }}
          >
            {copiedWhat === "log" ? <><IconCheck small /> {t("Copied")}</> : <><IconCopy small /> {t("Copy log")}</>}
          </button>
          <button className="btn ghost sm" disabled={!lines.length} onClick={() => setLines([])}>
            {t("Clear log")}
          </button>
          <label className="field-inline small">
            <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} style={{ width: "auto" }} />
            <span>{t("follow")}</span>
          </label>
        </div>
      </div>
      <pre className="enginelog" ref={logBox}>{lines.length ? lines.join("\n") : t("No output yet.")}</pre>
    </section>
  );
}
