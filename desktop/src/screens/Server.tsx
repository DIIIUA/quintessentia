import { useState } from "react";
import { engineUrl, setEngineUrl } from "../api";
import { EngineConfig, generateApiKey } from "../config";
import { EngineControl } from "./EngineControl";
import { LanAccess } from "./LanAccess";
import { ModelMismatch } from "./ModelMismatch";
import { EngineState } from "../useEngine";
import { useT } from "../i18n";
import { toast } from "../toast";

function readKey(): string {
  try {
    return localStorage.getItem("q.apiKey") || "";
  } catch {
    return "";
  }
}

function writeKey(k: string) {
  try {
    localStorage.setItem("q.apiKey", k);
  } catch {
    /* storage unavailable */
  }
}

export function Server({ engine, cfg, onChange }: { engine: EngineState; cfg: EngineConfig; onChange: (c: EngineConfig) => void }) {
  const t = useT();
  const [url, setUrl] = useState(engineUrl());
  const [connKey, setConnKey] = useState(readKey);
  const [showKey, setShowKey] = useState(false);
  const [copied, setCopied] = useState(false);
  const info = engine.info;

  // The key the engine will require. The app's own connection uses the same key.
  const setServerKey = (k: string) => {
    onChange({ ...cfg, api_key: k });
    setConnKey(k);
    writeKey(k);
  };

  const toggleAuth = (on: boolean) => {
    const k = on && !cfg.api_key ? generateApiKey() : cfg.api_key;
    onChange({ ...cfg, require_auth: on, api_key: k });
    if (on) {
      setConnKey(k);
      writeKey(k);
    }
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(cfg.api_key);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard blocked */
    }
  };

  const saveConn = () => {
    setEngineUrl(url.trim() || "http://127.0.0.1:8787");
    writeKey(connKey.trim());
    toast(t("Connection settings saved."), "ok");
  };

  const running = engine.status === "online";
  const engSnap = info?.engine;
  const engineFailed = Boolean(running && engSnap?.failed);
  const vp = engSnap?.vram_plan;
  const partialLayers = Boolean(
    running && vp && !vp.full_residency && Number(vp.resident_layers) > 0 && Number(vp.resident_layers) < Number(vp.layers_total),
  );
  const restartNeeded = running && !!info && info.require_auth !== cfg.require_auth;

  return (
    <div className="page">
      <header className="screen-head">
        <div>
          <h1>{t("Server")}</h1>
          <p className="muted">{t("Engine start, app connection and LAN access.")}</p>
        </div>
        <StatusPill engine={engine} />
      </header>

      <ModelMismatch engine={engine} cfg={cfg} />

      <EngineControl
        cfg={cfg}
        onChange={onChange}
        externalOnline={running}
        preflight={info?.doctor_preflight ?? null}
        engineFailed={engineFailed}
        failureReason={typeof engSnap?.failure_reason === "string" ? engSnap.failure_reason : undefined}
        partialLayers={partialLayers}
      />

      <LanAccess engine={engine} cfg={cfg} />

      <section className="card">
        <div className="row between">
          <h2>{t("Access protection")}</h2>
          <button className={`toggle ${cfg.require_auth ? "on" : ""}`} aria-pressed={cfg.require_auth} onClick={() => toggleAuth(!cfg.require_auth)}>
            <span />
          </button>
        </div>
        <p className="muted small">
          {cfg.require_auth
            ? t("The engine answers only requests with Authorization: Bearer <key>. Give this key to the devices and programs you trust.")
            : t("Off: anyone on the network who can reach the port can use the engine. Turn it on when the address is 0.0.0.0.")}
        </p>
        {cfg.require_auth && (
          <div className="keybox">
            <input
              className="grow mono"
              type={showKey ? "text" : "password"}
              value={cfg.api_key}
              onChange={(e) => setServerKey(e.target.value.trim())}
              autoComplete="off"
              spellCheck={false}
            />
            <button className="btn ghost" onClick={() => setShowKey(!showKey)}>{showKey ? t("Hide") : t("Show")}</button>
            <button className="btn ghost" onClick={copy} disabled={!cfg.api_key}>{copied ? t("Copied") : t("Copy")}</button>
            <button className="btn primary" onClick={() => setServerKey(generateApiKey())}>{t("Generate new key")}</button>
          </div>
        )}
        {cfg.require_auth && !cfg.api_key && <p className="err small">{t("Without a key the engine makes a random one and shows it only in its own console.")}</p>}
        {restartNeeded && <p className="warn-text small">{t("Restart the engine to apply protection changes.")}</p>}
        {!restartNeeded && running && cfg.require_auth && (
          <p className="muted small">{t("A new key takes effect after the engine restarts.")}</p>
        )}
      </section>

      <section className="card">
        <h2>{t("Local paths")}</h2>
        <p className="muted small">{t("Used to start the engine from the app.")}</p>
        <div className="row gap wrap" style={{ marginTop: 10 }}>
          <label className="field grow">
            <span>{t("Engine folder")}</span>
            <input
              className="mono"
              placeholder={t("empty = find automatically")}
              defaultValue={cfg.quintessentia_root}
              onBlur={(e) => onChange({ ...cfg, quintessentia_root: e.target.value.trim() })}
            />
          </label>
          <label className="field grow">
            <span>{t("Python for helpers")}</span>
            <input
              className="mono"
              placeholder={t("empty = find automatically")}
              defaultValue={cfg.python_path}
              onBlur={(e) => onChange({ ...cfg, python_path: e.target.value.trim() })}
            />
          </label>
        </div>
      </section>

      <section className="card">
        <h2>{t("App connection")}</h2>
        <div className="row gap wrap">
          <label className="field grow">
            <span>{t("Engine address")}</span>
            <input value={url} onChange={(e) => setUrl(e.target.value)} />
          </label>
          <label className="field grow">
            <span>{t("API key for this connection")}</span>
            <input type="password" value={connKey} onChange={(e) => setConnKey(e.target.value)} autoComplete="off" />
          </label>
          <button className="btn primary self-end" onClick={saveConn}>{t("Save")}</button>
        </div>
        <p className="muted small">{t("Fill in only when connecting to an engine on another computer. With protection on above, the app uses that key itself.")}</p>
        {engine.status === "offline" && <p className="err small">{t("No connection: {e}", { e: t(engine.error) })}</p>}
      </section>

      <section className="card">
        <h2>{t("Server passport")}</h2>
        {info ? (
          <dl className="kv cols-2">
            <dt>{t("Version")}</dt><dd>{info.version || "—"}</dd>
            <dt>{t("Host")}</dt><dd>{info.hostname || "—"}</dd>
            <dt>{t("Local web chat")}</dt><dd className="mono">{info.local_web_url || "—"}</dd>
            <dt>{t("Reported by the engine")}</dt><dd className="mono">{info.lan_web_url || "—"}</dd>
            <dt>{t("OpenAI-compatible API")}</dt><dd className="mono">{info.openai_base_url || "—"}</dd>
            <dt>{t("Key protection")}</dt><dd>{info.require_auth ? t("enabled") : t("disabled")}</dd>
            <dt>{t("Beacon port")}</dt><dd>{info.beacon_port ?? "—"}</dd>
            <dt>{t("Beacon: packets / replies")}</dt>
            <dd>{info.beacon_stats ? `${info.beacon_stats.packets_sent} / ${info.beacon_stats.discoveries_answered}` : "—"}</dd>
          </dl>
        ) : (
          <p className="muted">{t("Appears after connecting to the engine.")}</p>
        )}
      </section>
    </div>
  );
}

export function StatusPill({ engine }: { engine: EngineState }) {
  const t = useT();
  const failed = engine.status === "online" && Boolean(engine.info?.engine?.failed);
  const cls = failed ? "bad" : engine.status === "online" ? "ok" : engine.status === "connecting" ? "wait" : "bad";
  const txt = failed
    ? t("engine error")
    : engine.status === "online"
      ? t("engine running")
      : engine.status === "connecting"
        ? t("connecting…")
        : t("engine not responding");
  return (
    <span className={`pill ${cls}`}>
      <i />
      {txt}
    </span>
  );
}
