import { ReactNode, useEffect, useRef, useState } from "react";
import "./App.css";
import { useEngine } from "./useEngine";
import { Json } from "./api";
import { GPU_REFRESH_CHOICES, loadGpuRefresh, saveGpuRefresh, useGpu } from "./useGpu";
import { EngineConfig, loadConfig, saveConfig } from "./config";
import { LangContext, translate } from "./i18n";
import { IconChat, IconDoctor, IconLock, IconModels, IconMonitor, IconServer, IconSettings, IconSetup, IconWorkbench } from "./icons";
import { ToastHost } from "./toast";
import { ChatWorkspace } from "./screens/ChatWorkspace";
import { Models } from "./screens/Models";
import { Settings } from "./screens/Settings";
import { Monitor } from "./screens/Monitor";
import { Server, StatusPill } from "./screens/Server";
import { Doctor } from "./screens/Doctor";
import { TelemetryCtx, useTelemetry } from "./useTelemetry";
import { engineUrl } from "./api";
import { isNative } from "./native";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { invoke } from "@tauri-apps/api/core";
import { Workbench } from "./screens/Workbench";
import { portableOptions, useOptions } from "./options";
import { PALETTE_KEYS } from "./themes";
import { Setup } from "./screens/Setup";

type Tab = "chat" | "models" | "settings" | "monitor" | "server" | "doctor" | "workbench" | "setup";

const NAV: { id: Tab; label: string; icon: ReactNode; sepBefore?: boolean }[] = [
  { id: "chat", label: "Chat", icon: <IconChat /> },
  { id: "models", label: "Models", icon: <IconModels /> },
  { id: "workbench", label: "Workbench", icon: <IconWorkbench /> },
  { id: "server", label: "Server", icon: <IconServer />, sepBefore: true },
  { id: "monitor", label: "Monitor", icon: <IconMonitor /> },
  { id: "doctor", label: "Diagnostics", icon: <IconDoctor /> },
  { id: "settings", label: "Settings", icon: <IconSettings /> },
  { id: "setup", label: "First launch", icon: <IconSetup />, sepBefore: true },
];

export default function App() {
  const [options] = useOptions();
  const [cfg, setCfg] = useState<EngineConfig>(loadConfig);
  const [tab, setTab] = useState<Tab>(() => {
    try {
      const saved = localStorage.getItem("q.tab") as Tab | null;
      if (saved) return saved;
    } catch {
      /* ignore */
    }
    const configured = Boolean(cfg.model || cfg.wsl_python.trim() || cfg.python_path.trim());
    return configured ? "chat" : "setup";
  });
  const { state, history } = useEngine();
  const [generating, setGenerating] = useState(false);
  // GPU is read only when someone looks at it: the chat's bottom line or the Monitor tab.
  // The engine's own `gpu` (GPU of the machine that generates) wins over the local NVML reading.
  const [gpuRefresh, setGpuRefresh] = useState<number>(loadGpuRefresh);
  // The bottom block is on every tab, so the GPU is always read (2 s when idle, faster while generating).
  // Live counters of any request the engine runs (this chat, a phone, a browser).
  const tel = useTelemetry(generating, state.status === "online", gpuRefresh);
  const busy = generating || !!tel?.live;
  const backupSettings = useRef({ options, cfg }); backupSettings.current = { options, cfg };
  // An engine on this PC: NVML here is the same GPU and can be read faster than /api/info is polled.
  const localEngine = /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:|\/|$)/i.test(engineUrl());
  const engineGpu = (state.info as Json | undefined)?.gpu ?? state.info?.engine?.gpu;
  const gpu = useGpu(true, busy, localEngine ? undefined : engineGpu, gpuRefresh, tab === "monitor");
  const cycleGpuRefresh = () => {
    const i = (GPU_REFRESH_CHOICES as readonly number[]).indexOf(gpuRefresh);
    const next = GPU_REFRESH_CHOICES[(i + 1) % GPU_REFRESH_CHOICES.length];
    setGpuRefresh(next);
    saveGpuRefresh(next);
  };
  const [navMin, setNavMin] = useState(() => {
    try {
      return localStorage.getItem("q.nav.min") === "1";
    } catch {
      return false;
    }
  });
  const toggleNav = () =>
    setNavMin((v) => {
      try {
        localStorage.setItem("q.nav.min", v ? "0" : "1");
      } catch {
        /* ignore */
      }
      return !v;
    });
  const lang = cfg.language === "ru" ? "ru" : "en";
  const t = (s: string, v?: Record<string, string | number>) => translate(lang, s, v);

  useEffect(() => {
    try {
      localStorage.setItem("q.tab", tab);
    } catch {
      /* ignore */
    }
  }, [tab]);

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  // Theme: dark unless chosen otherwise; "auto" follows the OS and its changes.
  useEffect(() => {
    const mode = cfg.theme || "dark";
    const mq = window.matchMedia("(prefers-color-scheme: light)");
    const apply = () => {
      const resolved = mode === "auto" ? (mq.matches ? "light" : "dark") : mode;
      document.documentElement.dataset.theme = resolved;
    };
    apply();
    // The native title bar follows too (null = the OS decides).
    if (isNative()) getCurrentWindow().setTheme(mode === "auto" ? null : mode).catch(() => {});
    if (mode !== "auto") return;
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [cfg.theme]);

  // Interface size, independent of the system scale.
  useEffect(() => {
    const scale = cfg.ui_scale || 1;
    document.documentElement.style.setProperty("--ui-scale", String(scale));
    document.body.style.zoom = String(scale);
  }, [cfg.ui_scale]);

  const updateCfg = (c: EngineConfig) => {
    setCfg(c);
    saveConfig(c);
  };
  useEffect(() => {
    const open = () => { setTab("workbench"); setTimeout(() => document.getElementById("requests")?.scrollIntoView(), 50); };
    window.addEventListener("q.open-workbench", open); return () => window.removeEventListener("q.open-workbench", open);
  }, []);
  useEffect(() => {
    document.documentElement.dataset.contrast = options.highContrast ? "high" : "normal";
    for (const key of PALETTE_KEYS) document.documentElement.style.removeProperty(key);
    if (!options.highContrast) for (const [key, color] of Object.entries(options.customPalette || {})) document.documentElement.style.setProperty(key, color);
    if (isNative()) void invoke("desktop_preferences", { closeToTray: options.closeToTray }).catch(() => {});
  }, [options.highContrast, options.customPalette, options.closeToTray]);
  useEffect(() => {
    if (!isNative() || !options.autoBackup) return;
    const backup = async () => {
      const { options: current, cfg: config } = backupSettings.current;
      const { api_key: _key, ...settings } = config;
      try { await invoke("store_write", { name: "preferences.json", content: JSON.stringify({ options: portableOptions(current), engine: settings }) }); await invoke("store_backup", { keep: current.backupKeep }); }
      catch (error) { console.error("Chat backup failed", error); }
    };
    const timer = setInterval(() => { void backup(); }, Math.max(1, options.backupEveryMinutes) * 60000);
    return () => clearInterval(timer);
  }, [options.autoBackup, options.backupEveryMinutes]);


  return (
    <LangContext.Provider value={lang}>
    <TelemetryCtx.Provider value={tel}>
      <div className={`app ${navMin ? "nav-min" : ""}`}>
        <aside className="side">
          <div className="brand">
            <img src="/logo.png" alt="" />
            <div>
              <b>Quintessentia</b>
              <small>{state.info?.version ? `v${state.info.version}` : "desktop"}</small>
            </div>
          </div>
          <nav>
            {NAV.map((n) => (
              <div key={n.id}>
                {n.sepBefore && <div className="nav-sep" />}
                <button className={tab === n.id ? "on" : ""} style={{ width: "100%" }} onClick={() => setTab(n.id)} title={t(n.label)}>
                  {n.icon}
                  <span>{t(n.label)}</span>
                </button>
              </div>
            ))}
          </nav>
          <div className="side-foot">
            <StatusPill engine={state} />
            <button className="iconbtn navtoggle" onClick={toggleNav} title={navMin ? t("Expand menu") : t("Collapse menu")} aria-label={navMin ? t("Expand menu") : t("Collapse menu")}>
              {navMin ? "»" : "«"}
            </button>
          </div>
        </aside>

        <main className="main">
          <div className="screen">
            {/* Chat stays mounted so a running answer and the scroll position survive tab switches. */}
            <div className="keep" hidden={tab !== "chat"}>
              <ChatWorkspace
                catalogActive={tab === "chat"}
                engine={state}
                gpu={gpu}
                cfg={cfg}
                onCfg={updateCfg}
                onBusy={setGenerating}
                gpuRefresh={gpuRefresh}
                onCycleGpuRefresh={cycleGpuRefresh}
                onOpenServer={() => setTab("server")}
              />
            </div>
            {tab === "models" && <Models engine={state} cfg={cfg} onPick={(m) => updateCfg({ ...cfg, model: m || null })} />}
            {tab === "settings" && <Settings cfg={cfg} onChange={updateCfg} />}
            {tab === "monitor" && <Monitor engine={state} history={history} gpu={gpu} />}
            {tab === "server" && <Server engine={state} cfg={cfg} onChange={updateCfg} />}
            <div className="keep" hidden={tab !== "setup"}><Setup cfg={cfg} onChange={updateCfg} onServer={() => setTab("server")} /></div>
            {tab === "doctor" && <Doctor engine={state} cfg={cfg} />}
            <div className="keep" hidden={tab !== "workbench"}><Workbench cfg={cfg} onCfg={updateCfg} busy={busy} /></div>
          </div>
          <footer className="statusbar">
            <span className="sb-model" title={state.info?.model_id || ""}>{state.info?.model_id || t("no model loaded")}</span>
            {state.status === "online" && state.info?.engine?.execution_device && (
              <span
                className={`sb-dev ${String(state.info.engine.execution_device).startsWith("cpu") ? "warn" : ""}`}
                title={
                  String(state.info.engine.execution_device).startsWith("cpu")
                    ? t("Running on CPU")
                    : `${t("Runs on")}: ${state.info.engine.execution_device}`
                }
              >
                {String(state.info.engine.execution_device).startsWith("cpu") ? "CPU" : "CUDA"}
              </span>
            )}
            {/* The chat (always mounted) puts its generation + GPU stats here; shown on every tab. */}
            <span id="statusbar-live" className="sb-live" hidden={tab === "setup" && state.status !== "online"} />
            {cfg.require_auth && <span className="row" title={t("Key protection")} aria-label={t("Key protection")}><IconLock small /></span>}
            <span className="grow" />
            <span>
              {state.status === "online"
                ? t("connected")
                : state.status === "connecting"
                  ? t("connecting…")
                  : t("no connection: {e}", { e: t(state.error) })}
            </span>
          </footer>
        </main>
      </div>
      <ToastHost />
    </TelemetryCtx.Provider>
    </LangContext.Provider>
  );
}
