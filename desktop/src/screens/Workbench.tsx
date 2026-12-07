import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { listen } from "@tauri-apps/api/event";
import { requestRecords, clearRequestRecords } from "../transport";
import { DesktopOptions, portableOptions, uid, useOptions } from "../options";
import { connectMcp, connections, disconnectMcp } from "../mcp";
import { EngineConfig } from "../config";
import { isNative, storePurge } from "../native";
import { useT } from "../i18n";
import { toast } from "../toast";
import { executeNative } from "../agentHost";
import { contrast, saveJson, validatePalette } from "../themes";
import { restartEngine } from "../engineActions";
import { MediaPanel } from "./MediaPanel";

type SubTab = "agent" | "mcp" | "media" | "presets" | "logs";

export function Workbench({ cfg, onCfg, busy }: { cfg: EngineConfig; onCfg: (next: EngineConfig) => void; busy: boolean }) {
  const t = useT();
  const [sub, setSub] = useState<SubTab>("agent");
  const [options, setOptions] = useOptions();
  const [, rerender] = useState(0);
  const [notice, setNotice] = useState("");
  const [connectionBusy, setConnectionBusy] = useState("");
  const [backups, setBackups] = useState<any[]>([]);
  const [confirmRestoreId, setConfirmRestoreId] = useState<string | null>(null);
  const [presetName, setPresetName] = useState("");
  const [command, setCommand] = useState("");
  const [terminal, setTerminal] = useState("");
  const [terminalBusy, setTerminalBusy] = useState(false);
  const abort = useRef<AbortController | undefined>(undefined);
  const terminalRun = useRef("");

  useEffect(() => {
    const onOpen = (event: Event) => {
      const detail = (event as CustomEvent).detail;
      if (detail === "requests") setSub("logs");
    };
    window.addEventListener("q.open-workbench", onOpen);
    return () => window.removeEventListener("q.open-workbench", onOpen);
  }, []);

  useEffect(() => {
    if (!isNative()) return;
    let disposed = false;
    let stop: (() => void) | undefined;
    void listen<{ runId: string; text: string; channel: string }>("agent-output", event => {
      if (event.payload.runId === terminalRun.current) setTerminal(text => (text + event.payload.text).slice(-200000));
    }).then(unlisten => {
      if (disposed) unlisten();
      else stop = unlisten;
    });
    return () => {
      disposed = true;
      stop?.();
    };
  }, []);

  const change = <K extends keyof DesktopOptions>(key: K, value: DesktopOptions[K]) => setOptions({ ...options, [key]: value });
  const act = async (work: () => Promise<unknown>) => {
    setNotice("");
    try {
      await work();
    } catch (error: any) {
      setNotice(String(error.message || error));
    }
  };
  const backupNow = async () => {
    const { api_key: _secret, ...engine } = cfg;
    await invoke("store_write", { name: "preferences.json", content: JSON.stringify({ options: portableOptions(options), engine }) });
    await invoke("store_backup", { keep: options.backupKeep });
    setBackups(await invoke("store_backups"));
  };
  const restoreBackup = async (id: string) => {
    setConfirmRestoreId(null);
    await invoke("store_restore_backup", { id });
    const raw = await invoke<string | null>("store_read", { name: "preferences.json" });
    if (raw) {
      const saved = JSON.parse(raw);
      if (saved.options) setOptions({ ...options, ...saved.options, alwaysAllow: [] });
      if (saved.engine) onCfg({ ...cfg, ...saved.engine });
    }
    window.location.reload();
  };
  const runCommand = async () => {
    const c = new AbortController();
    abort.current = c;
    setTerminalBusy(true);
    setTerminal("");
    const runId = uid();
    terminalRun.current = runId;
    try {
      await invoke("agent_begin", { runId });
      const result = await executeNative(runId, options.workspace, { function: { name: "run_shell", arguments: "" } }, { command, timeout_s: 300 }, c.signal);
      setTerminal(JSON.stringify(result, null, 2));
    } finally {
      setTerminalBusy(false);
      terminalRun.current = "";
    }
  };
  const importFile = (accept: string, callback: (content: string, name: string) => void | Promise<void>) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = accept;
    input.onchange = () => {
      const file = input.files?.[0];
      if (file) {
        if (file.size > 8 * 1024 * 1024) {
          setNotice(t("File exceeds 8 MiB."));
          return;
        }
        void act(async () => callback(await file.text(), file.name));
      }
    };
    input.click();
  };
  useEffect(() => {
    const update = () => rerender(n => n + 1);
    window.addEventListener("q.requests", update);
    window.addEventListener("q.mcp", update);
    return () => {
      window.removeEventListener("q.requests", update);
      window.removeEventListener("q.mcp", update);
    };
  }, []);

  const field = (key: keyof DesktopOptions, label: string, type = "text") => (
    <label className="field" key={key}>
      <span>{t(label)}</span>
      <input type={type} value={String(options[key] ?? "")} onChange={e => change(key, e.target.value as never)} autoComplete="off" />
    </label>
  );
  const number = (key: keyof DesktopOptions, label: string) => (
    <label className="field" key={key}>
      <span>{t(label)}</span>
      <input type="number" min={0} value={Number(options[key])} onChange={e => change(key, Math.max(0, Number(e.target.value)) as never)} />
    </label>
  );
  const toggle = (key: keyof DesktopOptions, label: string) => (
    <label className="row" key={key}>
      <input type="checkbox" checked={!!options[key]} onChange={e => change(key, e.target.checked as never)} />
      {t(label)}
    </label>
  );

  const savePreset = () => {
    const name = presetName.trim();
    if (!name) return;
    const { api_key: _secret, ...engine } = cfg;
    change("presets", [...options.presets, { id: uid(), name, engine, instructions: cfg.instructions }]);
    setPresetName("");
  };

  const tabs: { id: SubTab; label: string }[] = [
    { id: "agent", label: t("Agent & workspace") },
    { id: "mcp", label: t("MCP & skills") },
    { id: "media", label: t("Media & voice") },
    { id: "presets", label: t("Presets & appearance") },
    { id: "logs", label: t("Logs & terminal") },
  ];
  const records = requestRecords().slice().reverse();

  return (
    <div className="page workbench">
      <header className="screen-head">
        <div>
          <h1>{t("Workbench")}</h1>
          <p className="muted">{t("Agent tools, integrations and local workspace. Nothing connects or executes on import.")}</p>
        </div>
      </header>

      <div className="subtabs" role="tablist">
        {tabs.map(item => (
          <button key={item.id} role="tab" aria-selected={sub === item.id} className={sub === item.id ? "on" : ""} onClick={() => setSub(item.id)}>
            {item.label}
          </button>
        ))}
      </div>

      {notice && <div role="status" className="banner warn">{notice}</div>}

      {sub === "agent" && (
        <section className="card">
          <h2>{t("Agent and approvals")}</h2>
          {toggle("agentEnabled", "Enable agent tools")}
          <div className="row wrap">
            <div className="grow">{field("workspace", "Working folder")}</div>
            <button
              className="btn self-end"
              disabled={!isNative()}
              onClick={() =>
                act(async () => {
                  const path = await open({ directory: true, multiple: false });
                  if (path) {
                    const root = await invoke<{ path: string }>("workspace_info", { path });
                    change("workspace", root.path);
                  }
                })
              }
            >
              {t("Choose folder")}
            </button>
          </div>
          {field("goal", "Goal (empty = current request)")}
          <div className="settings-grid">
            {number("maxSteps", "Model steps")}
            {number("maxToolCalls", "Tool calls")}
            {number("tokenBudget", "Token budget")}
            {number("runTimeoutS", "Run time, seconds")}
            {number("requestTimeoutS", "Request timeout, seconds (0 = unlimited)")}
          </div>
          <p className="muted small">{t("Budgets pause the agent. Approvals apply to the exact call; always-allow is scoped to this folder and tool.")}</p>
          <div className="row">
            <button className="btn" onClick={() => change("alwaysAllow", [])}>
              {t("Revoke saved approvals")} ({options.alwaysAllow.length})
            </button>
          </div>
        </section>
      )}

      {sub === "mcp" && (
        <>
          <section className="card">
            <h2>MCP</h2>
            <p className="muted small">{t("Import a server object or a standard mcpServers JSON map. Review the command before connecting. Imported servers are disconnected.")}</p>
            <div className="row">
              <button
                className="btn"
                onClick={() =>
                  importFile(".json", text => {
                    const value = JSON.parse(text);
                    const source = value.mcpServers
                      ? Object.entries(value.mcpServers).map(([name, server]) => ({ ...(server as any), name }))
                      : Array.isArray(value)
                        ? value
                        : [value];
                    const servers = source.map((server: any) => {
                      if (!server.command && !server.url) throw new Error("MCP command or URL required");
                      return { ...server, id: uid(), name: String(server.name || server.command || server.url), transport: server.transport || (server.url ? "http" : "stdio"), enabled: false };
                    });
                    change("mcp", [...options.mcp, ...servers]);
                  })
                }
              >
                {t("Import MCP configuration")}
              </button>
            </div>
            {options.mcp.map(server => {
              const connected = connections().find(s => s.id === server.id);
              return (
                <div className="integration" key={server.id}>
                  <b>{server.name}</b>
                  <code>{server.transport === "http" ? server.url : [server.command, ...(server.args || [])].join(" ")}</code>
                  {server.cwd && <small className="muted">{server.cwd}</small>}
                  <div className="row wrap">
                    <button
                      className="btn"
                      disabled={!isNative() || !!connectionBusy}
                      onClick={() =>
                        act(async () => {
                          setConnectionBusy(server.id);
                          try {
                            if (connected) await disconnectMcp(server.id);
                            else await connectMcp(server);
                          } finally {
                            setConnectionBusy("");
                          }
                        })
                      }
                    >
                      {connected ? t("Disconnect") : connectionBusy === server.id ? t("Connecting…") : t("Connect")}
                    </button>
                    <button className="btn ghost" disabled={!!connected || !!connectionBusy} onClick={() => change("mcp", options.mcp.filter(s => s.id !== server.id))}>
                      {t("Remove")}
                    </button>
                    <span className="small muted">{connected ? `${connected.protocol} · ${connected.tools.length} ${t("tools")}` : t("Disconnected")}</span>
                  </div>
                  {connected?.warnings.map((warning, i) => (
                    <p className="warn small" key={i}>{warning}</p>
                  ))}
                </div>
              );
            })}
          </section>

          <section className="card">
            <h2>{t("Skills and plugin packs")}</h2>
            <div className="row wrap">
              <button className="btn" onClick={() => importFile(".md,.txt", (content, name) => change("skills", [...options.skills, { id: uid(), name, content, enabled: false }]))}>
                {t("Import SKILL.md")}
              </button>
              <button
                className="btn"
                disabled={!isNative() || !options.workspace}
                onClick={() =>
                  act(async () => {
                    const result = await invoke<{ skills: any[] }>("workspace_skills", { path: options.workspace });
                    change("skills", [
                      ...options.skills,
                      ...result.skills
                        .filter(s => !options.skills.some(old => old.source === s.path))
                        .map(s => ({ id: uid(), name: s.name, content: s.content, source: s.path, enabled: false })),
                    ]);
                  })
                }
              >
                {t("Find skills in folder")}
              </button>
              <button
                className="btn"
                onClick={() =>
                  importFile(".json", text => {
                    const pack = JSON.parse(text);
                    if (pack.format !== "quintessentia-plugin-v1") throw new Error("Unsupported plugin pack format");
                    const skills = (pack.skills || []).map((skill: any) => {
                      if (typeof skill.name !== "string" || typeof skill.content !== "string") throw new Error("Invalid skill");
                      return { id: uid(), name: skill.name, content: skill.content, enabled: false };
                    });
                    const mcp = (pack.mcp || []).map((server: any) => {
                      if (!server.command && !server.url) throw new Error("Invalid MCP server");
                      return { ...server, id: uid(), enabled: false };
                    });
                    setOptions({ ...options, skills: [...options.skills, ...skills], mcp: [...options.mcp, ...mcp] });
                  })
                }
              >
                {t("Import plugin pack")}
              </button>
              <button
                className="btn"
                onClick={() =>
                  saveJson("quintessentia-plugin.json", {
                    format: "quintessentia-plugin-v1",
                    skills: options.skills.map(({ name, content }) => ({ name, content })),
                    mcp: portableOptions(options).mcp,
                  })
                }
              >
                {t("Export plugin pack")}
              </button>
            </div>
            {options.skills.map(skill => (
              <details className="integration" key={skill.id}>
                <summary>{skill.name} · {skill.enabled ? t("Enabled") : t("Disabled")}</summary>
                <pre>{skill.content}</pre>
                <div className="row between wrap">
                  <label className="row">
                    <input
                      type="checkbox"
                      checked={skill.enabled}
                      onChange={e => change("skills", options.skills.map(s => (s.id === skill.id ? { ...s, enabled: e.target.checked } : s)))}
                    />
                    {t("Use this skill")}
                  </label>
                  <button className="btn ghost sm" onClick={() => change("skills", options.skills.filter(s => s.id !== skill.id))}>
                    {t("Remove")}
                  </button>
                </div>
              </details>
            ))}
          </section>
        </>
      )}

      {sub === "media" && (
        <>
          <section className="card">
            <h2>{t("Vision and media providers")}</h2>
            {field("visionUrl", "Vision OpenAI-compatible URL")}
            {field("visionModel", "Vision model")}
            {field("visionKey", "Vision API key", "password")}
            {field("comfyUrl", "ComfyUI URL")}
            {field("comfyKey", "ComfyUI API key", "password")}
            {(["image", "video"] as const).map(kind => {
              const key = kind === "image" ? "imageWorkflow" : "videoWorkflow";
              const workflow = options[key];
              return (
                <div className="integration" key={key}>
                  <div className="row between wrap">
                    <b>{t(kind === "image" ? "Image workflow" : "Video workflow")}</b>
                    <button
                      className="btn sm"
                      onClick={() =>
                        importFile(".json", text => {
                          const graph = JSON.parse(text);
                          if (!graph || Array.isArray(graph) || graph.nodes || !Object.values(graph).some((node: any) => node.class_type && node.inputs)) {
                            throw new Error("Export workflow in ComfyUI API format.");
                          }
                          change(key, { graph, promptNode: "", promptInput: "text" });
                        })
                      }
                    >
                      {t("Import API workflow")}
                    </button>
                  </div>
                  {workflow && (
                    <>
                      <label className="field">
                        <span>{t("Positive prompt node")}</span>
                        <select value={workflow.promptNode} onChange={e => change(key, { ...workflow, promptNode: e.target.value })}>
                          <option value="">—</option>
                          {Object.entries(workflow.graph)
                            .filter(([, node]: any) => node.inputs)
                            .map(([id, node]: any) => (
                              <option key={id} value={id}>{id} · {node._meta?.title || node.class_type}</option>
                            ))}
                        </select>
                      </label>
                      <div className="settings-grid">
                        {(["promptInput", "seedNode", "seedInput"] as const).map(input => (
                          <label className="field" key={input}>
                            <span>{input}</span>
                            <input value={workflow[input] || ""} onChange={e => change(key, { ...workflow, [input]: e.target.value })} />
                          </label>
                        ))}
                      </div>
                    </>
                  )}
                </div>
              );
            })}
          </section>
          <MediaPanel />
          <section className="card">
            <h2>{t("Voice")}</h2>
            {field("speechUrl", "Transcription endpoint URL")}
            {field("speechKey", "Transcription API key", "password")}
            {field("speechModel", "Transcription model")}
            {field("ttsUrl", "Speech endpoint URL (empty = system voice)")}
            {field("ttsKey", "Speech API key", "password")}
            {field("ttsModel", "Speech model")}
            {field("ttsVoice", "Speech voice")}
            {toggle("autoSpeak", "Read completed answers aloud")}
          </section>
        </>
      )}

      {sub === "presets" && (
        <>
          <section className="card">
            <h2>{t("Presets")}</h2>
            <div className="row wrap">
              <input
                className="grow"
                placeholder={t("New preset name…")}
                value={presetName}
                onChange={e => setPresetName(e.target.value)}
                onKeyDown={e => e.key === "Enter" && savePreset()}
              />
              <button className="btn primary" disabled={!presetName.trim()} onClick={savePreset}>
                {t("Save current model and settings")}
              </button>
            </div>
            {options.presets.map(preset => (
              <div className="row integration wrap" key={preset.id}>
                <b className="grow">{preset.name} · <span className="muted">{preset.engine.model || t("No model")}</span></b>
                <button className="btn sm" disabled={busy} onClick={() => onCfg({ ...cfg, ...preset.engine, instructions: preset.instructions })}>
                  {t("Apply")}
                </button>
                <button
                  className="btn sm"
                  disabled={busy || !isNative()}
                  onClick={() =>
                    act(async () => {
                      const next = { ...cfg, ...preset.engine, instructions: preset.instructions };
                      onCfg(next);
                      await restartEngine(next);
                    })
                  }
                >
                  {t("Apply and restart")}
                </button>
                <button className="btn ghost sm" onClick={() => change("presets", options.presets.filter(p => p.id !== preset.id))}>
                  {t("Remove")}
                </button>
              </div>
            ))}
          </section>

          <section className="card">
            <h2>{t("Backups and appearance")}</h2>
            {toggle("autoBackup", "Automatic chat backups")}
            <div className="settings-grid">
              {number("backupEveryMinutes", "Backup interval, minutes")}
              {number("backupKeep", "Snapshots to keep")}
            </div>
            <div className="row wrap">
              <button className="btn" disabled={!isNative()} onClick={() => act(backupNow)}>{t("Back up now")}</button>
              <button className="btn" disabled={!isNative()} onClick={() => act(async () => setBackups(await invoke("store_backups")))}>{t("List backups")}</button>
              <button
                className="btn ghost"
                disabled={!isNative()}
                onClick={() =>
                  act(async () => {
                    const bytes = await storePurge();
                    toast(t("Trash emptied ({n} KB freed).", { n: Math.round(bytes / 1024) }), "ok");
                  })
                }
              >
                {t("Empty trash")}
              </button>
            </div>
            {backups.map(snapshot => (
              <div className="integration" key={snapshot.id}>
                <div className="row wrap">
                  <code className="grow">{snapshot.id} · {t("files: {n}", { n: snapshot.files.length })}</code>
                  {confirmRestoreId === snapshot.id ? (
                    <span className="row" style={{ gap: 6 }}>
                      <button className="btn danger sm" disabled={busy} onClick={() => act(() => restoreBackup(snapshot.id))}>{t("Confirm restore")}</button>
                      <button className="btn ghost sm" onClick={() => setConfirmRestoreId(null)}>{t("Cancel")}</button>
                    </span>
                  ) : (
                    <button className="btn sm" disabled={busy} onClick={() => setConfirmRestoreId(snapshot.id)}>{t("Restore")}</button>
                  )}
                </div>
                {confirmRestoreId === snapshot.id && (
                  <p className="warn small">{t("Restore this chat snapshot? A recovery snapshot of the current store is created first.")}</p>
                )}
              </div>
            ))}
            {toggle("highContrast", "High contrast (7:1)")}
            {toggle("notifications", "Completion notifications")}
            {toggle("closeToTray", "Keep running in tray when closing")}
            <div className="row wrap">
              <button
                className="btn"
                onClick={() =>
                  importFile(".json", text => {
                    const palette = validatePalette(JSON.parse(text));
                    if (palette["--text"] && palette["--bg"] && contrast(palette["--text"], palette["--bg"]) < 7) {
                      throw new Error("Text/background contrast must be at least 7:1.");
                    }
                    change("customPalette", palette);
                  })
                }
              >
                {t("Import theme")}
              </button>
              <button className="btn" onClick={() => saveJson("quintessentia-theme.json", options.customPalette || { "--bg": "#090c12", "--text": "#f5f7ff" })}>
                {t("Export theme")}
              </button>
              <button className="btn ghost" onClick={() => change("customPalette", undefined)}>{t("Reset theme")}</button>
            </div>
          </section>
        </>
      )}

      {sub === "logs" && (
        <>
          <section className="card" id="requests">
            <div className="row between wrap">
              <h2>{t("API request log")}</h2>
              <button className="btn ghost sm" disabled={!records.length} onClick={() => { clearRequestRecords(); rerender(n => n + 1); }}>
                {t("Clear")}
              </button>
            </div>
            <p className="muted small">{t("Session metadata only: no prompts, keys or request headers are recorded.")}</p>
            <div className="request-log">
              {records.length === 0 ? (
                <p className="muted small">{t("No requests recorded yet.")}</p>
              ) : (
                records.map(r => (
                  <div key={r.id}>
                    <time className="small muted">{new Date(r.at).toLocaleTimeString()}</time>
                    <code>{r.method} {r.url}</code>
                    <b className="small">{r.status ?? "—"} · {(r.elapsedMs / 1000).toFixed(2)} s</b>
                    {r.error && <p className="err small">{r.error}</p>}
                  </div>
                ))
              )}
            </div>
          </section>

          <section className="card">
            <h2>{t("Terminal")}</h2>
            <p className="muted small">{t("Runs in the desktop operating system with your account permissions, from the selected working folder.")}</p>
            <textarea rows={3} aria-label={t("Shell command")} placeholder={t("Shell command")} value={command} onChange={e => setCommand(e.target.value)} />
            <div className="row">
              <button className="btn primary" disabled={!isNative() || terminalBusy || !command.trim() || !options.workspace} onClick={() => act(runCommand)}>
                {t("Run command")}
              </button>
              {terminalBusy && <button className="btn danger" onClick={() => abort.current?.abort()}>{t("Stop")}</button>}
            </div>
            <pre className="enginelog terminal-output">{terminal || t("Terminal output appears here.")}</pre>
          </section>
        </>
      )}
    </div>
  );
}
