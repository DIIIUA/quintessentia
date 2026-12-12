import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { listen } from "@tauri-apps/api/event";
import { requestRecords, clearRequestRecords } from "../transport";
import { DesktopOptions, McpAuthType, McpServer, portableOptions, uid, useOptions } from "../options";
import { connectMcp, connections, disconnectMcp, oauthCancelMcp, oauthLoginMcp } from "../mcp";
import { normalizePluginDirectory, normalizePluginFile, NormalizedPlugin, PluginDirScan } from "../pluginImport";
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
  const [oauthBusy, setOauthBusy] = useState("");
  const [importReport, setImportReport] = useState<NormalizedPlugin | null>(null);
  const [newMcpOpen, setNewMcpOpen] = useState(false);
  const [newMcpName, setNewMcpName] = useState("");
  const [newMcpTransport, setNewMcpTransport] = useState<"http" | "stdio">("http");
  const [newMcpUrl, setNewMcpUrl] = useState("");
  const [newMcpCmd, setNewMcpCmd] = useState("");
  const [newMcpArgs, setNewMcpArgs] = useState("");
  const [newMcpAuth, setNewMcpAuth] = useState<McpAuthType>("none");
  const [wsEntries, setWsEntries] = useState<{ name: string; directory: boolean; size?: number | null }[]>([]);
  const [wsPreview, setWsPreview] = useState<{ path: string; text: string; total_lines?: number } | null>(null);
  const [trashItems, setTrashItems] = useState<{ id: string; name: string; trash_path: string; size: number }[]>([]);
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

  const updateMcp = (id: string, patch: Partial<McpServer>) => {
    change("mcp", options.mcp.map(s => (s.id === id ? { ...s, ...patch } : s)));
  };

  const addMcpServer = () => {
    const name = newMcpName.trim();
    if (!name) return;
    const srv: McpServer = newMcpTransport === "http"
      ? { id: uid(), name, transport: "http", url: newMcpUrl.trim(), authType: newMcpAuth, enabled: false }
      : {
          id: uid(),
          name,
          transport: "stdio",
          command: newMcpCmd.trim(),
          args: newMcpArgs.trim() ? newMcpArgs.trim().split(/\s+/) : [],
          enabled: false,
        };
    if (srv.transport === "http" && !srv.url) { setNotice(t("Enter an HTTP(S) URL for the MCP server.")); return; }
    if (srv.transport === "stdio" && !srv.command) { setNotice(t("Enter a command for the stdio MCP server.")); return; }
    change("mcp", [...options.mcp, srv]);
    setNewMcpName(""); setNewMcpUrl(""); setNewMcpCmd(""); setNewMcpArgs(""); setNewMcpAuth("none"); setNewMcpOpen(false);
  };

  const applyNormalizedPlugin = (norm: NormalizedPlugin) => {
    const nextSkills = [
      ...options.skills,
      ...norm.skills.filter(sk => !sk.source || !options.skills.some(old => old.source === sk.source)),
    ];
    const nextMcp = [...options.mcp, ...norm.mcp];
    setOptions({ ...options, skills: nextSkills, mcp: nextMcp });
    setImportReport(norm);
    toast(t("Imported {s} skills and {m} MCP servers ({fmt}).", {
      s: norm.skills.length,
      m: norm.mcp.length,
      fmt: norm.sourceFormat,
    }), "ok");
  };

  const refreshWorkspaceBrowser = async () => {
    if (!options.workspace) return;
    const [browse, trash] = await Promise.all([
      invoke<{ entries?: { name: string; directory: boolean; size?: number | null }[] }>("workspace_browse", { path: options.workspace, depth: 2 }),
      invoke<{ items?: { id: string; name: string; trash_path: string; size: number }[] }>("workspace_trash_list", { path: options.workspace }),
    ]);
    setWsEntries(browse.entries || []);
    setTrashItems(trash.items || []);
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
        <>
        <section className="card">
          <h2>{t("Agent and approvals")}</h2>
          {toggle("agentEnabled", "Enable agent tools")}
          {toggle("autoApproveReadOnly", "Auto-approve read-only workspace tools (read/list/search/find/git)")}
          <p className="muted small">{t("When enabled, read-only tools run without prompts; edits, deletes, moves, shell, fetch_url and MCP always ask for approval.")}</p>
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

        <section className="card">
          <div className="row between wrap">
            <h2>{t("Workspace explorer & trash")}</h2>
            <button className="btn sm" disabled={!isNative() || !options.workspace} onClick={() => act(refreshWorkspaceBrowser)}>
              {t("Refresh workspace")}
            </button>
          </div>
          {!options.workspace ? (
            <p className="muted small">{t("Choose a working folder first to browse files or restore deleted items.")}</p>
          ) : (
            <>
              {wsEntries.length > 0 && (
                <div className="ws-tree">
                  {wsEntries.map(entry => (
                    <div key={entry.name} className="ws-entry">
                      {entry.directory ? (
                        <span className="muted">📁 {entry.name}/</span>
                      ) : (
                        <button
                          className="ws-file-btn"
                          onClick={() => act(async () => {
                            const res = await invoke<{ path: string; text: string; total_lines?: number }>("workspace_browse", {
                              path: options.workspace,
                              subpath: entry.name,
                            });
                            setWsPreview({ path: entry.name, text: res.text, total_lines: res.total_lines });
                          })}
                        >
                          <span>📄 {entry.name}</span>
                          {typeof entry.size === "number" && <small className="muted">{entry.size < 1024 ? `${entry.size} B` : `${(entry.size / 1024).toFixed(1)} KB`}</small>}
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
              {wsPreview && (
                <div className="diff-view">
                  <div className="diff-head row between">
                    <span>{wsPreview.path}{wsPreview.total_lines ? ` (${wsPreview.total_lines} lines)` : ""}</span>
                    <button className="btn ghost sm" onClick={() => setWsPreview(null)}>{t("Close")}</button>
                  </div>
                  <pre className="diff-body">{wsPreview.text}</pre>
                </div>
              )}
              {trashItems.length > 0 && (
                <div className="integration">
                  <b>{t("Workspace trash")} ({trashItems.length})</b>
                  {trashItems.map(item => (
                    <div key={item.trash_path} className="row between wrap">
                      <code>{item.name}</code>
                      <button
                        className="btn sm"
                        onClick={() => act(async () => {
                          await invoke("workspace_trash_restore", {
                            path: options.workspace,
                            trashPath: item.trash_path,
                            restoreTo: item.name,
                          });
                          toast(t("Restored {f}.", { f: item.name }), "ok");
                          await refreshWorkspaceBrowser();
                        })}
                      >
                        {t("Restore")}
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </section>
        </>
      )}

      {sub === "mcp" && (
        <>
          <section className="card">
            <div className="row between wrap">
              <h2>MCP</h2>
              <div className="row wrap">
                <button className="btn" onClick={() => setNewMcpOpen(v => !v)}>
                  {newMcpOpen ? t("Cancel") : t("Add MCP server")}
                </button>
                <button
                  className="btn"
                  onClick={() =>
                    importFile(".json,.toml", (text, name) => {
                      const norm = normalizePluginFile(text, name);
                      applyNormalizedPlugin(norm);
                    })
                  }
                >
                  {t("Import MCP configuration")}
                </button>
              </div>
            </div>
            <p className="muted small">{t("Import MCP JSON, Codex config.toml, or add a server directly. Supports HTTP Basic, Bearer and Browser OAuth 2.0 PKCE. Imported servers start disconnected.")}</p>

            {newMcpOpen && (
              <div className="integration">
                <div className="settings-grid">
                  <label className="field">
                    <span>{t("Server name")}</span>
                    <input value={newMcpName} onChange={e => setNewMcpName(e.target.value)} placeholder="my-mcp" />
                  </label>
                  <label className="field">
                    <span>{t("Transport")}</span>
                    <select value={newMcpTransport} onChange={e => setNewMcpTransport(e.target.value as "http" | "stdio")}>
                      <option value="http">HTTP (Streamable / SSE)</option>
                      <option value="stdio">stdio</option>
                    </select>
                  </label>
                </div>
                {newMcpTransport === "http" ? (
                  <div className="settings-grid">
                    <label className="field">
                      <span>URL</span>
                      <input value={newMcpUrl} onChange={e => setNewMcpUrl(e.target.value)} placeholder="https://example.com/mcp" />
                    </label>
                    <label className="field">
                      <span>{t("Authentication")}</span>
                      <select value={newMcpAuth} onChange={e => setNewMcpAuth(e.target.value as McpAuthType)}>
                        <option value="none">{t("None")}</option>
                        <option value="bearer">Bearer token</option>
                        <option value="basic">HTTP Basic</option>
                        <option value="oauth">Browser OAuth 2.0 (PKCE)</option>
                      </select>
                    </label>
                  </div>
                ) : (
                  <div className="settings-grid">
                    <label className="field">
                      <span>{t("Command")}</span>
                      <input value={newMcpCmd} onChange={e => setNewMcpCmd(e.target.value)} placeholder="npx" />
                    </label>
                    <label className="field">
                      <span>{t("Arguments")}</span>
                      <input value={newMcpArgs} onChange={e => setNewMcpArgs(e.target.value)} placeholder="-y @modelcontextprotocol/server-filesystem ." />
                    </label>
                  </div>
                )}
                <div className="row">
                  <button className="btn primary sm" disabled={!newMcpName.trim()} onClick={addMcpServer}>{t("Save server")}</button>
                </div>
              </div>
            )}

            {options.mcp.map(server => {
              const connected = connections().find(s => s.id === server.id);
              const authMode: McpAuthType = server.authType || "none";
              return (
                <div className="integration" key={server.id}>
                  <div className="row between wrap">
                    <b>{server.name}</b>
                    <span className="small muted">{connected ? `${connected.protocol} · ${connected.tools.length} ${t("tools")}` : t("Disconnected")}</span>
                  </div>
                  <code>{server.transport === "http" ? server.url : [server.command, ...(server.args || [])].join(" ")}</code>
                  {server.cwd && <small className="muted">{server.cwd}</small>}

                  {server.transport === "http" && (
                    <div className="mcp-auth">
                      <div className="settings-grid">
                        <label className="field">
                          <span>{t("Authentication")}</span>
                          <select
                            disabled={!!connected}
                            value={authMode}
                            onChange={e => updateMcp(server.id, { authType: e.target.value as McpAuthType })}
                          >
                            <option value="none">{t("None")}</option>
                            <option value="bearer">Bearer token</option>
                            <option value="basic">HTTP Basic</option>
                            <option value="oauth">Browser OAuth 2.0 (PKCE)</option>
                          </select>
                        </label>
                        {authMode === "bearer" && (
                          <label className="field">
                            <span>Bearer token</span>
                            <input
                              type="password"
                              disabled={!!connected}
                              value={server.authToken || ""}
                              onChange={e => updateMcp(server.id, { authToken: e.target.value })}
                            />
                          </label>
                        )}
                        {authMode === "basic" && (
                          <>
                            <label className="field">
                              <span>{t("Username")}</span>
                              <input
                                disabled={!!connected}
                                value={server.authUsername || ""}
                                onChange={e => updateMcp(server.id, { authUsername: e.target.value })}
                              />
                            </label>
                            <label className="field">
                              <span>{t("Password")}</span>
                              <input
                                type="password"
                                disabled={!!connected}
                                value={server.authPassword || ""}
                                onChange={e => updateMcp(server.id, { authPassword: e.target.value })}
                              />
                            </label>
                          </>
                        )}
                        {authMode === "oauth" && (
                          <>
                            <label className="field">
                              <span>Client ID ({t("optional if dynamic registration")})</span>
                              <input
                                disabled={!!connected}
                                value={server.oauthClientId || ""}
                                onChange={e => updateMcp(server.id, { oauthClientId: e.target.value })}
                              />
                            </label>
                            <label className="field">
                              <span>Scope ({t("optional")})</span>
                              <input
                                disabled={!!connected}
                                value={server.oauthScope || ""}
                                onChange={e => updateMcp(server.id, { oauthScope: e.target.value })}
                              />
                            </label>
                          </>
                        )}
                      </div>
                      {authMode === "oauth" && (
                        <div className="row wrap">
                          <button
                            className="btn sm"
                            disabled={!isNative() || !!connected || !!oauthBusy}
                            onClick={() =>
                              act(async () => {
                                setOauthBusy(server.id);
                                try {
                                  const tok = await oauthLoginMcp(server);
                                  updateMcp(server.id, {
                                    authType: "oauth",
                                    authToken: tok.access_token,
                                    oauthClientId: tok.client_id || server.oauthClientId,
                                    oauthAuthUrl: tok.authorization_endpoint || server.oauthAuthUrl,
                                    oauthTokenUrl: tok.token_endpoint || server.oauthTokenUrl,
                                  });
                                  toast(t("OAuth sign-in succeeded."), "ok");
                                } finally {
                                  setOauthBusy("");
                                }
                              })
                            }
                          >
                            {oauthBusy === server.id ? t("Waiting for browser…") : t("Sign in with browser")}
                          </button>
                          {oauthBusy === server.id && (
                            <button className="btn ghost sm" onClick={() => void oauthCancelMcp(server.id)}>
                              {t("Cancel")}
                            </button>
                          )}
                          {server.authToken && (
                            <>
                              <span className="small muted">✓ {t("Token stored")}</span>
                              <button className="btn ghost sm" disabled={!!connected} onClick={() => updateMcp(server.id, { authToken: "" })}>
                                {t("Sign out")}
                              </button>
                            </>
                          )}
                        </div>
                      )}
                    </div>
                  )}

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
                  </div>
                  {connected && connected.tools.length > 0 && (
                    <details>
                      <summary className="small muted">{t("Advertised tools")} ({connected.tools.length})</summary>
                      <ul className="mcp-tool-list">
                        {connected.tools.map((tl: any) => (
                          <li key={tl.name}><code>{tl.name}</code>{tl.description ? ` — ${tl.description}` : ""}</li>
                        ))}
                      </ul>
                    </details>
                  )}
                  {connected?.warnings.map((warning, i) => (
                    <p className="warn small" key={i}>{warning}</p>
                  ))}
                </div>
              );
            })}
          </section>

          <section className="card">
            <h2>{t("Skills and plugin packs")}</h2>
            <p className="muted small">{t("Normalizes Quintessentia, Claude Code, Codex and Antigravity plugins/configs into declarative skills and MCP servers. Hooks and scripts are never executed and are listed explicitly.")}</p>
            <div className="row wrap">
              <button className="btn" onClick={() => importFile(".md,.txt", (content, name) => applyNormalizedPlugin(normalizePluginFile(content, name)))}>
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
                  importFile(".json,.toml,.md", (text, name) => {
                    applyNormalizedPlugin(normalizePluginFile(text, name));
                  })
                }
              >
                {t("Import plugin / config file")}
              </button>
              <button
                className="btn"
                disabled={!isNative()}
                onClick={() =>
                  act(async () => {
                    const dir = await open({ directory: true, multiple: false });
                    if (dir) {
                      const scan = await invoke<PluginDirScan>("workspace_scan_plugin", { path: dir });
                      applyNormalizedPlugin(normalizePluginDirectory(scan));
                    }
                  })
                }
              >
                {t("Import plugin folder (Claude / Codex / Antigravity)")}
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
            {importReport && (
              <div className="import-report">
                <div className="row between wrap">
                  <b>{importReport.name} · <code>{importReport.sourceFormat}</code> ({importReport.skills.length} skills, {importReport.mcp.length} MCP)</b>
                  <button className="btn ghost sm" onClick={() => setImportReport(null)}>{t("Close")}</button>
                </div>
                {importReport.warnings.map((w, i) => <p className="muted small" key={`w${i}`}>• {w}</p>)}
                {importReport.unsupported.length > 0 && (
                  <div>
                    <p className="warn small"><b>{t("Unsupported components (not imported or executed):")}</b></p>
                    {importReport.unsupported.map((u, i) => <p className="warn small" key={`u${i}`}>• {u}</p>)}
                  </div>
                )}
              </div>
            )}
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
