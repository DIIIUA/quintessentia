import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { EngineConfig } from "./config";
import { isNative } from "./native";

export type McpAuthType = "none" | "bearer" | "basic" | "oauth";
export interface McpServer {
  id: string; name: string; transport: "stdio" | "http"; command?: string; args?: string[];
  url?: string; env?: Record<string, string>; headers?: Record<string, string>;
  cwd?: string; enabled: boolean; protocol?: "auto" | "2026-07-28" | "2025-11-25";
  authType?: McpAuthType; authUsername?: string; authPassword?: string; authToken?: string;
  oauthClientId?: string; oauthScope?: string; oauthAuthUrl?: string; oauthTokenUrl?: string;
}
export interface Skill { id: string; name: string; content: string; enabled: boolean; source?: string }
export interface Workflow { graph: Record<string, any>; promptNode: string; promptInput: string; seedNode?: string; seedInput?: string }
export interface ModelPreset { id: string; name: string; engine: Partial<EngineConfig>; instructions: string }
export interface DesktopOptions {
  agentEnabled: boolean; autoApproveReadOnly: boolean; workspace: string; goal: string;
  maxSteps: number; maxToolCalls: number; tokenBudget: number; runTimeoutS: number; requestTimeoutS: number;
  alwaysAllow: string[]; skills: Skill[]; mcp: McpServer[];
  visionUrl: string; visionModel: string; visionKey: string;
  comfyUrl: string; comfyKey: string; imageWorkflow?: Workflow; videoWorkflow?: Workflow;
  speechUrl: string; speechKey: string; speechModel: string;
  ttsUrl: string; ttsKey: string; ttsModel: string; ttsVoice: string; browserVoice: string;
  autoSpeak: boolean; notifications: boolean; closeToTray: boolean; highContrast: boolean;
  customPalette?: Record<string, string>;
  autoBackup: boolean; backupEveryMinutes: number; backupKeep: number;
  presets: ModelPreset[];
}
export const DEFAULT_OPTIONS: DesktopOptions = {
  agentEnabled: false, autoApproveReadOnly: false, workspace: "", goal: "", maxSteps: 20, maxToolCalls: 40, tokenBudget: 20000,
  runTimeoutS: 600, requestTimeoutS: 0, alwaysAllow: [], skills: [], mcp: [],
  visionUrl: "", visionModel: "", visionKey: "", comfyUrl: "http://127.0.0.1:8188", comfyKey: "",
  speechUrl: "", speechKey: "", speechModel: "whisper-1", ttsUrl: "", ttsKey: "",
  ttsModel: "tts-1", ttsVoice: "alloy", browserVoice: "", autoSpeak: false,
  notifications: false, closeToTray: false, highContrast: false,
  autoBackup: true, backupEveryMinutes: 5, backupKeep: 7, presets: [],
};
let overflowOptions: DesktopOptions | null = null;
let nativeHydrated = false;

export function loadOptions(): DesktopOptions {
  try {
    const raw = localStorage.getItem("q.options.v1");
    if (raw) return { ...DEFAULT_OPTIONS, ...JSON.parse(raw) };
  } catch {
    /* localStorage unavailable or corrupted */
  }
  return overflowOptions ? { ...DEFAULT_OPTIONS, ...overflowOptions } : { ...DEFAULT_OPTIONS };
}

export function saveOptions(options: DesktopOptions) {
  const raw = JSON.stringify(options);
  try {
    localStorage.setItem("q.options.v1", raw);
    overflowOptions = null;
  } catch {
    // Large skills or ComfyUI workflow graphs (>5 MiB) exceed WebView localStorage quota; clear stale entry and rely on overflow + native store.
    overflowOptions = options;
    try { localStorage.removeItem("q.options.v1"); } catch { /* ignore */ }
  }
  if (isNative()) {
    void invoke("store_write", { name: "workbench-options.json", content: raw }).catch(() => {});
  }
  if (typeof window !== "undefined") window.dispatchEvent(new Event("q.options"));
}

export function useOptions(): [DesktopOptions, (next: DesktopOptions) => void] {
  const [options, setOptions] = useState(loadOptions);
  useEffect(() => {
    const change = () => setOptions(loadOptions());
    window.addEventListener("q.options", change);
    if (isNative() && !nativeHydrated) {
      nativeHydrated = true;
      void invoke<string | null>("store_read", { name: "workbench-options.json" })
        .then((raw) => {
          if (!raw) return;
          let hasLocal = false;
          try { hasLocal = Boolean(localStorage.getItem("q.options.v1")); } catch { /* ignore */ }
          if (!hasLocal) {
            const parsed = { ...DEFAULT_OPTIONS, ...JSON.parse(raw) };
            try {
              localStorage.setItem("q.options.v1", raw);
              overflowOptions = null;
            } catch {
              overflowOptions = parsed;
            }
            window.dispatchEvent(new Event("q.options"));
          }
        })
        .catch(() => {});
    }
    return () => window.removeEventListener("q.options", change);
  }, []);
  return [options, saveOptions];
}
export const uid = () => globalThis.crypto?.randomUUID?.() || Date.now().toString(36) + Math.random().toString(36).slice(2);
export function permissionKey(workspace: string, tool: string): string { return JSON.stringify([workspace, tool]); }

/** Theme/plugin exports never include saved provider credentials or approval grants. */
export function portableOptions(options: DesktopOptions): Partial<DesktopOptions> {
  const { visionKey: _v, comfyKey: _c, speechKey: _s, ttsKey: _t, alwaysAllow: _a, workspace: _w, ...portable } = options;
  return {
    ...portable,
    mcp: options.mcp.map(({ env: _e, headers: _h, authPassword: _ap, authToken: _at, ...server }) => ({ ...server, enabled: false })),
  };
}
