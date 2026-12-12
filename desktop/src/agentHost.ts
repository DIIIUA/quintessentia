import { invoke } from "@tauri-apps/api/core";
import type { ToolCall, Json } from "./api";
import { Approval, READ_ONLY_TOOLS } from "./agent";
import { loadOptions, permissionKey, saveOptions } from "./options";
import type { PendingApproval } from "./screens/AgentPanel";
export function askApproval(tool: string, args: Json, workspace: string, signal: AbortSignal, show: (value: PendingApproval | null) => void): Promise<Approval> {
  const key = permissionKey(workspace, tool);
  if (signal.aborted) return Promise.reject(new DOMException("Paused", "AbortError"));
  const opts = loadOptions();
  if (opts.autoApproveReadOnly && READ_ONLY_TOOLS.has(tool)) return Promise.resolve("once");
  if (opts.alwaysAllow.includes(key)) return Promise.resolve("always");
  return new Promise((resolve, reject) => {
    const abort = () => { show(null); reject(new DOMException("Paused", "AbortError")); };
    signal.addEventListener("abort", abort, { once: true });
    show({ tool, args, workspace, decide: decision => {
      signal.removeEventListener("abort", abort); show(null);
      if (decision === "always") { const options = loadOptions(); saveOptions({ ...options, alwaysAllow: [...new Set([...options.alwaysAllow, key])] }); }
      resolve(decision);
    } });
  });
}
export async function executeNative(runId: string, workspace: string, call: Pick<ToolCall, "function">, args: Json, signal: AbortSignal, bindings = new Map<string, { server_id: string; name: string }>()) {
  const mcp = bindings.get(call.function.name);
  const request = { runId, workspace, tool: mcp ? "mcp_call" : call.function.name, arguments: mcp ? { ...mcp, arguments: args } : args };
  if (signal.aborted) throw new DOMException("Paused", "AbortError");
  const grant = await invoke<string>("agent_authorize", { request });
  if (signal.aborted) throw new DOMException("Paused", "AbortError");
  let rejectAbort: ((reason: unknown) => void) | undefined;
  const interrupted = new Promise<never>((_resolve, reject) => { rejectAbort = reject; });
  const abort = () => { void invoke("agent_cancel", { runId }).catch(() => {}); rejectAbort?.(new DOMException("Command interrupted; inspect its effects", "AbortError")); };
  signal.addEventListener("abort", abort, { once: true });
  try { const result = await Promise.race([invoke("agent_execute", { request, grant }), interrupted]); if (signal.aborted) throw new DOMException("Command interrupted; inspect its effects", "AbortError"); return result; }
  finally { signal.removeEventListener("abort", abort); }
}
