// OpenAI-compatible transport. Existing engine field names are preserved.
import { httpFetch, logRequest, requestTimeout } from "./transport";
export type Json = Record<string, any>;
export interface EngineInfo {
  product?: string; version?: string; hostname?: string; lan_ip?: string; all_lan_ips?: string[];
  http_port?: number; beacon_port?: number; local_web_url?: string; lan_web_url?: string; openai_base_url?: string;
  model_id?: string; backend?: string; weight_format?: string; q1_planes?: number; q1_planes_loaded?: number;
  gpu_name?: string; vram_mode?: string; mtp_enabled?: boolean; require_auth?: boolean; started_at?: number | string;
  language?: string; engine?: Json; generation?: Json; limits?: Json; beacon_stats?: Json;
  gpu?: Json; calibration?: Json; telemetry?: Json; capabilities?: Json; doctor_preflight?: Json | null;
}
export interface ToolCall { id: string; type: "function"; function: { name: string; arguments: string } }
export interface ToolDefinition { type: "function"; function: { name: string; description: string; parameters: Json } }
export type ContentPart = { type: "text"; text: string } | { type: "image_url"; image_url: { url: string; detail?: string } };
export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | ContentPart[] | null;
  tool_calls?: ToolCall[]; tool_call_id?: string; name?: string;
}
export interface StreamHandlers {
  onRequestStart?: () => void; onRequestEnd?: () => void;
  onThinking?: (text: string) => void; onAnswer?: (text: string) => void;
  onMetrics?: (m: Json, usage?: Json) => void;
  onLive?: (tokens: number, phase?: string) => void;
  onToolCalls?: (calls: ToolCall[]) => void;
}
export interface CompletionOptions {
  maxTokens?: number; temperature?: number; model?: string; tools?: ToolDefinition[];
  endpoint?: string; apiKey?: string; timeoutS?: number; preempt?: boolean; enableThinking?: boolean;
  compaction?: boolean;
}
export interface CompletionResult { answer: string; thinking: string; toolCalls: ToolCall[]; finishReason?: string; usage?: Json; metrics?: Json }
const DEFAULT_URL = "http://127.0.0.1:8787";
let instanceId = "";
export function desktopClientId(): string {
  if (!instanceId) instanceId = globalThis.crypto?.randomUUID?.() || `desktop-${Date.now()}-${Math.random()}`;
  return instanceId;
}
export function engineUrl(): string {
  try { return localStorage.getItem("q.engineUrl") || DEFAULT_URL; } catch { return DEFAULT_URL; }
}
export function setEngineUrl(url: string) {
  const parsed = new URL(url.trim()); parsed.hash = "";
  if (!["http:", "https:"].includes(parsed.protocol)) throw new Error("HTTP or HTTPS URL required");
  try { localStorage.setItem("q.engineUrl", parsed.toString().replace(/\/+$/, "")); } catch { /* unavailable */ }
  if (typeof window !== "undefined") window.dispatchEvent(new Event("q.endpoint"));
}
function apiKey(): string { try { return localStorage.getItem("q.apiKey") || ""; } catch { return ""; } }
function headers(json = false, key = apiKey(), local = true): Record<string, string> {
  return { ...(json ? { "Content-Type": "application/json" } : {}),
    ...(key ? { Authorization: `Bearer ${key}` } : {}),
    ...(local ? { "X-Quintessentia-Client": desktopClientId() } : {}) };
}
export async function getInfo(signal?: AbortSignal): Promise<EngineInfo> {
  const response = await httpFetch(`${engineUrl()}/api/info`, { headers: headers(), signal });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}
export async function post(path: string, body: Json = {}): Promise<Json> {
  const response = await httpFetch(`${engineUrl()}${path}`, { method: "POST", headers: headers(true), body: JSON.stringify(body) });
  const text = await response.text(); let data: Json;
  try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
  if (!response.ok) throw new Error(data?.error?.message || data?.error || `HTTP ${response.status}`);
  if (typeof window !== "undefined") window.dispatchEvent(new Event("q.engine-refresh"));
  return data;
}
export const stopGeneration = () => post("/api/stop");
export const resetSession = () => post("/api/reset");
export const compactSession = (summary: string, keepLastTurns = 0, systemPrompt?: string) =>
  post("/api/compact", { summary, keep_last_turns: keepLastTurns,
    ...(systemPrompt?.trim() ? { system_prompt: systemPrompt.trim() } : {}) });
export const switchQ1 = (opts: { q1Planes?: number; lmHeadPlanes?: number | null; calibrateKlTarget?: number; minQ1Planes?: number }) =>
  post("/api/q1", {
    ...(opts.q1Planes != null ? { q1_planes: opts.q1Planes } : {}),
    ...(opts.lmHeadPlanes != null ? { lm_head_planes: opts.lmHeadPlanes } : {}),
    ...(opts.calibrateKlTarget != null ? { calibrate_kl_target: opts.calibrateKlTarget } : {}),
    ...(opts.minQ1Planes != null ? { min_q1_planes: opts.minQ1Planes } : {}),
  });
export function completionUrl(endpoint = engineUrl()): string {
  const url = new URL(endpoint.trim()); url.hash = "";
  const path = url.pathname.replace(/\/+$/, "");
  url.pathname = path.endsWith("/chat/completions") ? path : `${path.endsWith("/v1") ? path : `${path}/v1`}/chat/completions`;
  return url.toString();
}
/** Parses complete SSE events, including UTF-8, CRLF and multiline data. */
export async function streamChat(messages: ChatMessage[], opts: CompletionOptions, handlers: StreamHandlers, signal: AbortSignal): Promise<CompletionResult> {
  const url = completionUrl(opts.endpoint); const started = Date.now(); const id = desktopClientId() + ":" + started;
  const timeout = requestTimeout(signal, opts.timeoutS || 0);
  const result: CompletionResult = { answer: "", thinking: "", toolCalls: [] };
  const tools = new Map<number, ToolCall>(); let status: number | undefined; let failed: string | undefined;
  const append = (old: string, part: unknown) => typeof part === "string" ? old + part : old;
  handlers.onRequestStart?.();
  try {
    const response = await httpFetch(url, { method: "POST", headers: headers(true, opts.apiKey ?? apiKey(), !opts.endpoint),
      body: JSON.stringify({ model: opts.model || "quintessentia", messages, stream: true, stream_options: { include_usage: true },
        ...(opts.maxTokens && opts.maxTokens > 0 ? { max_tokens: opts.maxTokens } : {}),
        temperature: opts.temperature,
        ...(opts.compaction ? { quintessentia_purpose: "compaction", use_session_cache: false, preempt: false } : {}),
        ...(opts.enableThinking !== undefined ? { enable_thinking: opts.enableThinking } : {}),
        ...(opts.tools?.length ? { tools: opts.tools, tool_choice: "auto" } : {}),
        ...(opts.preempt === false ? { preempt: false } : {}) }), signal: timeout.signal });
    status = response.status;
    if (!response.ok || !response.body) {
      const text = await response.text().catch(() => ""); throw new Error(text || `HTTP ${response.status}`);
    }
    const reader = response.body.getReader(); const decoder = new TextDecoder();
    let buffer = ""; let event: string[] = []; let ended = false; let finished = false;
    const consume = () => {
      const payload = event.join("\n"); event = [];
      if (!payload) return;
      if (payload.trim() === "[DONE]") { ended = true; return; }
      let chunk: Json;
      try { chunk = JSON.parse(payload); } catch { throw new Error("Invalid JSON in event stream"); }
      if (chunk.error) throw new Error(String(chunk.error.message || chunk.error));
      if (opts.compaction && chunk.quintessentia_cancelled) throw new Error("Compaction cancelled");
      const live = chunk.quintessentia_live;
      if (live && Number.isFinite(Number(live.tokens))) handlers.onLive?.(Number(live.tokens), live.phase);
      const choice = chunk.choices?.[0]; const delta = choice?.delta || {};
      if (typeof delta.reasoning_content === "string") { result.thinking += delta.reasoning_content; handlers.onThinking?.(delta.reasoning_content); }
      if (typeof delta.content === "string") { result.answer += delta.content; handlers.onAnswer?.(delta.content); }
      for (const part of delta.tool_calls || []) {
        const index = Number(part.index ?? 0);
        const call = tools.get(index) || { id: "", type: "function" as const, function: { name: "", arguments: "" } };
        call.id = append(call.id, part.id);
        call.function.name = append(call.function.name, part.function?.name);
        if (part.function?.arguments != null) call.function.arguments += String(part.function.arguments);
        tools.set(index, call);
      }
      if (choice?.finish_reason) { finished = true; result.finishReason = choice.finish_reason; }
      if (chunk.usage) result.usage = chunk.usage;
      if (chunk.quintessentia_metrics) { result.metrics = chunk.quintessentia_metrics; handlers.onMetrics?.(chunk.quintessentia_metrics, chunk.usage); }
    };
    const line = (value: string) => {
      value = value.replace(/\r$/, "");
      if (!value) consume(); else if (value.startsWith("data:")) event.push(value.slice(5).replace(/^ /, ""));
    };
    try {
      for (;;) {
        const next = await reader.read();
        buffer += decoder.decode(next.value, { stream: !next.done });
        let newline: number;
        while ((newline = buffer.indexOf("\n")) >= 0) { line(buffer.slice(0, newline)); buffer = buffer.slice(newline + 1); }
        if (next.done || ended) break;
      }
      if (buffer) line(buffer);
      if (event.length) consume();
      if (!ended && !finished) throw new Error("Connection closed before the completion finished");
      if (opts.compaction && (!ended || result.finishReason !== "stop" || tools.size || !result.answer.trim())) {
        throw new Error("Incomplete summary. Original messages kept.");
      }
    } finally { await reader.cancel().catch(() => {}); reader.releaseLock(); }
    result.toolCalls = [...tools.entries()].sort(([a], [b]) => a - b).map(([index, call]) => ({ ...call, id: call.id || `call_${index}` }));
    if (result.toolCalls.length) handlers.onToolCalls?.(result.toolCalls);
    return result;
  } catch (error: any) {
    failed = error?.name === "TimeoutError" || timeout.signal.reason?.name === "TimeoutError" ? "Request timeout" : error?.name === "AbortError" ? "Request cancelled" : status && status >= 400 ? `HTTP ${status}` : "Stream error (see the message in the chat)";
    if (timeout.signal.reason?.name === "TimeoutError") throw timeout.signal.reason;
    throw error;
  } finally {
    handlers.onRequestEnd?.();
    timeout.dispose(); logRequest({ id, at: started, method: "POST", url, status, elapsedMs: Date.now() - started, error: failed });
  }
}
