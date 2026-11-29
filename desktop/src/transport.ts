import { fetch as nativeFetch } from "@tauri-apps/plugin-http";
import { isNative } from "./native";

export const httpFetch: typeof fetch = (input, init) =>
  isNative() ? nativeFetch(input, init) : globalThis.fetch(input, init);

export interface RequestRecord {
  id: string; at: number; method: string; url: string; status?: number; elapsedMs: number; error?: string;
}
const records: RequestRecord[] = [];
export function safeUrl(value: string): string {
  try {
    const url = new URL(value); url.username = ""; url.password = "";
    const keys: string[] = []; url.searchParams.forEach((_value, key) => keys.push(key));
    for (const key of keys) {
      if (/key|token|secret|auth|signature/i.test(key)) url.searchParams.set(key, "[redacted]");
    }
    return url.toString();
  } catch { return "invalid URL"; }
}
export function requestRecords(): RequestRecord[] { return [...records]; }
export function clearRequestRecords() { records.splice(0); }
export function logRequest(record: RequestRecord) {
  records.push({ ...record, url: safeUrl(record.url) });
  if (records.length > 200) records.shift();
  if (typeof window !== "undefined") window.dispatchEvent(new Event("q.requests"));
}

export function requestTimeout(signal: AbortSignal, seconds: number): { signal: AbortSignal; dispose: () => void } {
  if (!(seconds > 0)) return { signal, dispose: () => {} };
  const controller = new AbortController();
  const abort = () => controller.abort(signal.reason);
  signal.addEventListener("abort", abort, { once: true });
  if (signal.aborted) abort();
  const timer = globalThis.setTimeout(() => controller.abort(new DOMException("Request timeout", "TimeoutError")), seconds * 1000);
  return { signal: controller.signal, dispose: () => { clearTimeout(timer); signal.removeEventListener("abort", abort); } };
}
