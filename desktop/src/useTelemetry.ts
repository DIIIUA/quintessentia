import { createContext, useContext, useEffect, useRef, useState } from "react";
import { engineTelemetry, isNative } from "./native";
import { desktopClientId, engineUrl, getInfo } from "./api";

/**
 * Live counters of whatever the engine is generating right now — the chat here, a phone (ForgeMind),
 * a browser — read from the engine's telemetry file. Exact token counts (token IDs, not text chunks).
 */
export interface EngineTel {
  /** A request is in progress right now (and the file is fresh). */
  live: boolean;
  phase: string; // PREFILL | THINKING | GENERATING | DONE | READY | …
  /** The request did not come from this app's chat. */
  external: boolean;
  turn: number;
  model: string;
  tokS: number;
  avgTokS: number;
  peakTokS: number;
  tokens: number;
  promptTokens: number;
  cachedPrefix: number;
  prefillDone: number;
  prefillTotal: number;
  prefillTokS: number;
  ttftMs: number;
  /** The app saw this turn happen (false for the one finished before the app started). */
  observed: boolean;
  /** App-side clock (ms): when this turn was first seen, and when it ended. */
  startedAt: number;
  endedAt?: number;
  rateHistory: number[];
  /** Everything the engine processed while the app watched (this app session). */
  totals: { requests: number; external: number; tokens: number; prompt: number };
}

export const TelemetryCtx = createContext<EngineTel | null>(null);
export const useTelemetryCtx = () => useContext(TelemetryCtx);

const ACTIVE = new Set(["PREFILL", "THINKING", "GENERATING"]);
/** A file older than this while "active" means the engine died mid-request. */
const STALE_MS = 30000;

interface TurnRec {
  tokens: number;
  prompt: number;
  external: boolean;
}

/**
 * Polls the telemetry file: `fastMs` while a request runs, once a second otherwise.
 * An unchanged file costs one metadata call. `chatGenerating` marks turns that belong to this app's chat.
 */
/**
 * `engineOnline`: the engine answers over HTTP. Turns that start before that are its own warm-up
 * at load time, not requests, and are left out of the totals.
 */
export function useTelemetry(chatGenerating: boolean, engineOnline: boolean, fastMs = 500): EngineTel | null {
  const [endpoint, setEndpoint] = useState(engineUrl);
  useEffect(() => { const change = () => setEndpoint(engineUrl()); window.addEventListener("q.endpoint", change); return () => window.removeEventListener("q.endpoint", change); }, []);
  const [tel, setTel] = useState<EngineTel | null>(null);
  const gen = useRef(chatGenerating);
  gen.current = chatGenerating;
  const online = useRef(engineOnline);
  online.current = engineOnline;
  const st = useRef({
    mtime: 0,
    snap: null as Record<string, any> | null,
    key: "",
    baseline: "" as string | null, // the turn already finished before the app started: not counted
    own: new Set<string>(),
    warmup: new Set<string>(),
    turns: new Map<string, TurnRec>(),
    startedAt: 0,
    endedAt: undefined as number | undefined,
    history: [] as number[],
    lastLive: false,
  });

  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    let first = true;
    Object.assign(st.current, { mtime: 0, snap: null, key: "", baseline: "", own: new Set<string>(), warmup: new Set<string>(), turns: new Map<string, TurnRec>(), startedAt: 0, endedAt: undefined, history: [], lastLive: false });
    setTel(null);
    const tick = async () => {
      let liveNow = false;
      try {
        const url = new URL(engineUrl());
        const local = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(url.hostname);
        let r: { mtime_ms: number; data: Record<string, any> | null };
        if (isNative() && local) {
          r = await engineTelemetry(st.current.mtime || undefined, Number(url.port) || (url.protocol === "https:" ? 443 : 80));
        } else {
          const info = await getInfo(AbortSignal.timeout(3000));
          const data = (info as any).telemetry;
          r = { mtime_ms: Number(data?.updated_ts || 0) * 1000, data: data || null };
        }
        if (!alive) return;
        const s = st.current;
        if (r.mtime_ms === 0) {
          s.snap = null;
          setTel(null);
          return;
        }
        const now = Date.now();
        if (r.data) {
          s.mtime = r.mtime_ms;
          s.snap = r.data;
        }
        const d = s.snap;
        if (!d) return;
        const wasLive = s.lastLive;
        const phase = String(d.phase || "");
        const turn = Number(d.turn) || 0;
        const key = `${d.pid}:${d.request_id || turn}`;
        const fresh = now - s.mtime < STALE_MS;
        liveNow = ACTIVE.has(phase) && !!d.active && fresh;

        if (first) {
          first = false;
          if (!liveNow) s.baseline = key;
        }
        if (key !== s.key) {
          if (!online.current || d.warmup) s.warmup.add(key);
          s.key = key;
          s.startedAt = now;
          s.endedAt = undefined;
          s.history = [];
        }
        if (d.client_id ? d.client_id === desktopClientId() : liveNow && gen.current) s.own.add(key);
        const external = !s.own.has(key) && !s.warmup.has(key);
        if (liveNow && r.data && (phase === "GENERATING" || phase === "THINKING") && Number(d.tok_s) > 0) {
          s.history = [...s.history, Number(d.tok_s)].slice(-60);
        }
        if (!liveNow && s.endedAt == null) s.endedAt = now;
        const tokCount = Number(d.tokens) || 0;
        if (
          turn > 0 &&
          key !== s.baseline &&
          !s.warmup.has(key) &&
          phase !== "READY" &&
          phase !== "IDLE" &&
          (liveNow || tokCount > 0 || s.turns.has(key))
        ) {
          const prev = s.turns.get(key);
          s.turns.set(key, {
            tokens: Math.max(prev?.tokens ?? 0, tokCount),
            prompt: Number(d.prompt_tokens) || prev?.prompt || 0,
            external,
          });
        }
        s.lastLive = liveNow;
        // Idle and nothing new: no re-render.
        if (!r.data && !liveNow && !wasLive) return;
        let tokens = 0, prompt = 0, ext = 0;
        for (const v of s.turns.values()) {
          tokens += v.tokens;
          prompt += v.prompt;
          if (v.external) ext++;
        }
        setTel({
          live: liveNow,
          phase,
          external,
          turn,
          model: String(d.model || ""),
          tokS: Number(d.tok_s) || 0,
          avgTokS: Number(d.avg_tok_s) || 0,
          peakTokS: Number(d.peak_tok_s) || 0,
          tokens: Number(d.tokens) || 0,
          promptTokens: Number(d.prompt_tokens) || 0,
          cachedPrefix: Number(d.cached_prefix_tokens) || 0,
          prefillDone: Number(d.prefill_done) || 0,
          prefillTotal: Number(d.prefill_total) || 0,
          prefillTokS: Number(d.prefill_tok_s) || 0,
          ttftMs: Number(d.ttft_ms) || 0,
          observed: key !== s.baseline,
          startedAt: s.startedAt,
          endedAt: s.endedAt,
          rateHistory: s.history,
          totals: { requests: s.turns.size, external: ext, tokens, prompt },
        });
      } catch {
        /* one failed read: try again */
      } finally {
        if (alive) timer = window.setTimeout(tick, liveNow || gen.current ? fastMs : 1000);
      }
    };
    tick();
    return () => {
      alive = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [fastMs, endpoint]);

  return tel;
}
