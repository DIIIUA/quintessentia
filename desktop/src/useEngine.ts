import { useEffect, useRef, useState } from "react";
import { EngineInfo, getInfo, engineUrl } from "./api";

export type EngineState =
  | { status: "connecting"; info?: undefined; error?: undefined }
  | { status: "online"; info: EngineInfo; error?: undefined }
  | { status: "offline"; info?: EngineInfo; error: string };

/** Polls /api/info so every screen sees the same live engine state. */
export function useEngine(intervalMs = 2000) {
  const [endpoint, setEndpoint] = useState(engineUrl);
  useEffect(() => { const change = () => setEndpoint(engineUrl()); window.addEventListener("q.endpoint", change); return () => window.removeEventListener("q.endpoint", change); }, []);
  const [state, setState] = useState<EngineState>({ status: "connecting" });
  const [history, setHistory] = useState<{ t: number; vram: number; pool: number }[]>([]);
  const last = useRef<EngineInfo | undefined>(undefined);

  useEffect(() => {
    let alive = true;
    last.current = undefined; setHistory([]); setState({ status: "connecting" });
    let timer: number | undefined;
    const tick = async () => {
      const ctrl = new AbortController();
      const to = window.setTimeout(() => ctrl.abort(), 1500);
      try {
        const info = await getInfo(ctrl.signal);
        if (!alive) return;
        last.current = info;
        setState({ status: "online", info });
        const e = info.engine || {};
        const pool = e.ram_pool || {};
        setHistory((h) =>
          [
            ...h,
            {
              t: Date.now(),
              vram: Number(e.allocated_vram_mib) || 0,
              pool: (Number(pool.used_bytes) || 0) / 1048576,
            },
          ].slice(-90),
        );
      } catch (err: any) {
        if (!alive) return;
        setState({
          status: "offline",
          info: last.current,
          error: err?.name === "AbortError" ? "no response" : String(err?.message || err),
        });
      } finally {
        window.clearTimeout(to);
        const hidden = typeof document !== "undefined" && document.hidden;
        if (alive) timer = window.setTimeout(tick, hidden ? Math.max(intervalMs, 10000) : intervalMs);
      }
    };
    const onVis = () => {
      if (typeof document !== "undefined" && !document.hidden && alive) {
        if (timer) window.clearTimeout(timer);
        void tick();
      }
    };
    const onRefresh = () => {
      if (!alive) return;
      if (timer) window.clearTimeout(timer);
      void tick();
    };
    if (typeof document !== "undefined") document.addEventListener("visibilitychange", onVis);
    if (typeof window !== "undefined") window.addEventListener("q.engine-refresh", onRefresh);
    tick();
    return () => {
      alive = false;
      if (timer) window.clearTimeout(timer);
      if (typeof document !== "undefined") document.removeEventListener("visibilitychange", onVis);
      if (typeof window !== "undefined") window.removeEventListener("q.engine-refresh", onRefresh);
    };
  }, [intervalMs, endpoint]);

  return { state, history };
}
