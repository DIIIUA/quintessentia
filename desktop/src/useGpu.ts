import { useEffect, useState } from "react";
import { GpuSample, gpuStats, isNative } from "./native";

export type GpuState =
  | { status: "unavailable"; reason: string }
  | { status: "live"; sample: GpuSample; history: { util: number[]; vram: number[]; pcie: number[] } };

const KEEP = 90;

/**
 * Polls the GPU through NVML while `active`. Fast polling only while generating,
 * slow otherwise, so an idle app costs almost nothing on a weak machine.
 */
/** Refresh choices for the GPU reading while generating (idle is always 2 s). */
export const GPU_REFRESH_CHOICES = [250, 500, 1000, 2000] as const;

export function loadGpuRefresh(): number {
  try {
    const v = Number(localStorage.getItem("q.stats.refresh"));
    return (GPU_REFRESH_CHOICES as readonly number[]).includes(v) ? v : 500;
  } catch {
    return 500;
  }
}

export function saveGpuRefresh(ms: number) {
  try {
    localStorage.setItem("q.stats.refresh", String(ms));
  } catch {
    /* ignore */
  }
}

export function useGpu(active: boolean, fast: boolean, fromEngine?: GpuSample, fastMs = 500, wantPcie = false): GpuState {
  const [state, setState] = useState<GpuState>(() =>
    isNative() ? { status: "unavailable", reason: "…" } : { status: "unavailable", reason: "browser preview" },
  );
  const [visible, setVisible] = useState(() => (typeof document === "undefined" ? true : !document.hidden));

  useEffect(() => {
    if (typeof document === "undefined") return;
    const onVis = () => setVisible(!document.hidden);
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);

  // Preferred source: the engine reports the GPU of the machine that generates.
  // It matters when the engine runs on another computer.
  const engineGpu = fromEngine && Object.keys(fromEngine).length ? fromEngine : undefined;

  useEffect(() => {
    if (!engineGpu || !active) return;
    setState((prev) => {
      const h = prev.status === "live" ? prev.history : { util: [], vram: [], pcie: [] };
      const push = (arr: number[], v?: number) => [...arr, v ?? 0].slice(-KEEP);
      return {
        status: "live",
        sample: engineGpu,
        history: {
          util: push(h.util, engineGpu.util_pct),
          vram: push(h.vram, engineGpu.vram_used_mib),
          pcie: push(h.pcie, (engineGpu.pcie_rx_mbs ?? 0) + (engineGpu.pcie_tx_mbs ?? 0)),
        },
      };
    });
  }, [engineGpu, active]);

  // Fallback: read the local GPU directly through NVML (paused when hidden to tray; ~20 ms PCIe sampled only when generating or on Monitor).
  useEffect(() => {
    if (engineGpu || !isNative() || !active || !visible) return;
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const s = await gpuStats(fast || wantPcie);
        if (!alive) return;
        setState((prev) => {
          const h = prev.status === "live" ? prev.history : { util: [], vram: [], pcie: [] };
          const push = (arr: number[], v?: number) => [...arr, v ?? 0].slice(-KEEP);
          return {
            status: "live",
            sample: s,
            history: {
              util: push(h.util, s.util_pct),
              vram: push(h.vram, s.vram_used_mib),
              pcie: push(h.pcie, (s.pcie_rx_mbs ?? 0) + (s.pcie_tx_mbs ?? 0)),
            },
          };
        });
      } catch (e) {
        if (alive) setState({ status: "unavailable", reason: String(e) });
      } finally {
        if (alive) timer = window.setTimeout(tick, fast ? fastMs : Math.max(fastMs, 2000));
      }
    };
    tick();
    return () => {
      alive = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [active, visible, fast, fastMs, wantPcie, !!engineGpu]); // eslint-disable-line react-hooks/exhaustive-deps

  return state;
}
