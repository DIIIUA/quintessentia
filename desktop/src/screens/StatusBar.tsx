import { useSyncExternalStore } from "react";
import type { Json } from "../api";
import type { EngineState } from "../useEngine";
import type { GpuState } from "../useGpu";
import { useT } from "../i18n";
import { IconLock } from "../icons";
import { LiveStats, idleRun, type LiveRun } from "./LiveStats";

// One feed per window. Streaming tokens update the footer without rerendering every screen.
export function createChatStats() {
  let current: { run: LiveRun; lastMetrics?: Json } = { run: idleRun };
  const listeners = new Set<() => void>();
  return {
    read: () => current,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
    publish(run: LiveRun, lastMetrics?: Json) {
      if (current.run === run && current.lastMetrics === lastMetrics) return;
      current = { run, lastMetrics };
      listeners.forEach(listener => listener());
    },
  };
}

export type PublishStats = ReturnType<typeof createChatStats>["publish"];

export function StatusBar({ engine, chatStats, gpu, gpuRefresh, onCycleGpuRefresh, requireAuth }: {
  engine: EngineState;
  chatStats: ReturnType<typeof createChatStats>;
  gpu: GpuState;
  gpuRefresh: number;
  onCycleGpuRefresh: () => void;
  requireAuth: boolean;
}) {
  const t = useT();
  const { run, lastMetrics } = useSyncExternalStore(chatStats.subscribe, chatStats.read, chatStats.read);
  const model = engine.info?.model_id || t("no model loaded");
  const device = engine.status === "online" && engine.info.engine?.execution_device;
  const cpu = device && String(device).startsWith("cpu");
  const connection = engine.status === "online" ? t("connected") : engine.status === "connecting"
    ? t("connecting…") : t("no connection: {e}", { e: t(engine.error) });

  return (
    <footer className="statusbar" aria-label={t("Monitor")}>
      <div className="sb-meta">
        <div className="sb-identity">
          <span className="sb-model" title={model}>{model}</span>
          {device && (
            <span className={cpu ? "sb-dev warn" : "sb-dev"}
              title={cpu ? t("Running on CPU") : `${t("Runs on")}: ${device}`}>
              {cpu ? "CPU" : "CUDA"}
            </span>
          )}
        </div>
        <div className="sb-connection">
          {requireAuth && <span className="row" title={t("Key protection")} aria-label={t("Key protection")}><IconLock small /></span>}
          <span title={connection}>{connection}</span>
        </div>
      </div>
      <div className="sb-live">
        <LiveStats run={run} gpu={gpu} engineInfo={engine.info} lastMetrics={lastMetrics}
          gpuRefresh={gpuRefresh} onCycleGpuRefresh={onCycleGpuRefresh} />
      </div>
    </footer>
  );
}
