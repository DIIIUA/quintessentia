import { Json } from "../api";
import { GpuState } from "../useGpu";
import { useT } from "../i18n";
import { EngineTel, useTelemetryCtx } from "../useTelemetry";

/** Counters of the answer being streamed, measured in the app from the SSE stream itself. */
export interface LiveRun {
  phase: "idle" | "prefill" | "thinking" | "answer" | "done" | "stopped" | "error";
  startedAt: number; // ms
  firstTokenAt?: number;
  endedAt?: number;
  /** Estimated from characters while streaming (chunks are not tokens: MTP sends several per chunk);
   *  replaced by the engine's exact count when the answer ends. */
  tokens: number;
  estimated?: boolean;
  tokS: number; // over the last ~2 s, estimated the same way
  rateHistory: number[];
}

export const idleRun: LiveRun = { phase: "idle", startedAt: 0, tokens: 0, tokS: 0, rateHistory: [] };

export function LiveStats({
  run,
  gpu,
  engineInfo,
  lastMetrics,
  gpuRefresh,
  onCycleGpuRefresh,
}: {
  run: LiveRun;
  gpu: GpuState;
  engineInfo?: Json;
  lastMetrics?: Json;
  gpuRefresh: number;
  onCycleGpuRefresh: () => void;
}) {
  const t = useT();
  const tel = useTelemetryCtx();
  const chatActive = run.phase === "prefill" || run.phase === "thinking" || run.phase === "answer";
  // Another client (phone, browser) is being served, or completed a real response after this chat's last answer.
  const showExternal =
    !chatActive &&
    !!tel &&
    tel.external &&
    tel.observed &&
    (tel.live || (tel.tokens > 0 && (tel.endedAt ?? 0) > (run.endedAt ?? 0)));
  if (showExternal) return <ExternalStats tel={tel!} gpu={gpu} engineInfo={engineInfo} gpuRefresh={gpuRefresh} onCycleGpuRefresh={onCycleGpuRefresh} />;
  // While this chat streams, the engine's own counter (token IDs) replaces the estimate from text.
  const exactLive = chatActive && !!tel?.live && !tel.external && tel.tokens > 0;
  const now = run.endedAt ?? Date.now();
  const elapsed = run.startedAt ? (now - run.startedAt) / 1000 : 0;
  const ttft = run.firstTokenAt && run.startedAt ? (run.firstTokenAt - run.startedAt) / 1000 : undefined;
  const e = engineInfo?.engine || {};
  const lim = engineInfo?.limits || {};
  const ctxMax = Number(lim.effective_context_length) || 0;
  const ctxUsed = lastMetrics ? (Number(lastMetrics.prompt_tokens) || 0) + (Number(lastMetrics.generated_tokens) || 0) : 0;
  const active = run.phase === "prefill" || run.phase === "thinking" || run.phase === "answer";
  // After the answer the engine's own measurement is shown: it is exact, ours is an estimate.
  const exact = !active && lastMetrics?.decode_tok_per_s != null;

  const phaseLabel: Record<LiveRun["phase"], string> = {
    idle: t("idle"),
    prefill: t("reading prompt"),
    thinking: t("thinking"),
    answer: t("answering"),
    done: t("done"),
    stopped: t("stopped"),
    error: t("error"),
  };

  return (
    <div className="live">
      <div className="live-group">
        <span className={`live-phase ${active ? "on" : ""}`}>
          <i />
          {phaseLabel[run.phase]}
        </span>
        <Stat
          label={exact ? t("tok/s (engine)") : t("tok/s")}
          value={exact ? num(lastMetrics!.decode_tok_per_s) : exactLive ? num(tel!.tokS) : active ? `≈${num(run.tokS)}` : "—"}
          big
          title={exact ? t("Measured by the engine") : t("Estimated from text while streaming; the exact value comes from the engine at the end")}
        />
        <Spark data={exactLive && tel!.rateHistory.length > 1 ? tel!.rateHistory : run.rateHistory} />
        <Stat
          label={t("tokens")}
          value={
            exactLive
              ? tel!.tokens
              : run.tokens
                ? run.estimated
                  ? `≈${Math.round(run.tokens)}`
                  : Math.round(run.tokens)
                : (lastMetrics?.generated_tokens ?? "—")
          }
        />
        <Stat label={t("time")} value={run.startedAt ? `${elapsed.toFixed(1)} s` : "—"} />
        <Stat label="TTFT" value={ttft != null ? `${ttft.toFixed(2)} s` : lastMetrics?.prefill_ms != null ? `${(lastMetrics.prefill_ms / 1000).toFixed(2)} s` : "—"} />
      </div>

      <GpuGroup gpu={gpu} gpuRefresh={gpuRefresh} onCycleGpuRefresh={onCycleGpuRefresh} />

      <div className="live-group">
        <Stat
          label={t("context")}
          value={ctxMax ? `${fmtK(ctxUsed)}/${fmtK(ctxMax)}` : "—"}
          meter={ctxMax ? (ctxUsed / ctxMax) * 100 : undefined}
          warn={ctxMax > 0 && ctxUsed / ctxMax > 0.85}
        />
        {e.expert_cache?.slots > 0 && <Stat label={t("experts")} value={`${e.expert_cache.hit_rate_pct}%`} />}
        <Totals tel={tel} />
      </div>
    </div>
  );
}

function GpuGroup({ gpu, gpuRefresh, onCycleGpuRefresh }: { gpu: GpuState; gpuRefresh: number; onCycleGpuRefresh: () => void }) {
  const t = useT();
  const g = gpu.status === "live" ? gpu.sample : undefined;
  const vramPct = g?.vram_used_mib != null && g?.vram_total_mib ? (g.vram_used_mib / g.vram_total_mib) * 100 : undefined;
  const vramFreeGib =
    g?.vram_used_mib != null && g?.vram_total_mib != null
      ? Math.max(0, (g.vram_total_mib - g.vram_used_mib) / 1024).toFixed(1)
      : undefined;
  return (
    <div className="live-group">
        {g ? (
          <>
            <Stat label="GPU" value={g.util_pct != null ? `${g.util_pct}%` : "—"} meter={g.util_pct} />
            <Stat
              label="VRAM"
              value={g.vram_used_mib != null ? `${(g.vram_used_mib / 1024).toFixed(1)}/${((g.vram_total_mib ?? 0) / 1024).toFixed(0)} GB` : "—"}
              meter={vramPct}
              warn={vramPct != null && vramPct >= 80}
              title={vramFreeGib != null ? t("Free VRAM: {f} GB", { f: vramFreeGib }) : undefined}
            />
            <Stat label={t("temp")} value={g.temp_c != null ? `${g.temp_c}°C` : "—"} />
            <Stat label={t("power")} value={g.power_w != null ? `${Math.round(g.power_w)} W` : "—"} />
            <Stat label="PCIe" value={g.pcie_rx_mbs != null ? `↓${fmtRate(g.pcie_rx_mbs)} ↑${fmtRate(g.pcie_tx_mbs ?? 0)}` : "—"} />
            <button className="refresh" onClick={onCycleGpuRefresh} title={t("GPU refresh while answering; click to change")}>
              ⟳ {gpuRefresh >= 1000 ? `${gpuRefresh / 1000} s` : `${gpuRefresh} ms`}
            </button>
          </>
        ) : (
          <span className="muted small">{gpu.status === "unavailable" ? `GPU — (${gpu.reason})` : "GPU —"}</span>
        )}
    </div>
  );
}

/** Everything the engine processed while the app watched, from every client. */
function Totals({ tel }: { tel: EngineTel | null }) {
  const t = useT();
  if (!tel || tel.totals.requests === 0) return null;
  const x = tel.totals;
  return (
    <Stat
      label={t("served")}
      value={`${fmtK(x.tokens)} · ${x.requests}`}
      title={t("Since the app started: {g} tokens generated, {p} prompt tokens read, {r} requests ({e} from other devices)", {
        g: x.tokens,
        p: x.prompt,
        r: x.requests,
        e: x.external,
      })}
    />
  );
}

/** A request from another client: the engine's own live counters. */
function ExternalStats({
  tel,
  gpu,
  engineInfo,
  gpuRefresh,
  onCycleGpuRefresh,
}: {
  tel: EngineTel;
  gpu: GpuState;
  engineInfo?: Json;
  gpuRefresh: number;
  onCycleGpuRefresh: () => void;
}) {
  const t = useT();
  const prefill = tel.live && tel.phase === "PREFILL";
  const elapsed = ((tel.endedAt ?? Date.now()) - tel.startedAt) / 1000;
  const ctxMax = Number(engineInfo?.limits?.effective_context_length) || 0;
  const ctxUsed = (Number(tel.promptTokens) || Number(tel.prefillTotal) || 0) + (Number(tel.tokens) || 0);
  // "⇄" marks a request from another client; the words are the same as for the chat.
  const label =
    "⇄ " + (!tel.live ? t("done") : prefill ? t("reading prompt") : tel.phase === "THINKING" ? t("thinking") : t("answering"));
  const info = t("Request from another device · {m} · prompt {p} tokens ({c} from cache)", {
    m: tel.model,
    p: tel.promptTokens,
    c: tel.cachedPrefix,
  });
  const pct = tel.prefillTotal ? Math.round((tel.prefillDone / tel.prefillTotal) * 100) : 0;
  return (
    <div className="live">
      <div className="live-group">
        <span className={`live-phase ext ${tel.live ? "on" : ""}`} title={info}>
          <i />
          {label}
        </span>
        {prefill ? (
          <>
            <Stat label={t("prompt")} value={`${pct}%`} meter={pct} big />
            <Stat label={t("prompt tok/s")} value={tel.prefillTokS > 0 ? num(tel.prefillTokS, 0) : "…"} />
            <Stat label={t("tokens")} value={fmtK(tel.prefillTotal)} />
          </>
        ) : (
          <>
            <Stat
              label={tel.live ? t("tok/s") : t("tok/s (engine)")}
              value={num(tel.tokS)}
              big
              title={t("Average {a}, peak {p}", { a: num(tel.avgTokS), p: num(tel.peakTokS) }) + (tel.ttftMs ? ` · TTFT ${(tel.ttftMs / 1000).toFixed(2)} s` : "")}
            />
            <Spark data={tel.rateHistory} />
            <Stat label={t("tokens")} value={tel.tokens} />
          </>
        )}
        <Stat label={t("time")} value={`${elapsed.toFixed(1)} s`} />
      </div>
      <GpuGroup gpu={gpu} gpuRefresh={gpuRefresh} onCycleGpuRefresh={onCycleGpuRefresh} />
      <div className="live-group">
        {ctxMax > 0 && (
          <Stat
            label={t("context")}
            value={`${fmtK(ctxUsed)}/${fmtK(ctxMax)}`}
            meter={(ctxUsed / ctxMax) * 100}
            warn={ctxUsed / ctxMax > 0.85}
          />
        )}
        <Totals tel={tel} />
      </div>
    </div>
  );
}

function Stat({
  label,
  value,
  big,
  meter,
  warn,
  title,
}: {
  label: string;
  value: React.ReactNode;
  big?: boolean;
  meter?: number;
  warn?: boolean;
  title?: string;
}) {
  return (
    <span className={`stat ${big ? "big" : ""} ${warn ? "warn" : ""}`} title={title}>
      <small>{label}</small>
      <b>{value}</b>
      {meter != null && (
        <span className="meter">
          <span style={{ width: `${Math.max(0, Math.min(100, meter))}%` }} />
        </span>
      )}
    </span>
  );
}

function Spark({ data }: { data: number[] }) {
  if (data.length < 2) return <span className="live-spark" />;
  const hi = Math.max(...data, 1);
  const pts = data.map((v, i) => `${(i / (data.length - 1)) * 100},${20 - (v / hi) * 18}`).join(" ");
  return (
    <svg className="live-spark" viewBox="0 0 100 20" preserveAspectRatio="none">
      <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth="1.4" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

const num = (v: any, d = 1) => (Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "—");
const fmtK = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n));
const fmtRate = (mbs: number) => (mbs >= 1024 ? `${(mbs / 1024).toFixed(1)}G` : `${Math.round(mbs)}M`);
