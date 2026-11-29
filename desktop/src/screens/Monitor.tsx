import { ReactNode } from "react";
import { Json } from "../api";
import { EngineState } from "../useEngine";
import { GpuState } from "../useGpu";
import { useT } from "../i18n";

const MiB = 1048576;

/** Wider view of the same data the chat's stats panel uses: engine /api/info + GPU via NVML. */
export function Monitor({
  engine,
  history,
  gpu,
}: {
  engine: EngineState;
  history: { t: number; vram: number; pool: number }[];
  gpu: GpuState;
}) {
  const t = useT();
  const info = engine.info;
  const e = info?.engine || {};
  const m = e.last_metrics || {};
  const pool = e.ram_pool || {};
  const ec = e.expert_cache || {};
  const poolCap = (Number(pool.allocated_bytes) || 0) / MiB;
  const poolUsed = (Number(pool.used_bytes) || 0) / MiB;
  const mib = (n: number) => t("{n} MiB", { n: Math.round(n) });
  const g = gpu.status === "live" ? gpu.sample : undefined;

  return (
    <div className="page">
      <header className="screen-head">
        <div>
          <h1>{t("Monitor")}</h1>
          <p className="muted">{t("Engine metrics and the GPU read directly from the driver.")}</p>
        </div>
        {engine.status !== "online" && <span className="tag bad">{t("no connection")}</span>}
      </header>

      <div className="tiles">
        <Tile label={t("Decode")} value={num(m.decode_tok_per_s)} unit={t("tok/s")} />
        <Tile label="Prefill" value={num(m.prefill_tok_per_s, 0)} unit={t("tok/s")} />
        <Tile label={t("Time to first token")} value={num(m.prefill_ms, 0)} unit={t("ms")} />
        <Tile label={t("Generated")} value={m.generated_tokens ?? "—"} unit={t("tok")} />
      </div>

      {gpu.status === "live" && (
        <div className="charts">
          <Chart title={t("GPU load")} data={gpu.history.util} unit="%" max={100} />
          <Chart title="VRAM" data={gpu.history.vram} unit="MiB" max={g?.vram_total_mib} />
          <Chart title="PCIe" data={gpu.history.pcie} unit="MB/s" />
          <Chart title={t("RAM pool")} data={history.map((h) => h.pool)} unit="MiB" max={poolCap || undefined} />
        </div>
      )}

      <div className="cols3">
        <section className="card">
          <h2>GPU</h2>
          {g ? (
            <>
              <Bar used={g.vram_used_mib ?? 0} total={g.vram_total_mib ?? 0} label={`${g.vram_used_mib ?? "?"} / ${g.vram_total_mib ?? "?"} MiB`} />
              <dl className="kv">
                <dt>{t("Model")}</dt><dd>{g.name || "—"}</dd>
                <dt>{t("Load")}</dt><dd>{pct(g.util_pct)} · {t("memory")} {pct(g.mem_util_pct)}</dd>
                <dt>{t("Temperature")}</dt><dd>{g.temp_c != null ? `${g.temp_c} °C` : "—"}</dd>
                <dt>{t("Power")}</dt><dd>{g.power_w != null ? `${num(g.power_w, 0)} / ${num(g.power_cap_w, 0)} W` : "—"}</dd>
                <dt>{t("Clock")}</dt><dd>{g.clock_mhz != null ? `${g.clock_mhz} MHz` : "—"}</dd>
                <dt>{t("Fan")}</dt><dd>{pct(g.fan_pct)}</dd>
                <dt>PCIe</dt><dd>↓ {num(g.pcie_rx_mbs, 0)} · ↑ {num(g.pcie_tx_mbs, 0)} MB/s</dd>
              </dl>
            </>
          ) : (
            <p className="muted small">GPU — {gpu.status === "unavailable" ? `(${gpu.reason})` : ""}</p>
          )}
        </section>

        <section className="card">
          <h2>{t("RAM pool")}</h2>
          <Bar used={poolUsed} total={poolCap} label={`${Math.round(poolUsed)} / ${Math.round(poolCap)} MiB`} />
          <dl className="kv">
            <dt>{t("Mechanism")}</dt><dd>{pool.backend || "—"}</dd>
            <dt>{t("Locked")}</dt><dd>{pool.physically_locked_bytes != null ? mib(pool.physically_locked_bytes / MiB) : "—"}</dd>
            <dt>{t("Reuses")}</dt><dd>{pool.reuse_count ?? "—"}</dd>
            <dt>{t("Admission error")}</dt><dd>{pool.last_admission_error || t("none")}</dd>
          </dl>
        </section>

        <section className="card">
          <h2>{t("Expert cache and session")}</h2>
          <dl className="kv">
            <dt>{t("Engine VRAM")}</dt><dd>{e.allocated_vram_mib != null ? mib(e.allocated_vram_mib) : "—"}</dd>
            <dt>{t("Hit rate")}</dt><dd>{ec.hit_rate_pct != null ? `${ec.hit_rate_pct}%` : "—"}</dd>
            <dt>{t("Slots")}</dt><dd>{ec.slots ? `${ec.used_slots}/${ec.slots}` : "—"}</dd>
            <dt>{t("Session tokens")}</dt><dd>{e.parked_session_tokens ?? "—"}</dd>
            <dt>{t("Session RAM")}</dt><dd>{e.parked_session_ram_mib != null ? mib(e.parked_session_ram_mib) : "—"}</dd>
            <dt>{t("Generations")}</dt><dd>{e.generations_started ?? "—"}</dd>
            <dt>{t("Cancelled")}</dt><dd>{e.generations_cancelled ?? "—"}</dd>
            <dt>MTP</dt><dd>{e.mtp_status || (e.mtp_enabled ? t("on") : t("off"))}</dd>
          </dl>
        </section>
      </div>
    </div>
  );
}

function Tile({ label, value, unit }: { label: string; value: ReactNode; unit: string }) {
  return (
    <div className="tile">
      <span>{label}</span>
      <b>{value}</b>
      <small>{unit}</small>
    </div>
  );
}

function Chart({ title, data, unit, max }: { title: string; data: number[]; unit: string; max?: number }) {
  const t = useT();
  const last = data.length ? data[data.length - 1] : undefined;
  const hi = Math.max(...data, 0);
  const d = unit === "%" ? 0 : 0;
  return (
    <div className="chart card">
      <div className="row between">
        <span className="muted small">{title}</span>
        <b className="small">{last != null ? `${num(last, d)} ${unit}` : "—"}</b>
      </div>
      <Spark data={data} max={max} empty={t("collecting data…")} />
      <span className="muted small">{t("peak")} {num(hi, d)} {unit}</span>
    </div>
  );
}

function Bar({ used, total, label }: { used: number; total: number; label: string }) {
  const p = total > 0 ? Math.min(100, (used / total) * 100) : 0;
  return (
    <div className="bar">
      <div className="bar-fill" style={{ width: `${p}%` }} />
      <span>{label}</span>
    </div>
  );
}

function Spark({ data, max, empty }: { data: number[]; max?: number; empty: string }) {
  if (data.length < 2) return <div className="spark empty-spark">{empty}</div>;
  const hi = max || Math.max(...data, 1);
  const pts = data.map((v, i) => `${(i / (data.length - 1)) * 100},${30 - (Math.min(v, hi) / hi) * 28}`).join(" ");
  return (
    <svg className="spark" viewBox="0 0 100 30" preserveAspectRatio="none">
      <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth="1.4" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function num(v: any, d = 1) {
  const n = Number(v);
  return v != null && Number.isFinite(n) ? n.toFixed(d) : "—";
}

function pct(v: any) {
  const n = Number(v);
  return v != null && Number.isFinite(n) ? `${Math.round(n)}%` : "—";
}

export type { Json };
