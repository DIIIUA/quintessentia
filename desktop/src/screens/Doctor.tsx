import { useState } from "react";
import { Json } from "../api";
import { EngineConfig, buildArgv, previewCommand } from "../config";
import { engineRunOnce, isNative } from "../native";
import { engineRoute } from "../setupConfig";
import { EngineState } from "../useEngine";
import { useT } from "../i18n";
import { IconCheck, IconCopy } from "../icons";


/** Diagnostics: the pre-launch `doctor` (no model loaded), the engine's calibration, plan and limits. */
export function Doctor({ engine, cfg }: { engine: EngineState; cfg: EngineConfig }) {
  const t = useT();
  const e = engine.info?.engine || {};
  const lim = engine.info?.limits || {};
  const plan = e.vram_plan || {};
  const calib: Json | undefined = (engine.info as Json | undefined)?.calibration;
  const preflight: Json | undefined = engine.info?.doctor_preflight || undefined;
  const [running, setRunning] = useState(false);
  const [report, setReport] = useState<Json | null>(null);
  const [text, setText] = useState("");
  const [copiedReport, setCopiedReport] = useState(false);
  const [err, setErr] = useState("");

  async function runDoctor() {
    setRunning(true);
    setErr("");
    try {
      // The report is "  Key : value" lines (JSON to /dev/stdout is refused through the WSL pipe).
      const argv = buildArgv(cfg, "doctor");
      const r = await engineRunOnce(
        { argv, ...engineRoute(cfg) },
        240,
      );
      const out = r.stdout || "";
      setText(out.trimEnd());
      const rows: [string, string][] = [];
      for (const line of out.split("\n")) {
        const m = /^\s{2}([^:=]+?)\s*:\s(.+)$/.exec(line);
        if (m) rows.push([m[1].trim(), m[2].trim()]);
      }
      setReport(rows.length ? { rows } : null);
      if (r.timed_out) setErr(t("The check took too long and was stopped."));
      else if (r.code !== 0) setErr((r.stderr.trim().split("\n").slice(-4).join("\n") || out.trim().split("\n").slice(-2).join("\n")) || `exit ${r.code}`);
    } catch (e2) {
      setErr(String(e2));
    } finally {
      setRunning(false);
    }
  }


  return (
    <div className="page">
      <header className="screen-head">
        <div>
          <h1>{t("Diagnostics")}</h1>
          <p className="muted">{t("VRAM plan and context limits. The full check runs without loading the model.")}</p>
        </div>
      </header>

      <section className="card">
        <div className="row between">
          <h2>{t("Pre-launch check (doctor)")}</h2>
          <button className="btn primary" disabled={!isNative() || running || !cfg.model} onClick={runDoctor}>
            {running ? t("Checking…") : t("Run check")}
          </button>
        </div>
        <p className="muted small">{t("Checks the GPU and the VRAM and RAM budget for the chosen settings without loading the model.")}</p>
        {!cfg.model && <p className="warn-text small">{t("Choose a model first.")}</p>}
        <pre className="cmd">{previewCommand(cfg, "doctor")}</pre>
        {err && <p className="err small" style={{ whiteSpace: "pre-wrap" }}>{err}</p>}

        {report && (
          <dl className="kv doctor-kv" style={{ marginTop: 6 }}>
            {(report.rows as [string, string][]).map(([k, v]) => (
              <PlanRow key={k} k={k} v={v} plain />
            ))}
          </dl>
        )}
        {text && (
          <details className="advanced">
            <summary>{t("Full report")}</summary>
            <div className="row" style={{ marginBottom: 6 }}>
              <button
                className="btn ghost sm"
                onClick={() => {
                  void navigator.clipboard.writeText(text).then(() => {
                    setCopiedReport(true);
                    window.setTimeout(() => setCopiedReport(false), 1500);
                  }).catch(() => {});
                }}
              >
                {copiedReport ? <><IconCheck small /> {t("Copied")}</> : <><IconCopy small /> {t("Copy report")}</>}
              </button>
            </div>
            <pre className="enginelog" style={{ height: 260 }}>{text}</pre>
          </details>
        )}
      </section>

      {preflight && (
        <section className="card">
          <div className="row between wrap gap">
            <h2>{t("Server startup preflight (automatic)")}</h2>
            <span className={`pill ${preflight.ok ? "ok" : "warn"}`}>
              <i />
              {preflight.ok ? t("advisory baseline ready") : t("advisory with notes")}
            </span>
          </div>
          <p className="muted small">
            {t("Updated automatically by doctor right before server launch as approximate, non-mandatory starting data.")}
            {preflight.generated_at ? ` · ${new Date(Number(preflight.generated_at) * 1000).toLocaleTimeString()}` : ""}
          </p>
          <dl className="kv cols-2" style={{ marginTop: 8 }}>
            <dt>{t("GPU / execution")}</dt>
            <dd>{preflight.gpu_name || "NONE"} ({preflight.execution_device || "auto"})</dd>
            {preflight.comparison?.predicted_ram_requested_mib != null && (
              <>
                <dt>{t("RAM pool (est. → live)")}</dt>
                <dd>
                  {(Number(preflight.comparison.predicted_ram_requested_mib) / 1024).toFixed(2)} GiB →{" "}
                  {preflight.comparison.actual_ram_locked_mib != null
                    ? `${(Number(preflight.comparison.actual_ram_locked_mib) / 1024).toFixed(2)} GiB`
                    : "—"}
                </dd>
              </>
            )}
            {preflight.comparison?.predicted_resident_layers != null && (
              <>
                <dt>{t("Resident layers (est. → live)")}</dt>
                <dd>
                  {preflight.comparison.predicted_resident_layers}/{preflight.comparison.layers_total ?? "?"} →{" "}
                  {preflight.comparison.actual_resident_layers ?? "—"}/{preflight.comparison.layers_total ?? "?"}
                </dd>
              </>
            )}
            {preflight.comparison?.predicted_q1_planes != null && (
              <>
                <dt>{t("Q1 planes (est. → live)")}</dt>
                <dd>
                  k={preflight.comparison.predicted_q1_planes} →{" "}
                  {preflight.comparison.actual_q1_planes != null ? `k=${preflight.comparison.actual_q1_planes}` : "—"}
                </dd>
              </>
            )}
            {preflight.mtp_diagnostics_line && (
              <>
                <dt>{t("MTP diagnosis")}</dt>
                <dd>{preflight.mtp_diagnostics_line}</dd>
              </>
            )}
          </dl>
          {Array.isArray(preflight.warnings) && preflight.warnings.length > 0 && (
            <div style={{ marginTop: 8 }}>
              {preflight.warnings.map((w: string, idx: number) => (
                <p key={idx} className="warn-text small">{w}</p>
              ))}
            </div>
          )}
        </section>
      )}

      <div className="cols">
        <section className="card">
          <h2>{t("Hardware calibration")}</h2>
          {calib && Object.keys(calib).length ? (
            <dl className="kv">
              {Object.entries(calib)
                .filter(([, v]) => typeof v !== "object")
                .slice(0, 16)
                .map(([k, v]) => (
                  <PlanRow key={k} k={k} v={v} />
                ))}
            </dl>
          ) : (
            <p className="muted small">
              {engine.status === "online"
                ? t("The engine calibrates at start, but this version does not report it over HTTP yet (see the engine log).")
                : t("No data: the engine is not connected.")}
            </p>
          )}
        </section>

        <section className="card">
          <h2>{t("Context limits")}</h2>
          {Object.keys(lim).length ? (
            <dl className="kv">
              <dt>{t("Native context")}</dt><dd>{lim.native_context_length ?? "—"}</dd>
              <dt>{t("Effective")}</dt><dd>{lim.effective_context_length ?? "—"}</dd>
              <dt>{t("Fast (in VRAM)")}</dt><dd>{lim.fast_vram_context_length ?? "—"}</dd>
              <dt>{t("Max input")}</dt><dd>{lim.max_input_tokens ?? "—"}</dd>
              <dt>{t("Max output")}</dt><dd>{lim.max_output_tokens ?? "—"}</dd>
              <dt>{t("Calibrated")}</dt><dd>{lim.calibrated == null ? "—" : lim.calibrated ? t("yes") : t("no")}</dd>
            </dl>
          ) : (
            <p className="muted">{t("No data: the engine is not connected.")}</p>
          )}
        </section>
      </div>

      <section className="card">
        <h2>{t("Engine VRAM plan")}</h2>
        {Object.keys(plan).length ? (
          <dl className="kv cols-2">
            {Object.entries(plan)
              .filter(([, v]) => typeof v !== "object")
              .slice(0, 20)
              .map(([k, v]) => (
                <PlanRow key={k} k={k} v={v} />
              ))}
          </dl>
        ) : (
          <p className="muted">{t("No data: the engine is not connected or the plan is not built.")}</p>
        )}
      </section>
    </div>
  );
}

function PlanRow({ k, v, plain }: { k: string; v: unknown; plain?: boolean }) {
  return (
    <>
      <dt className={plain ? "" : "mono"}>{k}</dt>
      <dd>{String(v)}</dd>
    </>
  );
}
