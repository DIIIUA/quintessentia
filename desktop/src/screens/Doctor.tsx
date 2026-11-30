import { useState } from "react";
import { Json } from "../api";
import { EngineConfig, buildArgv, previewCommand } from "../config";
import { defaultLaunchMode, engineRunOnce, isNative } from "../native";
import { EngineState } from "../useEngine";
import { useT } from "../i18n";


/** Diagnostics: the pre-launch `doctor` (no model loaded), the engine's calibration, plan and limits. */
export function Doctor({ engine, cfg }: { engine: EngineState; cfg: EngineConfig }) {
  const t = useT();
  const e = engine.info?.engine || {};
  const lim = engine.info?.limits || {};
  const plan = e.vram_plan || {};
  const calib: Json | undefined = (engine.info as Json | undefined)?.calibration;
  const [running, setRunning] = useState(false);
  const [report, setReport] = useState<Json | null>(null);
  const [text, setText] = useState("");
  const [err, setErr] = useState("");
  const mode = cfg.launch_mode || defaultLaunchMode();

  async function runDoctor() {
    setRunning(true);
    setErr("");
    try {
      // The report is "  Key : value" lines (JSON to /dev/stdout is refused through the WSL pipe).
      const argv = buildArgv(cfg, "doctor");
      const r = await engineRunOnce(
        { argv, mode, wslDistro: cfg.wsl_distro, wslRepo: cfg.wsl_repo, root: cfg.quintessentia_root, python: mode === "wsl" ? cfg.wsl_python : cfg.python_path },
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
            <pre className="enginelog" style={{ height: 260 }}>{text}</pre>
          </details>
        )}
      </section>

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
