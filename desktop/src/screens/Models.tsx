import { useState } from "react";
import { EngineConfig } from "../config";
import { EngineState } from "../useEngine";
import { IconDownload } from "../icons";
import { useT } from "../i18n";
import { defaultLaunchMode, isNative, jobStart } from "../native";
import { fmtGiB, useLocalModels } from "../useLocalModels";
import { JobPanel } from "./JobPanel";
import { ModelMismatch } from "./ModelMismatch";

/**
 * Model library: what the engine has loaded, the models/ folder (via `models --json`),
 * downloads from Hugging Face and Q1 preparation (via the engine CLI, with live progress).
 */
export function Models({ engine, cfg, onPick }: { engine: EngineState; cfg: EngineConfig; onPick: (m: string) => void }) {
  const t = useT();
  const [repo, setRepo] = useState("");
  const [file, setFile] = useState("");
  const [verify, setVerify] = useState(false);
  const [jobTitle, setJobTitle] = useState("");
  const [jobSequence, setJobSequence] = useState(0);
  const [err, setErr] = useState("");
  const lib = useLocalModels(cfg);
  const loaded = engine.status === "online" ? engine.info : undefined;
  const e = loaded?.engine || {};
  const native = isNative();
  const base = {
    mode: (cfg.launch_mode || defaultLaunchMode()) as "wsl" | "native",
    wslDistro: cfg.wsl_distro,
    wslRepo: cfg.wsl_repo,
    root: cfg.quintessentia_root,
    python: (cfg.launch_mode || defaultLaunchMode()) === "wsl" ? cfg.wsl_python : cfg.python_path,
  };

  async function runJob(title: string, argv: string[]) {
    setErr("");
    try {
      await jobStart({ ...base, argv });
      setJobTitle(title);
      setJobSequence(value => value + 1);
    } catch (e2) {
      setErr(String(e2));
    }
  }

  const download = () => {
    const ref = repo.trim();
    if (!ref) return;
    runJob(t("Downloading {r}", { r: ref }), [
      "download",
      ref,
      "--lang",
      cfg.language,
      ...(file.trim() ? ["--file", file.trim()] : []),
      ...(verify ? [] : ["--no-verify"]),
    ]);
  };

  const prepare = (name: string) =>
    runJob(t("Preparing {m}", { m: name }), ["prepare", "--model", name, "--lang", cfg.language, "--weight-format", cfg.weight_format, "--device", cfg.device]);

  return (
    <div className="page">
      <header className="screen-head">
        <div>
          <h1>{t("Models")}</h1>
          <p className="muted">{t("Loaded model, local library and Hugging Face downloads.")}</p>
        </div>
      </header>

      <ModelMismatch engine={engine} cfg={cfg} />

      <section className="card">
        <h2>{t("In the engine now")}</h2>
        {loaded?.model_id ? (
          <div className="model-now">
            <div className="model-badge">{(loaded.weight_format || "?").toUpperCase()}</div>
            <div className="grow">
              <b>{loaded.model_id}</b>
              <div className="muted small mono">{e.model_dir}</div>
            </div>
            <div className="kv-inline">
              <span>Q1 K <b>{loaded.q1_planes_loaded ?? loaded.q1_planes ?? "—"}</b></span>
              <span>VRAM <b>{e.allocated_vram_mib != null ? t("{n} MiB", { n: Math.round(e.allocated_vram_mib) }) : "—"}</b></span>
              <span>MTP <b>{loaded.mtp_enabled ? t("on") : t("off")}</b></span>
            </div>
          </div>
        ) : (
          <p className="muted">{t("The engine is not running or no model is loaded.")}</p>
        )}
      </section>

      <section className="card">
        <div className="row between">
          <h2>{t("Local library")}</h2>
          <button className="btn ghost" onClick={lib.reload} disabled={lib.status === "loading"}>
            {lib.status === "loading" ? t("loading list…") : `⟳ ${t("Refresh the list")}`}
          </button>
        </div>
        <p className="muted small">{t("Models in the engine's models/ folder, as the engine itself lists them.")}</p>
        {lib.status === "error" && <p className="err small">{t("Could not read the model list: {e}", { e: lib.error || "" })}</p>}
        <div className="modellist">
          {lib.list.map((m) => {
            const on = cfg.model === m.name;
            return (
              <div key={m.name} className={`modelrow ${on ? "on" : ""}`}>
                <span className="model-badge">{(m.format || "?").toUpperCase()}</span>
                <div className="grow">
                  <b>{m.name}</b>
                  <div className="muted small">
                    {fmtGiB(m.weight_bytes)} · {m.status}
                  </div>
                </div>
                <button
                  className="btn ghost"
                  disabled={!native || m.status !== "available"}
                  onClick={() => prepare(m.name)}
                  title={t("Prepares Q1 cubes and checks one forward pass: loads the model once on the GPU")}
                >
                  {t("Prepare")}
                </button>
                <button className={`btn ${on ? "primary" : "ghost"}`} disabled={m.status !== "available"} onClick={() => onPick(m.name)}>
                  {on ? t("Selected") : t("Select")}
                </button>
              </div>
            );
          })}
          {lib.status === "ok" && !lib.list.length && <p className="muted small">{t("No models found.")}</p>}
        </div>
      </section>

      <section className="card">
        <h2>{t("Download from Hugging Face")}</h2>
        <p className="muted small">{t("Repo as owner/name, a model page or a GGUF file link. Files go to the engine's models/ folder.")}</p>
        <div className="row gap wrap" style={{ marginTop: 10 }}>
          <input
            className="grow"
            placeholder="Qwen/Qwen3-30B-A3B  ·  https://huggingface.co/…"
            value={repo}
            onChange={(ev) => setRepo(ev.target.value)}
            onKeyDown={(ev) => ev.key === "Enter" && download()}
          />
          <input
            style={{ width: 220 }}
            placeholder={t("GGUF file (optional)")}
            value={file}
            onChange={(ev) => setFile(ev.target.value)}
            title={t("For repos with several GGUF variants: the one file to fetch (split parts come along)")}
          />
          <button className="btn primary" disabled={!native || !repo.trim()} onClick={download}>
            <IconDownload /> {t("Download")}
          </button>
        </div>
        <label className="field-inline small" style={{ marginTop: 8 }}>
          <input type="checkbox" checked={verify} onChange={(ev) => setVerify(ev.target.checked)} style={{ width: "auto" }} />
          <span>{t("Check the model after download (loads it once on the GPU; slower, needs free VRAM)")}</span>
        </label>
        {!native && <p className="muted small">{t("Downloads work in the desktop app, not in a browser preview.")}</p>}
        {err && <p className="err small">{err}</p>}
      </section>

      <section className="card">
        <JobPanel
          key={jobSequence}
          title={jobTitle || t("Last job")}
          onFinished={(ok) => {
            if (ok) lib.reload();
          }}
        />
        {!jobTitle && <p className="muted small">{t("Downloads and preparations show their progress here.")}</p>}
      </section>
    </div>
  );
}
