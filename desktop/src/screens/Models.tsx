import { useEffect, useState } from "react";
import { switchQ1 } from "../api";
import { EngineConfig } from "../config";
import { EngineState } from "../useEngine";
import { IconDownload, IconTrash } from "../icons";
import { useT } from "../i18n";
import { engineRunOnce, isNative, jobStart, modelDelete, setupStatus } from "../native";
import { toast } from "../toast";
import { crossEnginePath, engineRoute, otherRoute } from "../setupConfig";
import { fmtGiB, LocalModel, useLocalModels, useWslDistros } from "../useLocalModels";
import { listRepoWeights, parseHfRef, RepoWeights } from "../hfVariants";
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
  const [checking, setChecking] = useState(false);
  const [choices, setChoices] = useState<RepoWeights | null>(null);
  const lib = useLocalModels(cfg);
  const loaded = engine.status === "online" ? engine.info : undefined;
  const e = loaded?.engine || {};
  const native = isNative();
  const base = engineRoute(cfg);
  const target =
    base.mode === "wsl"
      ? `WSL (${base.wslDistro || t("default distribution")}) · ${base.wslRepo}`
      : `${/Windows/i.test(navigator.userAgent) ? "Windows" : "Linux"} · ${base.root || t("engine folder next to the app")}`;
  const other = otherRoute(cfg);
  const otherName = other?.mode === "wsl" ? "WSL" : "Windows";
  const distros = useWslDistros();
  const [others, setOthers] = useState<LocalModel[] | null>(null);
  const [othersBusy, setOthersBusy] = useState(false);
  const [othersErr, setOthersErr] = useState("");
  const [installing, setInstalling] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [switchingK, setSwitchingK] = useState(false);

  // A download started while First launch is still installing would go to the old engine and its
  // library; the new engine would then show none of it. Hold downloads until installation ends.
  useEffect(() => {
    if (!native) return;
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const s = await setupStatus();
        if (alive) setInstalling(s.status.running);
      } catch {
        if (alive) setInstalling(false);
      } finally {
        if (alive) timer = window.setTimeout(tick, 2000);
      }
    };
    void tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [native]);
  useEffect(() => setOthers(null), [other?.mode, other?.wslDistro, other?.wslRepo, other?.root, other?.python]);

  // Asked only on request: listing the WSL engine boots WSL, which a Windows session should not do on its own.
  async function lookInOther() {
    if (!other) return;
    setOthersBusy(true);
    setOthersErr("");
    try {
      const r = await engineRunOnce({ argv: ["models", "--json", "--lang", cfg.language], ...other }, 120);
      const start = r.stdout.indexOf("[");
      const list = start >= 0 ? (JSON.parse(r.stdout.slice(start)) as LocalModel[]) : [];
      if (r.code !== 0 && !list.length) throw new Error(r.stderr.trim().split("\n").slice(-2).join(" ") || `exit ${r.code}`);
      setOthers(list);
    } catch (e2) {
      setOthers(null);
      setOthersErr(String(e2));
    } finally {
      setOthersBusy(false);
    }
  }

  const copyHere = (m: LocalModel) => {
    if (!other) return;
    const source = crossEnginePath(m.path, other.mode, other.wslDistro || distros?.default || "");
    if (!source) {
      setErr(t("Cannot reach {p} from this engine.", { p: m.path }));
      return;
    }
    runJob(t("Copying {m}", { m: m.name }), ["import-model", source, "--lang", cfg.language]);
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

  const startDownload = (ref: string, chosen: string) => {
    setChoices(null);
    runJob(t("Downloading {r}", { r: chosen ? `${ref} · ${chosen}` : ref }), [
      "download",
      ref,
      "--lang",
      cfg.language,
      ...(chosen ? ["--file", chosen] : []),
      ...(verify ? [] : ["--no-verify"]),
    ]);
  };

  // A repository with several GGUF quantizations needs one chosen file. Ask the Hub first and
  // offer the variants, instead of starting a download the engine would have to refuse.
  const download = async () => {
    const ref = repo.trim();
    if (!ref || checking) return;
    const chosen = file.trim();
    const parsed = parseHfRef(ref);
    if (chosen || !parsed || parsed.file) return startDownload(ref, chosen);
    setErr("");
    setChecking(true);
    try {
      const weights = await listRepoWeights(parsed);
      if (!weights.safetensors && weights.variants.length > 1) {
        setChoices(weights);
        return;
      }
    } catch {
      // The Hub listing is only a convenience; the engine checks the repository itself.
    } finally {
      setChecking(false);
    }
    startDownload(ref, "");
  };

  const prepare = (name: string) =>
    runJob(t("Preparing {m}", { m: name }), ["prepare", "--model", name, "--lang", cfg.language, "--weight-format", cfg.weight_format, "--device", cfg.device]);

  const removeModel = async (name: string) => {
    setDeleting(name);
    setErr("");
    try {
      await modelDelete({
        modelName: name,
        mode: base.mode,
        wslDistro: base.wslDistro,
        wslRepo: base.wslRepo,
        root: base.root,
        modelsDir: base.mode === "wsl" ? cfg.wsl_models_dir : cfg.native_models_dir,
      });
      if (cfg.model === name) onPick("");
      setConfirmDelete(null);
      toast(t("Deleted model: {m}", { m: name }), "ok");
      lib.reload();
    } catch (e2) {
      setErr(String(e2));
    } finally {
      setDeleting(null);
    }
  };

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
              {loaded.weight_format === "q1_cubes" && (loaded.q1_planes_loaded ?? 0) > 1 ? (
                <span className="row" style={{ gap: 6 }}>
                  <span>Q1 K</span>
                  <select
                    aria-label="Q1 K"
                    disabled={switchingK}
                    value={loaded.q1_planes ?? loaded.q1_planes_loaded ?? 1}
                    onChange={async (ev) => {
                      const k = Number(ev.target.value);
                      setSwitchingK(true);
                      try {
                        const res = await switchQ1({ q1Planes: k });
                        toast(t("Active Q1 depth: K={k}", { k: res.q1_planes ?? k }), "ok");
                      } catch (e2) {
                        toast(String(e2), "err");
                      } finally {
                        setSwitchingK(false);
                      }
                    }}
                  >
                    {Array.from({ length: loaded.q1_planes_loaded! }, (_, idx) => idx + 1).map((k) => (
                      <option key={k} value={k}>
                        {k}/{loaded.q1_planes_loaded}
                      </option>
                    ))}
                  </select>
                  <button
                    className="btn ghost sm"
                    disabled={switchingK}
                    title={t("Pick active depth K dynamically by KL accuracy target")}
                    onClick={async () => {
                      setSwitchingK(true);
                      try {
                        const res = await switchQ1({
                          calibrateKlTarget: cfg.q1_kl_target || 0.01,
                          minQ1Planes: cfg.min_q1_planes || 1,
                        });
                        toast(t("Auto-KL selected K={k}", { k: res.chosen_k ?? res.q1_planes ?? "?" }), "ok");
                      } catch (e2) {
                        toast(String(e2), "err");
                      } finally {
                        setSwitchingK(false);
                      }
                    }}
                  >
                    Auto-KL
                  </button>
                </span>
              ) : (
                <span>Q1 K <b>{loaded.q1_planes ?? loaded.q1_planes_loaded ?? "—"}</b></span>
              )}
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
                {native && (
                  confirmDelete === m.name ? (
                    <span className="row" style={{ gap: 4 }}>
                      <button
                        className="btn danger sm"
                        disabled={deleting === m.name}
                        onClick={() => void removeModel(m.name)}
                      >
                        {deleting === m.name ? t("Deleting…") : t("Confirm delete")}
                      </button>
                      <button className="btn ghost sm" disabled={deleting === m.name} onClick={() => setConfirmDelete(null)}>
                        {t("Cancel")}
                      </button>
                    </span>
                  ) : (
                    <button
                      className="btn ghost sm"
                      disabled={deleting !== null || engine.status === "online"}
                      onClick={() => setConfirmDelete(m.name)}
                      title={engine.status === "online" ? t("Stop the engine before deleting a model") : t("Delete model from disk")}
                      aria-label={t("Delete model from disk")}
                    >
                      <IconTrash small />
                    </button>
                  )
                )}
              </div>
            );
          })}
          {lib.status === "ok" && !lib.list.length && <p className="muted small">{t("No models found.")}</p>}
        </div>
        {other && (
          <div className="other-library" style={{ marginTop: 14 }}>
            <div className="row between">
              <b className="small">{t("Models of the {e} engine", { e: otherName })}</b>
              <button className="btn ghost" disabled={!native || othersBusy} onClick={() => void lookInOther()}>
                {othersBusy ? t("loading list…") : t("Look in the {e} engine", { e: otherName })}
              </button>
            </div>
            <p className="muted small">
              {t("The WSL and Windows engines keep separate model libraries. A model downloaded by one is not visible to the other until you copy it here.")}
            </p>
            {othersErr && <p className="err small">{t("Could not read the model list: {e}", { e: othersErr })}</p>}
            {others && (
              <div className="modellist">
                {others.map((m) => {
                  const here = lib.list.some((own) => own.name === m.name);
                  return (
                    <div key={m.path} className="modelrow">
                      <span className="model-badge">{(m.format || "?").toUpperCase()}</span>
                      <div className="grow">
                        <b>{m.name}</b>
                        <div className="muted small">
                          {fmtGiB(m.weight_bytes)} · {m.status}
                        </div>
                      </div>
                      <button
                        className="btn ghost"
                        disabled={!native || here || installing || m.status !== "available"}
                        onClick={() => copyHere(m)}
                        title={t("Copies the model folder into this engine's library; the original stays where it is")}
                      >
                        {here ? t("Already here") : t("Copy here")}
                      </button>
                    </div>
                  );
                })}
                {!others.length && <p className="muted small">{t("No models found.")}</p>}
              </div>
            )}
          </div>
        )}
      </section>

      <section className="card">
        <h2>{t("Download from Hugging Face")}</h2>
        <p className="muted small">{t("Repo as owner/name, a model page or a GGUF file link. Files go to the engine's models/ folder.")}</p>
        <p className="muted small mono">{t("Runs in {target}", { target })}</p>
        <div className="row gap wrap" style={{ marginTop: 10 }}>
          <input
            className="grow"
            placeholder="Qwen/Qwen3-30B-A3B  ·  https://huggingface.co/…"
            value={repo}
            onChange={(ev) => {
              setRepo(ev.target.value);
              setChoices(null);
            }}
            onKeyDown={(ev) => ev.key === "Enter" && void download()}
          />
          <input
            style={{ width: 220 }}
            placeholder={t("GGUF file (optional)")}
            value={file}
            onChange={(ev) => setFile(ev.target.value)}
            title={t("For repos with several GGUF variants: the one file to fetch (split parts come along)")}
          />
          <button className="btn primary" disabled={!native || !repo.trim() || checking || installing} onClick={() => void download()}>
            <IconDownload /> {checking ? t("Checking the repository…") : t("Download")}
          </button>
        </div>
        {installing && (
          <p className="warn-text small" role="status">
            {t("The engine is being installed on First launch. Downloads wait until it finishes, so the model goes into the new engine's library.")}
          </p>
        )}
        <label className="field-inline small" style={{ marginTop: 8 }}>
          <input type="checkbox" checked={verify} onChange={(ev) => setVerify(ev.target.checked)} style={{ width: "auto" }} />
          <span>{t("Check the model after download (loads it once on the GPU; slower, needs free VRAM)")}</span>
        </label>
        {choices && (
          <div className="variant-choice">
            <p className="small" style={{ marginTop: 10 }}>
              {t("{repo} has {n} GGUF variants. Choose one to download:", { repo: choices.repo, n: choices.variants.length })}
            </p>
            <div className="modellist">
              {choices.variants.map((v) => (
                <div key={v.file} className="modelrow">
                  <span className="model-badge">GGUF</span>
                  <div className="grow">
                    <b className="mono">{v.file}</b>
                    <div className="muted small">
                      {fmtGiB(v.bytes)}
                      {v.parts > 1 ? ` · ${t("{n} parts", { n: v.parts })}` : ""}
                    </div>
                  </div>
                  <button
                    className="btn ghost"
                    disabled={!native || installing}
                    onClick={() => {
                      setFile(v.file);
                      startDownload(repo.trim(), v.file);
                    }}
                  >
                    <IconDownload /> {t("Download")}
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}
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
