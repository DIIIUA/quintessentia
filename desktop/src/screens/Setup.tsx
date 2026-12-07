import { useEffect, useRef, useState } from "react";
import { EngineConfig } from "../config";
import { useT } from "../i18n";
import { gpuStats, isNative, jobStart, setupCancel, setupLogs, setupStart, setupStatus, SetupResult } from "../native";
import { adoptSetup, engineRoute, launchMode } from "../setupConfig";
import { loadModels, useLocalModels, useWslDistros } from "../useLocalModels";
import { JobPanel } from "./JobPanel";
import { WslMemoryCard } from "./WslMemoryCard";

export function Setup({ cfg, onChange, onServer }: { cfg: EngineConfig; onChange: (cfg: EngineConfig) => void; onServer: () => void }) {
  const t = useT();
  const [mode, setMode] = useState<"native" | "wsl">(launchMode(cfg));
  const [distro, setDistro] = useState(cfg.wsl_distro);
  const [backend, setBackend] = useState<"cpu" | "cuda">(cfg.device === "cpu" ? "cpu" : "cuda");
  const [modelsDir, setModelsDir] = useState(launchMode(cfg) === "wsl" ? cfg.wsl_models_dir : cfg.native_models_dir);
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [lines, setLines] = useState<string[]>([]);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState<SetupResult | null>(null);
  const [applied, setApplied] = useState(false);
  const [job, setJob] = useState("");
  const [jobId, setJobId] = useState(0);
  const [jobKind, setJobKind] = useState<"download" | "verify">("download");
  const [jobActive, setJobActive] = useState(false);
  const [jobModel, setJobModel] = useState<string | null>(null);
  const [verifiedFor, setVerifiedFor] = useState<string | null>(null);
  const [pickTestModel, setPickTestModel] = useState(false);
  const [gpuName, setGpuName] = useState<string | null>(null);
  const next = useRef(0);
  const installedHere = useRef(false);
  const log = useRef<HTMLPreElement>(null);
  const distros = useWslDistros();
  const models = useLocalModels(cfg, applied);
  useEffect(() => {
    if (!pickTestModel) return;
    const test = models.list.find(m => m.status === "available" && /(?:^|__)SmolLM2-135M-Instruct$/.test(m.name));
    if (test) { onChange({ ...cfg, model: test.name }); setPickTestModel(false); }
  }, [pickTestModel, models.list]);
  useEffect(() => {
    if (!isNative()) return;
    let alive = true;
    void gpuStats().then(g => { if (alive) setGpuName(g.name || ""); }).catch(() => { if (alive) setGpuName(""); });
    return () => { alive = false; };
  }, []);
  useEffect(() => {
    if (!isNative()) return;
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const [s, chunk] = await Promise.all([setupStatus(), setupLogs(next.current)]);
        if (!alive) return;
        setRunning(s.status.running); setProgress(chunk.progress);
        if (chunk.lines.length) setLines(old => [...old, ...chunk.lines].slice(-700));
        next.current = chunk.next;
        if (s.result) setResult(s.result);
        if (s.status.running) setResult(null);
        if (!s.status.running && s.status.exitCode != null && s.status.exitCode !== 0) setError(old => old || t("Installation stopped. See the log, then retry."));
      } catch (e) { if (alive) setError(String(e)); }
      finally { if (alive) timer = window.setTimeout(tick, 1000); }
    };
    void tick();
    return () => { alive = false; window.clearTimeout(timer); };
  }, []);
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight; }, [lines, progress]);

  async function install() {
    setStarting(true); setError(""); setResult(null); setApplied(false); setVerifiedFor(null);
    try { await setupStart({ mode, backend, wslDistro: distro, modelsDir }); installedHere.current = true; setRunning(true); }
    catch (e) { setError(String(e)); }
    finally { setStarting(false); }
  }
  // An installation started here becomes the engine every tab uses as soon as it is verified.
  // Before, only the "Use this engine" button changed the launch target, so a finished Windows
  // installation could leave "auto" in place, which on Windows meant WSL for every command.
  useEffect(() => {
    if (result && installedHere.current && !applied) { installedHere.current = false; useInstalled(); }
  }, [result]);
  function useInstalled() {
    if (!result) return;
    const changed = adoptSetup(cfg, result, result.mode, result.wslDistro);
    setMode(result.mode); setBackend(result.backend); setDistro(result.wslDistro); setModelsDir(result.modelsDir);
    onChange(changed); setApplied(true); void loadModels(changed);
  }
  async function run(kind: "download" | "verify", title: string, argv: string[]) {
    setError(""); setVerifiedFor(null);
    try {
      await jobStart({ argv, ...engineRoute(cfg) });
      setJob(title); setJobKind(kind); setJobModel(cfg.model); setJobActive(true); setJobId(i => i + 1);
    } catch (e) { setError(String(e)); }
  }
  const busy = starting || running;
  const windows = /Windows/i.test(navigator.userAgent);
  const missingWsl = mode === "wsl" && distros != null && distros.list.length === 0;
  const sameTarget = result?.mode === mode && result.backend === backend &&
    (mode !== "wsl" || result.wslDistro === distro) && (!modelsDir || result.modelsDir === modelsDir);
  return <div className="page setup-page">
    <header className="screen-head"><div><h1>{t("First launch")}</h1><p className="muted">{t("Prepare the engine here, then choose a model and check generation.")}</p></div></header>
    <section className="card">
      <div className="row between"><h2>{t("1. Engine and Python")}</h2><button className="btn ghost" onClick={onServer}>{t("Use an existing or remote engine")}</button></div>
      <p className="muted">{t("Installs a separate Python environment and this release's engine. Models and your existing installations are kept. Internet is needed for Python and dependencies; CUDA downloads can take several GB.")}</p>
      <p className="small mono">{windows ? "Windows x64" : "Linux"} · NVIDIA: {gpuName === null ? t("Checking…") : gpuName || t("Driver probe unavailable; CPU remains available.")}</p>
      {missingWsl && <p className="warn-text">{t("No WSL distributions found. Choose Windows or install WSL first.")}</p>}
      <fieldset disabled={busy} className="setup-fields">
        <div className="row gap wrap">
          <label className="field grow"><span>{t("Run engine in")}</span><select value={mode} onChange={e => { const target = e.target.value as typeof mode; setMode(target); setModelsDir(target === "wsl" ? cfg.wsl_models_dir : cfg.native_models_dir); }}>
            {windows && <option value="wsl">WSL / Linux</option>}<option value="native">{windows ? "Windows" : "Linux"}</option>
          </select></label>
          {mode === "wsl" && <label className="field grow"><span>{t("WSL distribution")}</span><select value={distro} onChange={e => setDistro(e.target.value)}><option value="">{t("Default distribution")}</option>{distros?.list.map(d => <option key={d}>{d}</option>)}</select></label>}
          <label className="field grow"><span>{t("Compute backend")}</span><select value={backend} onChange={e => setBackend(e.target.value as typeof backend)}><option value="cuda">NVIDIA CUDA</option><option value="cpu">CPU</option></select></label>
        </div>
        <label className="field"><span>{t("Model library folder (optional)")}</span><input value={modelsDir} onChange={e => setModelsDir(e.target.value)} placeholder={mode === "wsl" ? "/home/you/models" : t("Empty = managed model library")} /></label>
        <p className="muted small">{mode === "wsl" ? t("Enter a Linux path. WSL and a distribution must already be installed; otherwise choose native Windows.") : t("No administrator rights or system Python changes are needed. NVIDIA drivers are not installed by this assistant.")}</p>
      </fieldset>
      {mode === "wsl" && !missingWsl && <WslMemoryCard disabled={busy} />}
      <div className="row gap"><button className={`btn ${result ? "ghost" : "primary"}`} disabled={!isNative() || busy || (applied && sameTarget) || missingWsl} onClick={() => void install()}>{busy ? t("Installing…") : t("Install / retry")}</button>
        {running && <button className="btn danger" onClick={() => void setupCancel().catch(e => setError(String(e)))}>{t("Cancel installation")}</button>}
        {result && !busy && <button className="btn primary" disabled={applied} onClick={useInstalled}>{applied ? t("Engine selected") : t("Use this engine")}</button>}
      </div>
      {error && <p className="err" role="alert">{error}</p>}
      {result && <div className="setup-ready"><b>{t("Environment ready")} · {result.mode === "wsl" ? "WSL" : windows ? "Windows" : "Linux"} · {result.backend === "cpu" ? "CPU" : "NVIDIA CUDA"}</b>
        <p className="small mono">{t("Models")}: {result.modelsDir}</p>
        <details className="advanced"><summary>{t("Technical details")}</summary><p className="small mono">{result.version} · Python: {result.python}<br />PyTorch {result.torch} · Transformers {result.transformers}<br />{result.root}</p></details>
      </div>}
      {(lines.length > 0 || progress) && <details className="advanced" open={busy || !!error}><summary>{t("Installation log")}</summary><pre ref={log} className="enginelog setup-log" aria-live="polite">{lines.join("\n")}{progress && `\n${progress}`}</pre></details>}
    </section>
    <section className="card">
      <h2>{t("2. Verify a model")}</h2><p className="muted">{t("A successful installation is not an architecture or quality guarantee. Run a short generation with a local checkpoint, or download the optional 135M test model.")}</p>
      <div className="row gap wrap"><select className="grow" disabled={jobActive} value={cfg.model || ""} onChange={e => onChange({ ...cfg, model: e.target.value || null })} aria-label={t("Model")}>
        <option value="">{t("Choose a model first.")}</option>{models.list.map(m => <option key={m.path} value={m.name} disabled={m.status !== "available"}>{m.name}</option>)}
      </select><button className="btn ghost" onClick={models.reload}>{t("Refresh the list")}</button></div>
      <div className="row gap wrap" style={{ marginTop: 12 }}>
        <button className="btn ghost" disabled={!isNative() || !applied || busy || jobActive} onClick={() => void run("download", t("Downloading test model"), ["download", "HuggingFaceTB/SmolLM2-135M-Instruct", "--no-verify"])}>{t("Download test model (~270 MB)")}</button>
        <button className="btn primary" disabled={!isNative() || !cfg.model || busy || jobActive} onClick={() => void run("verify", t("Short generation check"), applied
          ? ["prepare", "--model", cfg.model!, "--device", cfg.device, "--generation-tokens", "32", "--json", "--lang", cfg.language]
          : ["ask", "--model", cfg.model!, "--device", cfg.device, "--ram-pool", "off", "--max-tokens", "32", "--no-think", "Explain in one sentence why the sky is blue."])}>{t("Run generation check")}</button>
        <button className="btn ghost" onClick={onServer}>{t("Open server controls")}</button>
      </div>
      {job && <JobPanel key={jobId} title={job} onFinished={ok => {
        setJobActive(false); void models.reload();
        if (ok && jobKind === "download") setPickTestModel(true);
        if (jobKind === "verify") setVerifiedFor(ok ? jobModel : null);
      }} />}
      {verifiedFor && verifiedFor === cfg.model && <p className="ok">{t("Checkpoint generated successfully. This does not measure quality against the original model or certify every larger checkpoint of the family.")}</p>}
    </section>
  </div>;
}
