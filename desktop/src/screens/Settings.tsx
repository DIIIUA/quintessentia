import { ReactNode, createContext, useContext, useState } from "react";
import {
  DEVICE_CHOICES,
  EngineConfig,
  K_MODES,
  KL_TARGET_CHOICES,
  LM_HEAD_CHOICES,
  PRESETS,
  RAM_POOL_CHOICES,
  ROOT_BITS_CHOICES,
  SPEC_CHOICES,
  VRAM_CHOICES,
  WEIGHT_FORMATS,
  applyPreset,
  previewCommand,
} from "../config";
import { useT } from "../i18n";
import { IconCheck, IconCopy } from "../icons";

const PRESET_LABEL: Record<string, [string, string]> = {
  auto: ["Auto", "smart fit to VRAM"],
  auto_kl: ["Auto-KL", "K chosen by accuracy"],
  quality: ["Quality", "K=8, head 8"],
  balanced: ["Balanced", "K=5, head 6"],
  speed: ["Speed", "K=4, head 5"],
  bf16: ["BF16", "no Q1 cubes"],
  custom: ["Custom", "manual tuning"],
};

// Changing these does not turn the preset into "custom", the same as in the TUI.
const NON_PRESET_KEYS: (keyof EngineConfig)[] = ["language", "port", "host", "require_auth", "api_key", "model", "session_id", "hud", "ui_scale", "theme", "thinking"];

export function Settings({ cfg, onChange }: { cfg: EngineConfig; onChange: (c: EngineConfig) => void }) {
  const t = useT();
  const [query, setQuery] = useState("");
  const [copiedCmd, setCopiedCmd] = useState(false);
  const set = <K extends keyof EngineConfig>(k: K, v: EngineConfig[K]) =>
    onChange({ ...cfg, [k]: v, preset: NON_PRESET_KEYS.includes(k) ? cfg.preset : "custom" });
  const q1 = ["auto", "q1_cubes", "q1"].includes(cfg.weight_format);
  const q = query.trim().toLowerCase();

  return (
    <FilterCtx.Provider value={q}>
    <div className={`page ${q ? "searching" : ""}`}>
      <header className="screen-head">
        <div>
          <h1>{t("Engine settings")}</h1>
          <p className="muted">{t("Same parameters as the TUI. They apply the next time the engine starts.")}</p>
        </div>
        <div className="row gap wrap">
          <input
            className="settings-search"
            placeholder={t("Search settings…")}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Escape" && setQuery("")}
          />
          <div className="seg" title={t("Interface size")}>
            {[0.9, 1, 1.1, 1.25].map((s) => (
              <button key={s} className={(cfg.ui_scale || 1) === s ? "on" : ""} onClick={() => set("ui_scale", s)}>
                {Math.round(s * 100)}%
              </button>
            ))}
          </div>
          <div className="seg" title={t("Theme")}>
            {(["dark", "light", "auto"] as const).map((m) => (
              <button key={m} className={(cfg.theme || "dark") === m ? "on" : ""} onClick={() => set("theme", m)}>
                {m === "dark" ? t("Dark") : m === "light" ? t("Light") : t("System")}
              </button>
            ))}
          </div>
          <div className="seg">
            {(["en", "ru"] as const).map((l) => (
              <button key={l} className={cfg.language === l ? "on" : ""} onClick={() => set("language", l)}>
                {l === "en" ? "English" : "Русский"}
              </button>
            ))}
          </div>
        </div>
      </header>

      <section className="card">
        <h2>{t("Preset")}</h2>
        <div className="preset-grid">
          {PRESETS.map((p) => (
            <button
              key={p}
              className={`preset ${cfg.preset === p ? "on" : ""}`}
              onClick={() => onChange(p === "custom" ? { ...cfg, preset: "custom" } : applyPreset(cfg, p))}
            >
              <b>{t(PRESET_LABEL[p][0])}</b>
              <span>{t(PRESET_LABEL[p][1])}</span>
            </button>
          ))}
        </div>
      </section>

      <div className="cols">
        <section className="card">
          <h2>{t("Format, Q1 cubes and depth K")}</h2>
          <Row label={t("Weight format")} hint={t("auto = Q1 cubes on GPU")}>
            <Seg value={cfg.weight_format} options={WEIGHT_FORMATS} onPick={(v) => set("weight_format", v)} />
          </Row>
          <Row label={t("K depth mode")} hint={t("auto / auto-KL / manual")} disabled={!q1}>
            <Seg value={cfg.k_mode} options={K_MODES} labels={{ auto_vram: "auto", auto_kl: "auto-KL", manual: t("manual") }} onPick={(v) => set("k_mode", v)} />
          </Row>
          {cfg.k_mode === "manual" ? (
            <Row label={t("Depth K (planes)")} hint={t("≈ {n}-bit cube", { n: cfg.q1_planes })} disabled={!q1}>
              <Slider min={1} max={16} value={cfg.q1_planes} onChange={(v) => set("q1_planes", v)} />
            </Row>
          ) : (
            <>
              <Row label={t("Auto-K min")} disabled={!q1}>
                <Slider min={1} max={cfg.max_q1_planes} value={cfg.min_q1_planes} onChange={(v) => set("min_q1_planes", v)} />
              </Row>
              <Row label={t("Auto-K max")} disabled={!q1}>
                <Slider min={cfg.min_q1_planes} max={16} value={cfg.max_q1_planes} onChange={(v) => set("max_q1_planes", v)} />
              </Row>
            </>
          )}
          {cfg.k_mode === "auto_kl" && (
            <Row label={t("KL accuracy target")} hint={t("Compared with loaded Q1 depth; original-model quality is measured separately.")} disabled={!q1}>
              <Seg value={cfg.q1_kl_target} options={KL_TARGET_CHOICES} onPick={(v) => set("q1_kl_target", v)} />
            </Row>
          )}
          <Row label={t("Cube root (root_bits)")} disabled={!q1}>
            <Seg value={cfg.cube_root_bits} options={ROOT_BITS_CHOICES} labels={{ null: "auto" }} onPick={(v) => set("cube_root_bits", v)} />
          </Row>
          <Row label={t("lm_head precision")} hint={t("independent head depth")} disabled={!q1}>
            <Seg value={cfg.lm_head_planes} options={LM_HEAD_CHOICES} labels={{ null: "auto" }} onPick={(v) => set("lm_head_planes", v)} />
          </Row>
        </section>

        <section className="card">
          <h2>{t("Engine and memory")}</h2>
          <Row label={t("Device")}>
            <Seg value={cfg.device} options={DEVICE_CHOICES} onPick={(v) => set("device", v)} />
          </Row>
          <Row label={t("VRAM mode")}>
            <Seg value={cfg.vram_mode} options={VRAM_CHOICES} onPick={(v) => set("vram_mode", v)} />
          </Row>
          <Row label={t("RAM pool")} hint={t("auto: WSL memory or host RAM (commit-safe)")}>
            <Seg value={cfg.ram_pool} options={RAM_POOL_CHOICES} onPick={(v) => set("ram_pool", v)} />
          </Row>
          <Row label={t("Expert relay (ABC)")} disabled={!q1}>
            <Toggle on={cfg.expert_relay} onChange={(v) => set("expert_relay", v)} />
          </Row>
          <Row label={t("Speculation / MTP")}>
            <Seg value={cfg.speculation} options={SPEC_CHOICES} onPick={(v) => set("speculation", v)} />
          </Row>
          <Row label={t("RSSF memory guard")} hint={t("Volterra/FDS balance guard")}>
            <Toggle on={cfg.rssf === "on"} onChange={(v) => set("rssf", v ? "on" : "off")} />
          </Row>
          <Row label={t("Disk token ledger")} hint={t("retokenization + archive")}>
            <Toggle on={cfg.token_ledger} onChange={(v) => set("token_ledger", v)} />
          </Row>
          <Row label={t("<think> mode")} hint={t("Applies immediately to new messages")}>
            <Toggle on={cfg.thinking} onChange={(v) => set("thinking", v)} />
          </Row>
        </section>
      </div>

      <section className="card">
        <div className="row between wrap">
          <h2>{t("Launch command")}</h2>
          <button
            className="btn ghost sm"
            onClick={() => {
              void navigator.clipboard.writeText(previewCommand(cfg, "serve")).then(() => {
                setCopiedCmd(true);
                window.setTimeout(() => setCopiedCmd(false), 1500);
              }).catch(() => {});
            }}
          >
            {copiedCmd ? <><IconCheck small /> {t("Copied")}</> : <><IconCopy small /> {t("Copy command")}</>}
          </button>
        </div>
        <p className="muted small">{t("Exactly what the app will run (same as build_argv in the TUI).")}</p>
        <pre className="cmd">{previewCommand(cfg, "serve")}</pre>
      </section>
      {q && <p className="muted small search-empty">{t("Nothing found.")}</p>}
    </div>
    </FilterCtx.Provider>
  );
}

/** Current settings search (lowercase); rows that do not match hide themselves. */
const FilterCtx = createContext("");

function Row({ label, hint, disabled, children }: { label: string; hint?: string; disabled?: boolean; children: ReactNode }) {
  const q = useContext(FilterCtx);
  if (q && !`${label} ${hint || ""}`.toLowerCase().includes(q)) return null;
  return (
    <div className={`set-row ${disabled ? "disabled" : ""}`}>
      <div className="set-label">
        <span>{label}</span>
        {hint && <small>{hint}</small>}
      </div>
      <div className="set-ctl">{children}</div>
    </div>
  );
}

function Seg<V extends string | number | null>({
  value,
  options,
  labels,
  onPick,
}: {
  value: V;
  options: readonly V[];
  labels?: Record<string, string>;
  onPick: (v: V) => void;
}) {
  return (
    <div className="seg">
      {options.map((o) => (
        <button key={String(o)} className={o === value ? "on" : ""} onClick={() => onPick(o)}>
          {labels?.[String(o)] ?? String(o)}
        </button>
      ))}
    </div>
  );
}

function Slider({ min, max, value, onChange }: { min: number; max: number; value: number; onChange: (v: number) => void }) {
  return (
    <div className="slider">
      <input type="range" min={min} max={max} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      <b>{value}</b>
    </div>
  );
}

function Toggle({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return (
    <button className={`toggle ${on ? "on" : ""}`} onClick={() => onChange(!on)} aria-pressed={on}>
      <span />
    </button>
  );
}
