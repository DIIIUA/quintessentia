// Mirror of TuiConfig in quintessentia_cli/tui.py: same fields, presets and argv.
// Keep this file in step with tui.py so the app launches the engine exactly like the TUI.

export const WEIGHT_FORMATS = ["auto", "q1_cubes", "bf16", "q8", "q6", "q4", "q2", "q1"] as const;
export const K_MODES = ["auto_vram", "auto_kl", "manual"] as const;
export const PRESETS = ["auto", "auto_kl", "quality", "balanced", "speed", "bf16", "custom"] as const;
export const ROOT_BITS_CHOICES = [null, 2, 4, 8, 16] as const;
export const LM_HEAD_CHOICES = [null, 4, 5, 6, 8, 12, 16] as const;
export const KL_TARGET_CHOICES = [0.01, 0.02, 0.05, 0.1, 0.2] as const;
export const SPEC_CHOICES = ["auto", "off", "lookup", "native", "q1"] as const;
export const VRAM_CHOICES = ["normal", "turbo"] as const;
export const DEVICE_CHOICES = ["auto", "cpu"] as const;
export const RAM_POOL_CHOICES = ["auto", "off", "2GiB", "4GiB", "6GiB", "8GiB", "10GiB", "50%", "75%"] as const;

export interface EngineConfig {
  language: "en" | "ru";
  model: string | null;
  preset: (typeof PRESETS)[number];
  weight_format: (typeof WEIGHT_FORMATS)[number];
  k_mode: (typeof K_MODES)[number];
  q1_planes: number;
  q1_kl_target: number;
  cube_root_bits: number | null;
  lm_head_planes: number | null;
  min_q1_planes: number;
  max_q1_planes: number;
  device: (typeof DEVICE_CHOICES)[number];
  vram_mode: (typeof VRAM_CHOICES)[number];
  ram_pool: string;
  expert_relay: boolean;
  speculation: (typeof SPEC_CHOICES)[number];
  rssf: "on" | "off";
  token_ledger: boolean;
  session_id: string;
  thinking: boolean;
  hud: boolean;
  port: number;
  host: string;
  require_auth: boolean;
  api_key: string;
  /** App-side paths (not engine flags). Empty = find automatically. */
  quintessentia_root: string;
  python_path: string;
  /** "" = automatic: WSL on Windows, native on Linux. */
  launch_mode: "" | "wsl" | "native";
  /** Instructions sent first in every chat (app-side, not an engine flag). */
  instructions: string;
  /** Interface size, independent of the system scale (app-side). */
  ui_scale: number;
  /** "dark" by default; "auto" follows the OS (WSLg and many Linux desktops report light). */
  theme: "dark" | "light" | "auto";
  wsl_distro: string;
  wsl_repo: string;
  wsl_python: string;
  wsl_models_dir: string;
  native_models_dir: string;
}

export const DEFAULT_CONFIG: EngineConfig = {
  language: "en",
  model: null,
  preset: "auto",
  weight_format: "auto",
  k_mode: "auto_vram",
  q1_planes: 5,
  q1_kl_target: 0.05,
  cube_root_bits: null,
  lm_head_planes: null,
  min_q1_planes: 3,
  max_q1_planes: 8,
  device: "auto",
  vram_mode: "normal",
  ram_pool: "auto",
  expert_relay: false,
  speculation: "auto",
  rssf: "on",
  token_ledger: true,
  session_id: "default",
  thinking: true,
  hud: false,
  port: 8787,
  host: "0.0.0.0",
  require_auth: false,
  api_key: "",
  quintessentia_root: "",
  python_path: "",
  launch_mode: "",
  instructions: "",
  ui_scale: 1,
  theme: "dark",
  wsl_distro: "", // "" = the default WSL distro
  wsl_repo: "~/quintessentia",
  wsl_python: "",
  wsl_models_dir: "",
  native_models_dir: "",
};

/** 128-bit random key from the OS cryptographic generator, in the engine's own key format. */
export function generateApiKey(): string {
  const b = new Uint8Array(16);
  crypto.getRandomValues(b);
  return "quintessentia-" + Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}

/** Same values as TuiConfig.apply_preset. */
export function applyPreset(c: EngineConfig, name: EngineConfig["preset"]): EngineConfig {
  const n: EngineConfig = { ...c, preset: name };
  switch (name) {
    case "auto":
      return { ...n, weight_format: "auto", k_mode: "auto_vram", q1_planes: 5, cube_root_bits: null, lm_head_planes: null, min_q1_planes: 3, max_q1_planes: 8 };
    case "auto_kl":
      return { ...n, weight_format: "q1_cubes", k_mode: "auto_kl", q1_kl_target: 0.05, cube_root_bits: 8, lm_head_planes: null, min_q1_planes: 3, max_q1_planes: 8 };
    case "quality":
      return { ...n, weight_format: "q1_cubes", k_mode: "manual", q1_planes: 8, cube_root_bits: 8, lm_head_planes: 8 };
    case "balanced":
      return { ...n, weight_format: "q1_cubes", k_mode: "manual", q1_planes: 5, cube_root_bits: 8, lm_head_planes: 6 };
    case "speed":
      return { ...n, weight_format: "q1_cubes", k_mode: "manual", q1_planes: 4, cube_root_bits: 8, lm_head_planes: 5 };
    case "bf16":
      return { ...n, weight_format: "bf16", k_mode: "auto_vram", cube_root_bits: null, lm_head_planes: null };
    default:
      return n;
  }
}

/** Same vector as TuiConfig.build_argv. */
export function buildArgv(c: EngineConfig, action: "chat" | "serve" | "bench" | "doctor"): string[] {
  const a: string[] = [action, "--lang", c.language];
  if (c.model) a.push("--model", c.model);
  a.push("--device", c.device, "--vram-mode", c.vram_mode, "--weight-format", c.weight_format);
  a.push("--ram-pool", c.ram_pool);
  const q1 = ["auto", "q1_cubes", "q1"].includes(c.weight_format);
  if (action === "doctor") {
    if (q1 && c.k_mode === "manual") a.push("--q1-planes", String(c.q1_planes));
    a.push("--speculation", c.speculation, "--rssf", c.rssf);
    return a;
  }
  if (c.expert_relay && q1) a.push("--expert-relay");
  if (q1) {
    if (c.k_mode === "manual") a.push("--q1-planes", String(c.q1_planes), "--no-auto-fit-q1");
    else if (c.k_mode === "auto_kl")
      a.push("--auto-fit-q1", "--min-q1-planes", String(c.min_q1_planes), "--max-q1-planes", String(c.max_q1_planes), "--q1-kl-target", String(c.q1_kl_target));
    else a.push("--auto-fit-q1", "--min-q1-planes", String(c.min_q1_planes), "--max-q1-planes", String(c.max_q1_planes));
    if (c.cube_root_bits != null) {
      let root = c.cube_root_bits;
      if (c.k_mode === "manual" && c.q1_planes > root) root = c.q1_planes > 8 ? 16 : 8;
      a.push("--cube-root-bits", String(root));
    }
    if (c.lm_head_planes != null) a.push("--lm-head-planes", String(c.lm_head_planes));
  }
  a.push("--speculation", c.speculation, "--rssf", c.rssf);
  a.push(c.token_ledger ? "--token-ledger" : "--no-token-ledger");
  if (c.token_ledger && c.session_id && c.session_id !== "default") a.push("--session-id", c.session_id);
  if (c.hud) a.push("--hud");
  if (action === "chat" && !c.thinking) a.push("--no-think");
  if (action === "serve") {
    a.push("--host", c.host, "--port", String(c.port));
    if (c.require_auth) {
      a.push("--require-auth");
      if (c.api_key) a.push("--api-key", c.api_key);
    }
  }
  if (action === "bench") {
    a.push("--runs", "3", "--max-tokens", "64");
    if (!c.thinking) a.push("--no-think");
  }
  return a;
}

/** Command line for display. The API key is masked so it never shows on screen or in screenshots. */
export function previewCommand(c: EngineConfig, action: Parameters<typeof buildArgv>[1] = "serve") {
  const argv = buildArgv(c, action);
  const i = argv.indexOf("--api-key");
  if (i >= 0) argv[i + 1] = "<api-key>";
  return ["quintessentia", ...argv].map((p) => (p.includes(" ") ? `'${p}'` : p)).join(" ");
}

export function loadConfig(): EngineConfig {
  try {
    const raw = localStorage.getItem("q.config");
    if (raw) return { ...DEFAULT_CONFIG, ...JSON.parse(raw) };
  } catch {
    /* fall back to defaults */
  }
  return { ...DEFAULT_CONFIG };
}

export function saveConfig(c: EngineConfig) {
  try {
    localStorage.setItem("q.config", JSON.stringify(c));
  } catch {
    /* storage unavailable */
  }
}
