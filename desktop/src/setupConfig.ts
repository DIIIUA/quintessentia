import { EngineConfig } from "./config";
import { SetupResult } from "./native";

/** A verified installation changes only launch paths; model and tuning remain user choices. */
export function adoptSetup(cfg: EngineConfig, result: SetupResult, mode: "native" | "wsl", distro: string): EngineConfig {
  return {
    ...cfg, launch_mode: mode, device: result.backend === "cpu" ? "cpu" : "auto",
    ...(mode === "wsl"
      ? { wsl_distro: distro, wsl_repo: result.root, wsl_python: result.python, wsl_models_dir: result.modelsDir }
      : { quintessentia_root: result.root, python_path: result.python, native_models_dir: result.modelsDir }),
  };
}

const onWindows = () => typeof navigator !== "undefined" && /Windows/i.test(navigator.userAgent);

/**
 * Where every engine command runs: the one rule for the Server, Models, Doctor and First launch tabs.
 * An explicit choice wins. "Auto" on Linux is the local engine. "Auto" on Windows is the Windows engine
 * once one is configured (and no WSL interpreter is), otherwise WSL as before.
 */
export function launchMode(cfg: EngineConfig, windows = onWindows()): "wsl" | "native" {
  if (cfg.launch_mode) return cfg.launch_mode;
  if (!windows) return "native";
  const nativeEngine = Boolean(cfg.python_path.trim() || cfg.quintessentia_root.trim());
  return nativeEngine && !cfg.wsl_python.trim() ? "native" : "wsl";
}

/** The launch fields of one engine command, consistent with {@link launchMode}. */
export function engineRoute(cfg: EngineConfig, windows = onWindows()) {
  const mode = launchMode(cfg, windows);
  return {
    mode,
    wslDistro: cfg.wsl_distro,
    wslRepo: cfg.wsl_repo,
    root: cfg.quintessentia_root,
    python: mode === "wsl" ? cfg.wsl_python : cfg.python_path,
  };
}
