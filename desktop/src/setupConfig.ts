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

/**
 * The engine on the other side of a Windows PC (WSL when this one is Windows, and the reverse).
 * Each engine keeps its own model library, so a model downloaded by one is invisible to the other.
 * Null on Linux, or when no Windows engine is configured while WSL is in use.
 */
export function otherRoute(cfg: EngineConfig, windows = onWindows()) {
  if (!windows) return null;
  if (launchMode(cfg, windows) === "native") {
    return { mode: "wsl" as const, wslDistro: cfg.wsl_distro, wslRepo: cfg.wsl_repo, root: cfg.quintessentia_root, python: cfg.wsl_python };
  }
  if (!cfg.python_path.trim() && !cfg.quintessentia_root.trim()) return null;
  return { mode: "native" as const, wslDistro: cfg.wsl_distro, wslRepo: cfg.wsl_repo, root: cfg.quintessentia_root, python: cfg.python_path };
}

/** A model folder path as the receiving engine sees it: WSL paths through \\wsl.localhost, Windows drives through /mnt. */
export function crossEnginePath(path: string, from: "wsl" | "native", distro: string): string | null {
  if (from === "wsl") {
    if (!path.startsWith("/") || !distro) return null;
    return "\\\\wsl.localhost\\" + distro + path.replace(/\//g, "\\");
  }
  const drive = /^([A-Za-z]):[\\/](.*)$/.exec(path);
  if (!drive) return null;
  return `/mnt/${drive[1].toLowerCase()}/${drive[2].replace(/\\/g, "/")}`;
}
