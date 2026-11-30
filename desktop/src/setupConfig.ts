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
