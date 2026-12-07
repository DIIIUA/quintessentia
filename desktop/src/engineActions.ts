// Engine start / restart shared by the Server and Models tabs.
import { setEngineUrl } from "./api";
import { EngineConfig, buildArgv } from "./config";
import { engineRunOnce, engineStart, engineStatus, engineStop, networkInfo } from "./native";
import { engineRoute, launchMode } from "./setupConfig";

const baseArgs = (cfg: EngineConfig, argv: string[]) => ({ argv, ...engineRoute(cfg) });

const advertiseByRoute = new Map<string, boolean>();

/** Does the installed engine know `serve --advertise-host`? Cached per engine route; managed installs >=2.4 always do. */
async function engineKnowsAdvertise(cfg: EngineConfig): Promise<boolean> {
  const route = engineRoute(cfg);
  const targetRoot = route.mode === "wsl" ? route.wslRepo : route.root;
  if (/[\\/]envs[\\/]2\./.test(targetRoot || "") || /[\\/]envs[\\/]2\./.test(route.python || "")) {
    return true;
  }
  const key = JSON.stringify(route);
  const cached = advertiseByRoute.get(key);
  if (cached != null) return cached;
  try {
    const r = await engineRunOnce(baseArgs(cfg, ["serve", "--help"]), 60);
    const ok = r.stdout.includes("--advertise-host");
    advertiseByRoute.set(key, ok);
    return ok;
  } catch {
    return false;
  }
}

/**
 * The full start command. In WSL the engine only sees its WSL-internal address, so the app tells it the
 * PC's real LAN address (`--advertise-host`) for the passport, the web URL and the LAN beacon —
 * when the engine listens on the network and knows that flag. On Linux the engine sees the right address itself.
 */
export async function launchArgs(cfg: EngineConfig) {
  const argv = buildArgv(cfg, "serve");
  const mode = launchMode(cfg);
  if (mode === "wsl" && cfg.host === "0.0.0.0" && (await engineKnowsAdvertise(cfg))) {
    try {
      const net = await networkInfo(cfg.port, cfg.wsl_distro);
      const ip = net.host_ips[0];
      if (ip) argv.push("--advertise-host", ip);
    } catch {
      /* fall back to the engine's own detection */
    }
  }
  return baseArgs(cfg, argv);
}

/** Points the app at the engine it starts (and its key, when protection is on). */
export function connectToLaunched(cfg: EngineConfig) {
  setEngineUrl(`http://127.0.0.1:${cfg.port}`);
  try {
    localStorage.setItem("q.apiKey", cfg.require_auth ? cfg.api_key : "");
  } catch {
    /* ignore */
  }
}

/**
 * The engine has no hot model swap: a different model means a restart.
 * Stops the engine gracefully (SIGINT → SIGTERM → SIGKILL), waits until it is gone, starts it again.
 */
export async function restartEngine(cfg: EngineConfig): Promise<void> {
  await engineStop();
  for (let i = 0; i < 40; i++) {
    const s = await engineStatus();
    if (!s.running) break;
    await new Promise((r) => setTimeout(r, 250));
  }
  await engineStart(await launchArgs(cfg));
  connectToLaunched(cfg);
}
