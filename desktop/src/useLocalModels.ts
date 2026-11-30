import { useCallback, useEffect, useState } from "react";
import { EngineConfig } from "./config";
import { defaultLaunchMode, engineRunOnce, isNative, wslDistros } from "./native";

/** One row of `quintessentia.py models --json`. */
export interface LocalModel {
  index: number;
  name: string;
  path: string;
  format?: string;
  weight_bytes?: number;
  status?: string;
  error?: string;
}

type ModelsState = { status: "idle" | "loading" | "ok" | "error"; list: LocalModel[]; error?: string };

// Shared by the Models and Server tabs: asked once, refreshed on demand.
let cache: ModelsState = { status: "idle", list: [] };
let activeRoute = "";
let requestEpoch = 0;
const routeKey = (cfg: EngineConfig) => JSON.stringify([cfg.launch_mode || defaultLaunchMode(), cfg.wsl_distro, cfg.wsl_repo, cfg.wsl_python, cfg.quintessentia_root, cfg.python_path]);
export const localModelsSnapshot = () => cache;
const listeners = new Set<(s: ModelsState) => void>();
const publish = (s: ModelsState) => {
  cache = s;
  listeners.forEach((l) => l(s));
};

export async function loadModels(cfg: EngineConfig) {
  const key = routeKey(cfg);
  if (!isNative() || (cache.status === "loading" && key === activeRoute)) return;
  const sameRoute = key === activeRoute;
  activeRoute = key;
  const epoch = ++requestEpoch;
  publish({ status: "loading", list: sameRoute ? cache.list : [] });
  try {
    const r = await engineRunOnce(
      {
        argv: ["models", "--json", "--lang", cfg.language],
        mode: cfg.launch_mode || defaultLaunchMode(),
        wslDistro: cfg.wsl_distro,
        wslRepo: cfg.wsl_repo,
        root: cfg.quintessentia_root,
        python: (cfg.launch_mode || defaultLaunchMode()) === "wsl" ? cfg.wsl_python : cfg.python_path,
      },
      120,
    );
    const start = r.stdout.indexOf("[");
    const list = start >= 0 ? (JSON.parse(r.stdout.slice(start)) as LocalModel[]) : [];
    if (r.timed_out) throw new Error("timed out");
    if (r.code !== 0 && !list.length) throw new Error(r.stderr.trim().split("\n").slice(-3).join(" ") || `exit ${r.code}`);
    if (epoch === requestEpoch) publish({ status: "ok", list });
  } catch (e) {
    if (epoch === requestEpoch) publish({ status: "error", list: cache.list, error: String(e) });
  }
}

export function useLocalModels(cfg: EngineConfig, autoLoad = true) {
  const [state, setState] = useState<ModelsState>(cache);
  const route = routeKey(cfg);
  useEffect(() => {
    listeners.add(setState);
    if (autoLoad) void loadModels(cfg);
    setState(cache);
    return () => {
      listeners.delete(setState);
    };
  }, [route, autoLoad]); // hidden first-launch pages must not boot an unselected WSL engine
  const reload = useCallback(() => loadModels(cfg), [cfg]);
  return { ...state, reload };
}

let distroCache: { list: string[]; default?: string | null } | null = null;

/** Installed WSL distros (asked once). Empty list on Linux. */
export function useWslDistros() {
  const [d, setD] = useState(distroCache);
  useEffect(() => {
    if (distroCache || !isNative()) return;
    wslDistros()
      .then((r) => {
        distroCache = r;
        setD(r);
      })
      .catch(() => setD({ list: [] }));
  }, []);
  return d;
}

export const fmtGiB = (bytes?: number) => (bytes ? `${(bytes / 2 ** 30).toFixed(1)} GiB` : "—");
