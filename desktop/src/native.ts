// Calls into the native (Rust) side. In a plain browser preview these are unavailable.
import { invoke } from "@tauri-apps/api/core";

export const isNative = (): boolean => typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

/** One GPU sample read directly from the NVIDIA driver (NVML). Missing fields are not reported by the card. */
export interface GpuSample {
  name?: string;
  util_pct?: number;
  mem_util_pct?: number;
  vram_used_mib?: number;
  vram_total_mib?: number;
  temp_c?: number;
  power_w?: number;
  power_cap_w?: number;
  clock_mhz?: number;
  fan_pct?: number;
  pcie_rx_mbs?: number;
  pcie_tx_mbs?: number;
}

export const gpuStats = (pcie = false) => invoke<GpuSample>("gpu_stats", { index: 0, pcie });

export interface GpuProcess {
  pid: number;
  name: string;
  used_mib: number;
}
export const gpuProcesses = () => invoke<GpuProcess[]>("gpu_processes", { index: 0 });
export const storePurge = () => invoke<number>("store_purge");

/** The engine's live counters file (written for every request, from any client). `data` is null when unchanged. */
export const engineTelemetry = (sinceMs?: number, port?: number) =>
  invoke<{ mtime_ms: number; data: Record<string, any> | null }>("engine_telemetry", { sinceMs: sinceMs ?? null, port: port ?? null });

export interface EngineStartArgs {
  argv: string[];
  mode: "wsl" | "native";
  wslDistro?: string;
  wslRepo?: string;
  root?: string;
  python?: string;
}

export interface EngineStatus {
  running: boolean;
  pid?: number | null;
  exitCode?: number | null;
  startedAt?: number | null;
  runId?: string | null;
  logStart?: number | null;
  logPath?: string | null;
}

export const engineStart = (args: EngineStartArgs) => invoke<string>("engine_start", { args });
export const engineStop = () => invoke<void>("engine_stop");
export const engineStatus = () => invoke<EngineStatus>("engine_status");
export interface LogChunk {
  lines: string[];
  next: number;
  /** The line a progress bar keeps rewriting (download %, etc.). */
  progress: string;
}
export const engineLogs = (since: number) => invoke<LogChunk>("engine_logs", { since });

/** One-off long commands with live output (model download / prepare). One at a time. */
export const jobStart = (args: EngineStartArgs) => invoke<string>("job_start", { args });
export const jobStop = () => invoke<void>("job_stop");
export const jobStatus = () => invoke<EngineStatus>("job_status");
export const jobLogs = (since: number) => invoke<LogChunk>("job_logs", { since });
export interface PortStatus {
  host_free: boolean;
  wsl_free?: boolean | null;
}

/** `wslDistro` set = also look inside WSL (a Windows portproxy alone is not a conflict). */
export const portStatus = (port: number, wslDistro?: string) => invoke<PortStatus>("port_status", { port, wslDistro: wslDistro ?? null });

/** Saves text as a .md file in Downloads (desktop app); browser preview downloads it instead. */
export async function exportMarkdown(name: string, content: string): Promise<string> {
  if (isNative()) return invoke<string>("export_text", { name, content });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type: "text/markdown" }));
  a.download = `${name}.md`;
  a.click();
  return a.download;
}

export const wslDistros = () => invoke<{ list: string[]; default?: string | null }>("wsl_distros");

export interface WslMemoryInfo {
  supported: boolean;
  path: string;
  hostTotalGib: number;
  hostAvailGib: number;
  commitLimitGib: number;
  commitAvailGib: number;
  vramTotalGib?: number | null;
  configuredGib?: number | null;
  swapGib?: number | null;
  swapFile?: string | null;
  swapDriveFreeGib?: number | null;
  effectiveGib: number;
  recommendedGib: number;
  maxAllowedGib: number;
  status: "optimal" | "default_unconfigured" | "too_high" | "too_low" | "custom" | "unsupported";
  commitTight: boolean;
  recommendedMinCommitGib: number;
}
export const wslMemoryInfo = () => invoke<WslMemoryInfo>("wsl_memory_info");
export const wslMemoryApply = (opts?: { memoryGib?: number | null; swapGib?: number | null; swapFile?: string | null }) =>
  invoke<WslMemoryInfo>("wsl_memory_apply", {
    memoryGib: opts?.memoryGib ?? null,
    swapGib: opts?.swapGib ?? null,
    swapFile: opts?.swapFile ?? null,
  });
export const wslShutdown = () => invoke<void>("wsl_shutdown");
export const openLogsDir = () => invoke<string>("open_logs_dir");
export const modelDelete = (args: {
  modelName: string;
  mode: "wsl" | "native";
  wslDistro?: string;
  wslRepo?: string;
  root?: string;
  modelsDir?: string;
}) => invoke<string>("model_delete", { args });

export interface NetInfo {
  host_ips: string[];
  wsl_ip?: string | null;
  wsl_gateway?: string | null;
  /** [listen address, target address, target port] */
  forwards: [string, string, number][];
}

/** `wslDistro` given (even "") = the engine runs in WSL; omitted = native (Linux). */
export const networkInfo = (port: number, wslDistro?: string) => invoke<NetInfo>("network_info", { port, wslDistro: wslDistro ?? null });
export const fixPortproxy = (port: number, target: string) => invoke<void>("fix_portproxy", { port, target });

export interface RunOnce {
  code?: number | null;
  stdout: string;
  stderr: string;
  timed_out: boolean;
}

/** Runs a short CLI command (`models --json`, `doctor`, …) the same way the engine is started. */
export const engineRunOnce = (args: EngineStartArgs, timeoutS = 90) => invoke<RunOnce>("engine_run_once", { args, timeoutS });

/** Windows runs the engine in WSL; Linux runs it directly. */
export const defaultLaunchMode = (): "wsl" | "native" =>
  typeof navigator !== "undefined" && /Windows/i.test(navigator.userAgent) ? "wsl" : "native";

export interface SetupResult {
  root: string; python: string; modelsDir: string; backend: "cpu" | "cuda";
  version: string; engineSha256: string; torch: string; transformers: string; cuda: boolean;
  mode: "native" | "wsl"; wslDistro: string;
}
export const setupStart = (args: { mode: "wsl" | "native"; backend: "cpu" | "cuda"; wslDistro?: string; modelsDir?: string }) => invoke<string>("setup_start", { args });
export const setupStatus = () => invoke<{ status: EngineStatus; result: SetupResult | null }>("setup_status");
export const setupLogs = (since: number) => invoke<LogChunk>("setup_logs", { since });
export const setupCancel = () => invoke<void>("setup_cancel");
