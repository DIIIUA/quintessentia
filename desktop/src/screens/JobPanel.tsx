import { useEffect, useRef, useState } from "react";
import { EngineStatus, jobLogs, jobStatus, jobStop, isNative } from "../native";
import { useT } from "../i18n";

/**
 * Live view of the one-off job (model download / prepare): status, the progress-bar line, the log.
 * Polls twice a second while something runs, slowly otherwise. `onFinished` fires once per job end.
 */
export function JobPanel({ title, onFinished }: { title: string; onFinished?: (ok: boolean) => void }) {
  const t = useT();
  const [status, setStatus] = useState<EngineStatus>({ running: false });
  const [lines, setLines] = useState<string[]>([]);
  const [progress, setProgress] = useState("");
  const next = useRef<number | null>(null);
  const trackedRun = useRef<string | null>(null);
  const reported = useRef(false);
  const logBox = useRef<HTMLPreElement>(null);
  const finished = useRef(onFinished);
  finished.current = onFinished;

  useEffect(() => {
    if (!isNative()) return;
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      let running = false;
      try {
        const s = await jobStatus();
        const run = s.runId || (s.startedAt != null ? String(s.startedAt) : null);
        if (trackedRun.current && run !== trackedRun.current) return;
        if (run) trackedRun.current = run;
        const chunk = await jobLogs(next.current ?? s.logStart ?? 0);
        if (!alive) return;
        running = s.running;
        setStatus(s);
        if (chunk.lines.length) setLines((old) => [...old, ...chunk.lines].slice(-800));
        next.current = chunk.next;
        setProgress(chunk.progress);
        // A cached download can finish before the first poll; still report it once.
        if (!reported.current && !s.running && s.startedAt != null) {
          reported.current = true;
          finished.current?.(s.exitCode === 0);
        }
      } catch {
        /* one failed poll */
      } finally {
        if (alive) timer = window.setTimeout(tick, running ? 500 : 2000);
      }
    };
    tick();
    return () => {
      alive = false;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    if (logBox.current) logBox.current.scrollTop = logBox.current.scrollHeight;
  }, [lines]);

  if (!lines.length && !status.running && status.exitCode == null) return null;
  const pct = /(\d{1,3})%/.exec(progress)?.[1];

  return (
    <div className="job">
      <div className="row between">
        <b className="small">{title}</b>
        <span className={`pill ${status.running ? "ok" : status.exitCode === 0 ? "" : "bad"}`}>
          <i />
          {status.running ? t("running") : status.exitCode === 0 ? t("done") : t("exited with code {c}", { c: status.exitCode ?? "?" })}
        </span>
      </div>
      {status.running && progress && (
        <div className="job-progress">
          <div className="bar">
            <div className="bar-fill" style={{ width: `${pct ? Math.min(100, Number(pct)) : 0}%` }} />
            <span className="mono">{progress.trim().slice(-160)}</span>
          </div>
        </div>
      )}
      <pre className="enginelog job-log" ref={logBox}>{lines.join("\n") || t("No output yet.")}</pre>
      {status.running && (
        <button className="btn danger" onClick={() => jobStop().catch(() => {})}>{t("Stop")}</button>
      )}
    </div>
  );
}
