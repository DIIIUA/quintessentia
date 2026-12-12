import { useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import type { AgentRun, Approval } from "../agent";
import type { Json } from "../api";
import { isNative } from "../native";
import { useT } from "../i18n";

export interface PendingApproval { tool: string; args: Json; workspace: string; decide: (decision: Approval) => void }

function ToolArgsView({ tool, args }: { tool: string; args: Json }) {
  if (tool === "edit_file" && typeof args?.old_text === "string" && typeof args?.new_text === "string") {
    const oldLines = args.old_text.split(/\r?\n/);
    const newLines = args.new_text.split(/\r?\n/);
    return (
      <div className="diff-view">
        {args.path && <div className="diff-head">{String(args.path)}</div>}
        <pre className="diff-body">
          {oldLines.map((line, i) => <span key={`d${i}`} className="diff-del">- {line}{"\n"}</span>)}
          {newLines.map((line, i) => <span key={`a${i}`} className="diff-add">+ {line}{"\n"}</span>)}
        </pre>
      </div>
    );
  }
  if (tool === "write_file" && typeof args?.content === "string") {
    const lineCount = args.content ? args.content.split(/\r?\n/).length : 0;
    const preview = args.content.length > 8000 ? args.content.slice(0, 8000) + "\n… [preview truncated]" : args.content;
    return (
      <div className="diff-view">
        <div className="diff-head">{String(args.path || "")} · {lineCount} lines</div>
        <pre className="diff-body">{preview}</pre>
      </div>
    );
  }
  if (tool === "run_shell" && typeof args?.command === "string") {
    return (
      <div className="diff-view">
        <div className="diff-head">shell{args.timeout_s ? ` · timeout ${args.timeout_s}s` : ""}</div>
        <pre className="diff-body">$ {args.command}</pre>
      </div>
    );
  }
  return <pre>{JSON.stringify(args, null, 2)}</pre>;
}

export function ApprovalDialog({ pending }: { pending: PendingApproval | null }) {
  const t = useT();
  useEffect(() => {
    if (!pending) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        pending.decide("deny");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pending]);
  if (!pending) return null;
  return <div className="modal-bg" role="presentation"><section className="approval-dialog" role="dialog" aria-modal="true" aria-label={t("Tool approval")}>
    <h2>{t("Tool approval")}</h2><b>{pending.tool}</b><p className="muted">{pending.workspace}</p>
    {pending.tool === "run_shell" && <p className="warn">{t("This command runs with your account's permissions. The working folder does not sandbox the shell.")}</p>}
    <ToolArgsView tool={pending.tool} args={pending.args} />
    <div className="row wrap"><button autoFocus className="btn" onClick={() => pending.decide("deny")}>{t("Deny")}</button>
      <button className="btn" onClick={() => pending.decide("always")}>{t(pending.tool === "run_shell" ? "Always allow this tool" : "Always allow this tool in this folder")}</button>
      <button className="btn primary" onClick={() => pending.decide("once")}>{t("Allow once")}</button></div>
  </section></div>;
}

export function AgentPanel({ run, busy, resume, review }: { run: AgentRun; busy: boolean; resume: () => void; review: (id: string, result: string) => void }) {
  const t = useT();
  const [reviewingId, setReviewingId] = useState<string | null>(null);
  const [reviewText, setReviewText] = useState("");
  const [liveOut, setLiveOut] = useState("");

  useEffect(() => {
    if (!isNative() || run.status !== "running") return;
    setLiveOut("");
    let disposed = false;
    let stop: (() => void) | undefined;
    void listen<{ runId: string; text: string; channel: string }>("agent-output", event => {
      if (event.payload.runId === run.id) {
        setLiveOut(prev => (prev + event.payload.text).slice(-16000));
      }
    }).then(unlisten => {
      if (disposed) unlisten();
      else stop = unlisten;
    });
    return () => {
      disposed = true;
      stop?.();
    };
  }, [run.id, run.status]);

  const commitReview = (id: string) => {
    review(id, reviewText);
    setReviewingId(null);
    setReviewText("");
  };
  const doneSteps = run.plan.filter(s => s.status === "completed").length;
  return <details className="agent-panel" open={run.status !== "done"}>
    <summary>{t("Agent")}: {t(run.status)} · {t("steps: {n}", { n: run.steps })} · {t("tool calls: {n}", { n: run.toolCalls })} · {t("tokens: {n}", { n: (run.estimatedTokens ? "≈" : "") + run.tokens })}</summary>
    <p>{run.goal}</p>{run.reason && <p className="warn">{t(run.reason)}</p>}
    {run.plan.length > 0 && (
      <div className="plan-box">
        <div className="plan-bar">
          <div className="plan-bar-fill" style={{ width: `${Math.round((doneSteps / run.plan.length) * 100)}%` }} />
        </div>
        <ol>{run.plan.map((step, i) => <li key={i} className={`plan-${step.status}`}>{step.status === "completed" ? "✓" : step.status === "in_progress" ? "◉" : "○"} {step.title}</li>)}</ol>
      </div>
    )}
    {run.status === "running" && liveOut && (
      <pre className="live-tool-out">{liveOut}</pre>
    )}
    <div className="tool-journal">{run.journal.map(record => {
      const dur = record.endedAt ? ` · ${((record.endedAt - record.at) / 1000).toFixed(1)} s` : "";
      return <details key={record.id}><summary>{record.tool} · {t(record.status)} · {new Date(record.at).toLocaleTimeString()}{dur}</summary>
      <ToolArgsView tool={record.tool} args={record.arguments} />
      {record.result && <pre>{record.result}</pre>}
      {record.status === "uncertain" && !busy && (
        reviewingId === record.id ? (
          <div style={{ marginTop: 8 }}>
            <p className="muted small" style={{ marginBottom: 6 }}>
              {t("Check what the tool actually did, then enter its observed result. It will not be executed again.")}
            </p>
            <div className="inline-form">
              <input
                autoFocus
                placeholder={t("Observed result…")}
                value={reviewText}
                onChange={e => setReviewText(e.target.value)}
                onKeyDown={e => {
                  if (e.key === "Enter") commitReview(record.id);
                  if (e.key === "Escape") { setReviewingId(null); setReviewText(""); }
                }}
              />
              <button className="btn primary sm" onClick={() => commitReview(record.id)}>{t("Save")}</button>
              <button className="btn ghost sm" onClick={() => { setReviewingId(null); setReviewText(""); }}>{t("Cancel")}</button>
            </div>
          </div>
        ) : (
          <button className="btn sm" onClick={() => { setReviewingId(record.id); setReviewText(""); }}>{t("Record observed result")}</button>
        )
      )}
    </details>;
    })}</div>
    {!busy && ["paused", "budget", "error", "attention"].includes(run.status) && <button className="btn" onClick={resume}>{t("Resume agent")}</button>}
  </details>;
}
