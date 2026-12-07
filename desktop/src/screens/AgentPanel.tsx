import { useEffect, useState } from "react";
import type { AgentRun, Approval } from "../agent";
import type { Json } from "../api";
import { useT } from "../i18n";

export interface PendingApproval { tool: string; args: Json; workspace: string; decide: (decision: Approval) => void }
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
    <pre>{JSON.stringify(pending.args, null, 2)}</pre>
    <div className="row wrap"><button autoFocus className="btn" onClick={() => pending.decide("deny")}>{t("Deny")}</button>
      <button className="btn" onClick={() => pending.decide("always")}>{t(pending.tool === "run_shell" ? "Always allow this tool" : "Always allow this tool in this folder")}</button>
      <button className="btn primary" onClick={() => pending.decide("once")}>{t("Allow once")}</button></div>
  </section></div>;
}
export function AgentPanel({ run, busy, resume, review }: { run: AgentRun; busy: boolean; resume: () => void; review: (id: string, result: string) => void }) {
  const t = useT();
  const [reviewingId, setReviewingId] = useState<string | null>(null);
  const [reviewText, setReviewText] = useState("");
  const commitReview = (id: string) => {
    review(id, reviewText);
    setReviewingId(null);
    setReviewText("");
  };
  return <details className="agent-panel" open={run.status !== "done"}>
    <summary>{t("Agent")}: {t(run.status)} · {t("steps: {n}", { n: run.steps })} · {t("tool calls: {n}", { n: run.toolCalls })} · {t("tokens: {n}", { n: (run.estimatedTokens ? "≈" : "") + run.tokens })}</summary>
    <p>{run.goal}</p>{run.reason && <p className="warn">{t(run.reason)}</p>}
    {run.plan.length > 0 && <ol>{run.plan.map((step, i) => <li key={i}>{step.status === "completed" ? "✓" : step.status === "in_progress" ? "◉" : "○"} {step.title}</li>)}</ol>}
    <div className="tool-journal">{run.journal.map(record => <details key={record.id}><summary>{record.tool} · {t(record.status)} · {new Date(record.at).toLocaleTimeString()}</summary>
      <pre>{JSON.stringify(record.arguments, null, 2)}</pre><pre>{record.result}</pre>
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
    </details>)}</div>
    {!busy && ["paused", "budget", "error", "attention"].includes(run.status) && <button className="btn" onClick={resume}>{t("Resume agent")}</button>}
  </details>;
}
