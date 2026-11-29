import { useEffect, useState } from "react";
import { EngineConfig } from "../config";
import { engineStatus, isNative } from "../native";
import { restartEngine } from "../engineActions";
import { EngineState } from "../useEngine";
import { useT } from "../i18n";

/**
 * Shown when the chosen model differs from the one the running engine has loaded.
 * The engine cannot swap models on the fly, so the only honest action is a restart — on request.
 */
export function ModelMismatch({ engine, cfg }: { engine: EngineState; cfg: EngineConfig }) {
  const t = useT();
  const [ownEngine, setOwnEngine] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const running = engine.status === "online" ? engine.info?.model_id : undefined;

  // Restart is offered only for the engine this app started (not one launched elsewhere).
  useEffect(() => {
    if (!isNative()) return;
    engineStatus()
      .then((s) => setOwnEngine(s.running))
      .catch(() => setOwnEngine(false));
  }, [engine.status, running]);

  if (!running || !cfg.model || sameModel(running, cfg.model)) return null;

  return (
    <div className="banner warn mismatch">
      <span>{t("The engine is running {a}; selected: {b}. Models change on restart.", { a: running, b: cfg.model })}</span>
      {ownEngine ? (
        <button
          className="btn ghost"
          disabled={busy}
          onClick={async () => {
            setBusy(true);
            setErr("");
            try {
              await restartEngine(cfg);
            } catch (e) {
              setErr(String(e));
            } finally {
              setBusy(false);
            }
          }}
        >
          {busy ? t("Restarting…") : t("Restart with {m}", { m: cfg.model })}
        </button>
      ) : (
        <span className="muted small">{t("This engine was started outside the app: restart it there.")}</span>
      )}
      {err && <span className="err small">{err}</span>}
    </div>
  );
}

/** The engine reports a model id; the app stores a folder name or path. Compare by the last path part. */
function sameModel(a: string, b: string) {
  const last = (s: string) => s.replace(/[\\/]+$/, "").split(/[\\/]/).pop()!.toLowerCase();
  return last(a) === last(b);
}
