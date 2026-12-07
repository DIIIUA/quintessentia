import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { useT } from "../i18n";
import { IconFolder } from "../icons";
import { isNative, wslMemoryApply, wslMemoryInfo, WslMemoryInfo, wslShutdown } from "../native";

/**
 * Hardware-aware WSL2 memory & SSD swap advisor and safe `.wslconfig` updater.
 * Shown only on Windows in WSL mode.
 */
export function WslMemoryCard({ disabled = false }: { disabled?: boolean }) {
  const t = useT();
  const [info, setInfo] = useState<WslMemoryInfo | null>(null);
  const [busy, setBusy] = useState<"" | "apply" | "swap" | "restart">("");
  const [appliedNote, setAppliedNote] = useState("");
  const [restarted, setRestarted] = useState(false);
  const [error, setError] = useState("");
  const [swapGb, setSwapGb] = useState<string>("24");
  const [swapPath, setSwapPath] = useState<string>("");

  useEffect(() => {
    if (!isNative()) return;
    let alive = true;
    void wslMemoryInfo()
      .then((res) => {
        if (alive && res.supported) {
          setInfo(res);
          if (res.swapGib != null) setSwapGb(String(Math.round(res.swapGib)));
          if (res.swapFile) setSwapPath(res.swapFile);
        }
      })
      .catch(() => { /* non-Windows or unavailable */ });
    return () => { alive = false; };
  }, []);

  if (!info || !info.supported) return null;

  async function applyRecommended() {
    if (!info) return;
    setBusy("apply");
    setError("");
    setRestarted(false);
    try {
      const next = await wslMemoryApply({ memoryGib: info.recommendedGib });
      setInfo(next);
      setAppliedNote(t("Saved memory={g}GB to {p}. Restart WSL so Linux sees the new limit.", { g: info.recommendedGib, p: next.path }));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy("");
    }
  }

  async function applySwap() {
    if (!info) return;
    const parsedGb = Number(swapGb);
    if (!Number.isFinite(parsedGb) || parsedGb < 0 || parsedGb > 128) {
      setError(t("Swap size must be between 0 and 128 GB."));
      return;
    }
    setBusy("swap");
    setError("");
    setRestarted(false);
    try {
      const next = await wslMemoryApply({
        swapGib: Math.round(parsedGb),
        swapFile: swapPath.trim() || null,
      });
      setInfo(next);
      if (next.swapFile) setSwapPath(next.swapFile);
      setAppliedNote(t("Saved WSL swap settings to {p}. Restart WSL to apply.", { p: next.path }));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy("");
    }
  }

  async function pickSwapFolder() {
    try {
      const folder = await open({ directory: true, multiple: false });
      if (typeof folder === "string" && folder.trim()) {
        const clean = folder.replace(/[\\/]+$/, "");
        setSwapPath(`${clean}\\swap.vhdx`);
      }
    } catch {
      /* dialog cancelled */
    }
  }

  async function restartWsl() {
    setBusy("restart");
    setError("");
    try {
      await wslShutdown();
      setRestarted(true);
      setAppliedNote("");
      const next = await wslMemoryInfo();
      if (next.supported) setInfo(next);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy("");
    }
  }

  const currentLabel = info.configuredGib != null
    ? `${info.configuredGib} GB`
    : t("{g} GB (Windows 50% default)", { g: info.effectiveGib });
  const cardTone = info.status === "too_high" || info.commitTight ? "warn" : info.status === "optimal" ? "ok" : "";

  return (
    <div className={`wsl-card ${cardTone}`}>
      <div className="row between wrap gap">
        <span className="small mono">
          {t("WSL memory")}: <b>{currentLabel}</b> · {t("auto for {h} GB PC: {r} GB", { h: info.hostTotalGib, r: info.recommendedGib })}
          {info.swapGib != null && ` · swap ${info.swapGib} GB`}
          {info.swapDriveFreeGib != null && ` (${t("free {g} GB", { g: info.swapDriveFreeGib })})`}
        </span>
        <div className="row gap">
          {info.status !== "optimal" && (
            <button className="btn ghost sm" disabled={busy !== ""} onClick={() => void applyRecommended()}>
              {busy === "apply" ? t("Saving…") : t("Set {r} GB in .wslconfig", { r: info.recommendedGib })}
            </button>
          )}
          {appliedNote && (
            <button className="btn primary sm" disabled={disabled || busy !== ""} onClick={() => void restartWsl()}>
              {busy === "restart" ? t("Restarting WSL…") : t("Restart WSL")}
            </button>
          )}
        </div>
      </div>

      {info.status === "too_high" && (
        <p className="warn-text small" style={{ marginTop: 6 }}>
          {t("WSL limit ({c} GB) is higher than recommended ({r} GB) for {h} GB RAM. Together with 90% VRAM this can exhaust Windows commit and cause OOM or a black screen.", {
            c: info.effectiveGib,
            r: info.recommendedGib,
            h: info.hostTotalGib,
          })}
        </p>
      )}
      {(info.status === "default_unconfigured" || info.status === "too_low") && (
        <p className="muted small" style={{ marginTop: 6 }}>
          {t("WSL is limited to {c} GB. Recommended for this PC: {r} GB (Windows will page out idle apps when the engine starts).", {
            c: info.effectiveGib,
            r: info.recommendedGib,
          })}
        </p>
      )}
      {info.commitTight && (
        <p className="warn-text small" style={{ marginTop: 6 }}>
          {t("Windows commit limit ({l} GB) is tight for WSL + 90% VRAM (recommended at least {m} GB). Keep the Windows pagefile enabled.", {
            l: info.commitLimitGib,
            m: info.recommendedMinCommitGib,
          })}
        </p>
      )}

      <details className="advanced" style={{ marginTop: 8 }}>
        <summary>
          {t("Linux swap on fast SSD (.wslconfig)")}
          {info.swapFile ? ` · ${info.swapFile}` : ""}
        </summary>
        <p className="muted small" style={{ marginBottom: 8 }}>
          {t("Put swap.vhdx on your fastest NVMe SSD so Linux paging gets full SSD speed while Windows pagefile can stay on a secondary drive.")}
        </p>
        <div className="row gap wrap">
          <label className="field-inline">
            <span>{t("Swap (GB)")}</span>
            <input type="number" min={0} max={128} value={swapGb} onChange={e => setSwapGb(e.target.value)} style={{ width: 76 }} />
          </label>
          <label className="field-inline grow">
            <span>{t("Swap file")}</span>
            <input
              className="mono grow"
              style={{ width: "auto", minWidth: 180 }}
              placeholder="C:\WSL_AI\swap.vhdx"
              value={swapPath}
              onChange={e => setSwapPath(e.target.value)}
            />
          </label>
          <button className="btn ghost sm" type="button" disabled={busy !== ""} onClick={() => void pickSwapFolder()}>
            <IconFolder small /> {t("Choose folder")}
          </button>
          <button className="btn primary sm" type="button" disabled={busy !== ""} onClick={() => void applySwap()}>
            {busy === "swap" ? t("Saving…") : t("Save swap")}
          </button>
        </div>
      </details>

      {appliedNote && <p className="ok small" style={{ marginTop: 6 }}>{appliedNote}</p>}
      {restarted && (
        <p className="ok small" style={{ marginTop: 6 }}>
          {t("WSL restarted. The new memory limit will take effect on the next engine start.")}
        </p>
      )}
      {error && <p className="err small" style={{ marginTop: 6 }}>{error}</p>}
    </div>
  );
}
