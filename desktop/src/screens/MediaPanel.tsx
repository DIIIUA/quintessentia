import { useRef, useState } from "react";
import { useOptions } from "../options";
import { assetUrl, generateMedia, MediaAsset } from "../media";
import { useT } from "../i18n";
export function MediaPanel() {
  const t = useT(); const [options] = useOptions(); const [prompt, setPrompt] = useState(""); const [kind, setKind] = useState<"image" | "video">("image");
  const [assets, setAssets] = useState<MediaAsset[]>([]); const [status, setStatus] = useState(""); const [busy, setBusy] = useState(false); const abort = useRef<AbortController | undefined>(undefined);
  return <section className="card"><h2>{t("Images and video")}</h2><p className="muted">{t("Uses your configured ComfyUI workflow. Only the selected positive prompt and seed inputs are changed.")}</p>
    <textarea aria-label={t("Media prompt")} value={prompt} onChange={e => setPrompt(e.target.value)} rows={3} />
    <div className="row wrap"><select value={kind} onChange={e => setKind(e.target.value as any)}><option value="image">{t("Image")}</option><option value="video">{t("Video")}</option></select>
      <button className="btn primary" disabled={busy || !prompt.trim()} onClick={async () => { const c = new AbortController(); abort.current = c; setBusy(true); setStatus(""); try { setAssets(await generateMedia(kind, prompt, options, c.signal, setStatus)); setStatus(t("Completed")); } catch (e: any) { setStatus(String(e.message || e)); } finally { setBusy(false); } }}>{t("Generate")}</button>
      {busy && <button className="btn danger" onClick={() => abort.current?.abort()}>{t("Stop")}</button>}</div>
    {status && <p role="status" className="small muted">{status}</p>}
    {assets.length > 0 && <div className="media-gallery">{assets.map(asset => <figure key={asset.path}>{asset.mime.startsWith("video/") ? <video src={assetUrl(asset)} controls /> : asset.mime.startsWith("audio/") ? <audio src={assetUrl(asset)} controls /> : <img src={assetUrl(asset)} alt={asset.prompt || ""} />}<figcaption>{asset.path}</figcaption><a href={assetUrl(asset)} download>{t("Save")}</a></figure>)}</div>}
  </section>;
}
