import { invoke, convertFileSrc } from "@tauri-apps/api/core";
import { httpFetch, requestTimeout } from "./transport";
import { isNative } from "./native";
import type { DesktopOptions, Workflow } from "./options";
export interface MediaAsset { path: string; mime: string; bytes?: number; prompt?: string }
export const assetUrl = (asset: MediaAsset) => /^(blob:|data:|https?:)/.test(asset.path) ? asset.path : convertFileSrc(asset.path);
export function prepareWorkflow(workflow: Workflow, prompt: string, seed: number) {
  const graph = structuredClone(workflow.graph);
  if (!graph[workflow.promptNode]?.inputs || !(workflow.promptInput in graph[workflow.promptNode].inputs)) throw new Error("Select an existing positive prompt input in an API-format workflow.");
  graph[workflow.promptNode].inputs[workflow.promptInput] = prompt;
  if (workflow.seedNode && workflow.seedInput) {
    if (!(workflow.seedInput in (graph[workflow.seedNode]?.inputs || {}))) throw new Error("Seed input does not exist.");
    graph[workflow.seedNode].inputs[workflow.seedInput] = seed;
  }
  return graph;
}
const delay = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  const abort = () => { clearTimeout(timer); reject(new DOMException("Cancelled", "AbortError")); };
  const timer = setTimeout(() => { signal.removeEventListener("abort", abort); resolve(); }, ms);
  signal.addEventListener("abort", abort, { once: true }); if (signal.aborted) abort();
});
export async function generateMedia(kind: "image" | "video", prompt: string, options: DesktopOptions, externalSignal: AbortSignal, status: (text: string) => void): Promise<MediaAsset[]> {
  const workflow = kind === "image" ? options.imageWorkflow : options.videoWorkflow;
  if (!workflow) throw new Error("Import a ComfyUI API workflow and select its positive prompt input first.");
  const base = options.comfyUrl.replace(/\/+$/, ""); const auth: Record<string, string> = options.comfyKey ? { Authorization: `Bearer ${options.comfyKey}` } : {};
  const timeout = requestTimeout(externalSignal, options.requestTimeoutS); const signal = timeout.signal;
  let promptId = ""; let completed = false;
  const request = async (path: string, body?: any, requestSignal = signal) => {
    const response = await httpFetch(`${base}${path}`, { method: body ? "POST" : "GET", headers: { ...auth, ...(body ? { "Content-Type": "application/json" } : {}) }, body: body ? JSON.stringify(body) : undefined, signal: requestSignal });
    if (!response.ok) throw new Error(`ComfyUI HTTP ${response.status}`); return response.json();
  };
  try {
    const submitted = await request("/prompt", { prompt: prepareWorkflow(workflow, prompt, Math.floor(Math.random() * 2 ** 32)), client_id: crypto.randomUUID() });
    if (submitted.error || !submitted.prompt_id) throw new Error(JSON.stringify(submitted.error || submitted.node_errors || submitted));
    promptId = submitted.prompt_id;
    for (;;) {
      status(`ComfyUI: ${promptId}`);
      const history = (await request(`/history/${encodeURIComponent(promptId)}`))[promptId];
      if (history?.status?.status_str === "error") throw new Error(JSON.stringify(history.status.messages));
      if (history?.status?.completed || history?.outputs && history.status?.status_str === "success") {
        const assets: MediaAsset[] = [];
        for (const output of Object.values(history.outputs || {}) as any[]) for (const file of [...(output.images || []), ...(output.gifs || []), ...(output.videos || []), ...(output.audio || [])]) {
          const query = new URLSearchParams({ filename: file.filename, subfolder: file.subfolder || "", type: file.type || "output" });
          const url = `${base}/view?${query}`;
          if (isNative()) {
            const id = crypto.randomUUID(); const abort = () => { void invoke("cancel_download", { id }).catch(() => {}); };
            signal.addEventListener("abort", abort, { once: true });
            try { if (signal.aborted) throw signal.reason; assets.push({ ...await invoke<MediaAsset>("download_asset", { url, headers: auth, id }), prompt }); }
            finally { signal.removeEventListener("abort", abort); }
          }
          else { const response = await httpFetch(url, { headers: auth, signal }); if (!response.ok) throw new Error(`Media HTTP ${response.status}`); const blob = await response.blob(); assets.push({ path: URL.createObjectURL(blob), mime: blob.type, bytes: blob.size, prompt }); }
        }
        if (!assets.length) throw new Error("Workflow completed without a supported image/video/audio output.");
        completed = true; return assets;
      }
      await delay(800, signal);
    }
  } finally {
    timeout.dispose();
    if (promptId && !completed) { const cancellation = new AbortController(); const timer = setTimeout(() => cancellation.abort(), 3000);
      try { await request("/queue", { delete: [promptId] }, cancellation.signal); } catch { /* Does not interrupt another user's running ComfyUI job. */ } finally { clearTimeout(timer); }
    }
  }
}
export async function transcribe(blob: Blob, options: DesktopOptions, signal: AbortSignal) {
  if (!options.speechUrl) throw new Error("Configure a transcription endpoint first.");
  const form = new FormData(); form.append("file", blob, blob.type.includes("ogg") ? "recording.ogg" : "recording.webm"); form.append("model", options.speechModel);
  const response = await httpFetch(options.speechUrl, { method: "POST", headers: options.speechKey ? { Authorization: `Bearer ${options.speechKey}` } : {}, body: form, signal });
  if (!response.ok) throw new Error(`Transcription HTTP ${response.status}`); return String((await response.json()).text || "");
}
let spoken: HTMLAudioElement | undefined;
let spokenUrl = ""; let speechRequest: AbortController | undefined;
export function stopSpeaking() { speechRequest?.abort(); speechRequest = undefined; if ("speechSynthesis" in globalThis) speechSynthesis.cancel(); spoken?.pause(); spoken = undefined; if (spokenUrl) URL.revokeObjectURL(spokenUrl); spokenUrl = ""; }
export async function speak(text: string, options: DesktopOptions) {
  stopSpeaking();
  if (options.ttsUrl) {
    const controller = new AbortController(); speechRequest = controller; const timeout = requestTimeout(controller.signal, options.requestTimeoutS);
    try {
      const response = await httpFetch(options.ttsUrl, { method: "POST", headers: { "Content-Type": "application/json", ...(options.ttsKey ? { Authorization: `Bearer ${options.ttsKey}` } : {}) }, body: JSON.stringify({ model: options.ttsModel, voice: options.ttsVoice, input: text }), signal: timeout.signal });
      if (!response.ok) throw new Error(`Speech HTTP ${response.status}`);
      const blob = await response.blob(); if (timeout.signal.aborted) throw timeout.signal.reason;
      const url = URL.createObjectURL(blob); spokenUrl = url; const audio = new Audio(url); spoken = audio;
      audio.onended = () => { URL.revokeObjectURL(url); if (spoken === audio) { spoken = undefined; spokenUrl = ""; } }; await audio.play();
    } catch (error) { if (!controller.signal.aborted) throw error; }
    finally { timeout.dispose(); if (speechRequest === controller) speechRequest = undefined; }
  } else {
    if (!("speechSynthesis" in window)) throw new Error("Speech synthesis is unavailable; configure a speech endpoint.");
    const utterance = new SpeechSynthesisUtterance(text); utterance.voice = speechSynthesis.getVoices().find(v => v.voiceURI === options.browserVoice) || null; speechSynthesis.speak(utterance);
  }
}
