import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { exportMarkdown, isNative } from "../native";
import { toast } from "../toast";
import { UserAttentionType, getCurrentWindow } from "@tauri-apps/api/window";
import { Markdown } from "../markdown";
import { ChatMessage, compactSession, resetSession, stopGeneration, streamChat, switchQ1 } from "../api";
import { EngineState } from "../useEngine";
import { IconClip, IconMenu, IconMic, IconSend, IconStop, IconVolumeOff } from "../icons";
import { useT } from "../i18n";
import { GpuState } from "../useGpu";
import { LiveRun, LiveStats, idleRun } from "./LiveStats";

import { Attachment, ChatMeta, SUMMARY_ACK, SUMMARY_USER, Turn, Variant, loadChat, saveChat, uid, withAttachments } from "../chats";
import { Piece } from "../harmony";
import { AnswerSplitter, splitThinkTags } from "../thinkTags";
import { invoke } from "@tauri-apps/api/core";
import { useOptions } from "../options";
import { AgentRun, createRun, runAgentTurn, runContext } from "../agent";
import { askApproval, executeNative } from "../agentHost";
import { AgentPanel, ApprovalDialog, PendingApproval } from "./AgentPanel";
import { mcpTools } from "../mcp";
import { isPermissionGranted, requestPermission, sendNotification } from "@tauri-apps/plugin-notification";
import { speak, stopSpeaking, transcribe } from "../media";
import { EngineConfig } from "../config";
import { useLocalModels } from "../useLocalModels";
import { restartEngine } from "../engineActions";

/** What the model is asked to write when the chat is compacted (translated to the UI language). */
export const COMPACT_PROMPT =
  "Summarize our conversation so far for your own future reference. Keep every decision, fact, number, name, file, piece of code and open question; drop small talk. Write it as a compact list in the language of the conversation. Output only the summary.";

/** A queued entry is "text" or "text\0[attachments JSON]". */
function splitQueued(q: string): [string, Attachment[] | undefined] {
  const i = q.indexOf("\u0000");
  if (i < 0) return [q, undefined];
  try {
    return [q.slice(0, i), JSON.parse(q.slice(i + 1))];
  } catch {
    return [q.slice(0, i), undefined];
  }
}

/** The chat as a Markdown document (current answer variants, summaries, no hidden reasoning). */
function chatToMarkdown(title: string, turns: Turn[], t: (s: string) => string): string {
  const out = [`# ${title || t("New chat")}`, ""];
  for (const x of turns) {
    if (x.summary) out.push(`> **${t("Summary")}:**`, ...x.text.split("\n").map((l) => `> ${l}`), "");
    else if (x.role === "user") out.push(`**${t("You")}:**`, "", x.text, "");
    else {
      const v = variantOf(x);
      out.push(`**${v.model || t("Assistant")}:**`, "", v.text, "");
    }
  }
  return out.join("\n");
}

const variantOf = (t: Turn): Variant => {
  const v = t.variants?.[t.cur ?? 0] ?? { text: t.text, thinking: "" };
  // Chats saved from engines before 2.4.5 may hold SmolLM3's `<think>` block inside the answer.
  if (v.thinking || !v.text.trimStart().startsWith("<think>")) return v;
  const { thinking, answer } = splitThinkTags(v.text);
  return { ...v, thinking, text: answer };
};

export function Chat({
  engine,
  gpu,
  listOpen,
  onToggleList,
  onBusy,
  gpuRefresh,
  onCycleGpuRefresh,
  meta,
  globalInstructions,
  onTurns,
  onOpenInstructions,
  onOpenServer,
  sidebar,
  cfg,
  onCfg,
  catalogActive = true,
}: {
  engine: EngineState;
  gpu: GpuState;
  listOpen: boolean;
  onToggleList: () => void;
  onBusy: (busy: boolean) => void;
  gpuRefresh: number;
  onCycleGpuRefresh: () => void;
  /** The open chat. */
  meta: ChatMeta;
  globalInstructions: string;
  /** Called after messages change (for the title and the "updated" time in the list). */
  onTurns: (chatId: string, turns: Turn[]) => void;
  onOpenInstructions: () => void;
  onOpenServer?: () => void;
  /** Chat list, drawn by the parent. */
  sidebar: React.ReactNode;
  cfg: EngineConfig;
  onCfg: (cfg: EngineConfig) => void;
  catalogActive?: boolean;
}) {
  const t = useT();
  const [options, setOptions] = useOptions();
  const [approval, setApproval] = useState<PendingApproval | null>(null);
  const activeAgent = useRef<string | null>(null);
  const [chatQuery, setChatQuery] = useState("");
  const [requestStarted, setRequestStarted] = useState(0);
  const library = useLocalModels(cfg, catalogActive);
  const [modelPicker, setModelPicker] = useState(false);
  const [changingModel, setChangingModel] = useState(false);
  const [switchingK, setSwitchingK] = useState(false);
  const [voiceBusy, setVoiceBusy] = useState(false);
  const recorder = useRef<MediaRecorder | null>(null);
  const [recording, setRecording] = useState(false);
  async function dictate() {
    if (recording) { recorder.current?.stop(); return; }
    try {
      if (!options.speechUrl) throw new Error(t("Configure a transcription endpoint in Workbench."));
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true }); const chunks: BlobPart[] = [];
      const mic = new MediaRecorder(stream); recorder.current = mic;
      mic.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      mic.onstop = async () => { stream.getTracks().forEach(track => track.stop()); setRecording(false); setVoiceBusy(true);
        try { const text = await transcribe(new Blob(chunks, { type: mic.mimeType }), options, AbortSignal.timeout(120000)); setInput(previous => previous + (previous ? " " : "") + text); }
        catch (error: any) { setAttachNote(String(error.message || error)); } finally { setVoiceBusy(false); }
      }; mic.start(); setRecording(true);
    } catch (error: any) { setAttachNote(String(error.message || error)); }
  }
  const [live, setLive] = useState<LiveRun>(idleRun);
  // Counted on every stream delta without re-rendering; shown 4 times a second.
  // Stream chunks are not tokens: with MTP one chunk carries several tokens. Live counts are
  // estimated from characters, using the characters-per-token ratio learned from the engine's
  // exact count on the previous answers of this model; the final count is the engine's own.
  const meter = useRef<{
    run: LiveRun;
    stamps: { t: number; n: number }[];
    chars: number;
    exact?: number;
    /** Running count sent by the engine with each chunk (newer engines); exact, no estimate needed. */
    liveExact?: number;
    liveSeen?: number;
  }>({
    run: idleRun,
    stamps: [],
    chars: 0,
  });
  const [turns, setTurns] = useState<Turn[]>([]);
  const turnsRef = useRef(turns); turnsRef.current = turns;
  const [input, setInput] = useState("");
  const [loadedId, setLoadedId] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  // Latest versions of actions for the window-level key handler (it is installed once).
  const jumpRef = useRef<(d: -1 | 1) => void>(() => {});
  const busyRef = useRef(false);
  const stopRef = useRef<() => void>(() => {});
  const exportRef = useRef<() => void>(() => {});

  // Keyboard: works only while the chat is on screen.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!scroller.current || scroller.current.offsetParent === null) return;
      const ctrl = e.ctrlKey || e.metaKey;
      if (e.altKey && e.key === "ArrowUp") {
        e.preventDefault();
        jumpRef.current(-1);
      } else if (e.altKey && e.key === "ArrowDown") {
        e.preventDefault();
        jumpRef.current(1);
      } else if (e.key === "Escape" && busyRef.current) {
        stopRef.current();
      } else if (ctrl && e.key.toLowerCase() === "l") {
        e.preventDefault();
        composerRef.current?.focus();
      } else if (ctrl && e.shiftKey && e.key.toLowerCase() === "e") {
        e.preventDefault();
        exportRef.current();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  useEffect(() => {
    if (!menuOpen && !modelPicker) return;
    const onDown = (e: MouseEvent) => {
      if (menuOpen && menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (menuOpen) setMenuOpen(false);
        if (modelPicker) setModelPicker(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [menuOpen, modelPicker]);
  const [statusSlot, setStatusSlot] = useState<HTMLElement | null>(null);
  useEffect(() => setStatusSlot(document.getElementById("statusbar-live")), []);
  const savedTurns = useRef("");
  const [busy, setBusy] = useState(false);
  const [maxTokens, setMaxTokens] = useState<number>(() => {
    try {
      const raw = localStorage.getItem("q.chat.maxTokens");
      if (raw != null) {
        const n = Number(raw);
        if (Number.isFinite(n) && n >= 0) return Math.min(32768, Math.floor(n));
      }
    } catch {
      /* ignore */
    }
    return 0;
  });
  const updateMaxTokens = (raw: number) => {
    const next = !Number.isFinite(raw) || raw <= 0 ? 0 : Math.min(32768, Math.max(16, Math.floor(raw)));
    setMaxTokens(next);
    try {
      localStorage.setItem("q.chat.maxTokens", String(next));
    } catch {
      /* ignore */
    }
  };
  const [atBottom, setAtBottom] = useState(true);
  const [copied, setCopied] = useState<string | null>(null);
  const ctrl = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const pinId = useRef<string | null>(null); // message to pin at the top after sending
  const online = engine.status === "online";
  const model = engine.info?.model_id;

  const latestChatRef = useRef<{ id: string; loaded: boolean; turns: Turn[]; draft: string; busy: boolean }>({
    id: "",
    loaded: false,
    turns: [],
    draft: "",
    busy: false,
  });
  latestChatRef.current = { id: meta.id, loaded: loadedId === meta.id, turns, draft: input, busy };
  const dirtyDraftRef = useRef(false);
  const savedSnapshotRef = useRef("");

  // Open a chat: load its file (messages + its own draft).
  useEffect(() => {
    let alive = true;
    dirtyDraftRef.current = false;
    setLoadedId(null);
    loadChat(meta.id).then((c) => {
      if (!alive) return;
      const loadedTurns = c.turns || [];
      const loadedDraft = c.draft || "";
      savedTurns.current = JSON.stringify(loadedTurns);
      savedSnapshotRef.current = JSON.stringify({ turns: loadedTurns, draft: loadedDraft });
      dirtyDraftRef.current = false;
      setTurns(loadedTurns);
      setInput(loadedDraft);
      setLoadedId(meta.id);
      requestAnimationFrame(() => {
        const box = scroller.current;
        if (box) box.scrollTop = box.scrollHeight; // open on the last message
      });
    });
    return () => {
      alive = false;
      const snap = latestChatRef.current;
      if (dirtyDraftRef.current && snap.loaded && snap.id === meta.id && !snap.busy) {
        dirtyDraftRef.current = false;
        saveChat({ id: snap.id, turns: snap.turns, draft: snap.draft }).catch(() => {});
      }
    };
  }, [meta.id]);

  // Data is never lost: messages and the draft are saved shortly after every real change
  // (browsing chats without editing never writes to disk; rapid chat switches flush in cleanup above).
  useEffect(() => {
    if (loadedId !== meta.id || busy) return;
    const snapNow = JSON.stringify({ turns, draft: input });
    if (snapNow === savedSnapshotRef.current) {
      dirtyDraftRef.current = false;
      return;
    }
    dirtyDraftRef.current = true;
    const id = window.setTimeout(() => {
      dirtyDraftRef.current = false;
      savedSnapshotRef.current = snapNow;
      saveChat({ id: meta.id, turns, draft: input }).catch(() => {});
      // Only real changes of messages touch the list (opening a chat must not move it up).
      const now = JSON.stringify(turns);
      if (now !== savedTurns.current) {
        savedTurns.current = now;
        onTurns(meta.id, turns);
      }
    }, 300);
    return () => window.clearTimeout(id);
  }, [turns, input, busy, loadedId, meta.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Reading wins over streaming: pin the new question to the top once, then follow
  // the stream only while the reader is already at the bottom.
  useLayoutEffect(() => {
    const box = scroller.current;
    if (!box) return;
    if (pinId.current) {
      const el = box.querySelector<HTMLElement>(`[data-id="${pinId.current}"]`);
      if (el) box.scrollTop = el.offsetTop - 12;
      pinId.current = null;
      return;
    }
    if (atBottom) box.scrollTop = box.scrollHeight;
  }, [turns]); // eslint-disable-line react-hooks/exhaustive-deps

  const onScroll = () => {
    const box = scroller.current;
    if (box) setAtBottom(box.scrollHeight - box.scrollTop - box.clientHeight < 48);
  };

  const patchVariant = (id: string, fn: (v: Variant) => Variant) => {
    const next = turnsRef.current.map((x) => {
        if (x.id !== id || !x.variants) return x;
        const cur = x.cur ?? 0;
        const variants = x.variants.map((v, i) => (i === cur ? fn(v) : v));
        return { ...x, variants, text: variants[cur].text };
      });
    turnsRef.current = next; setTurns(next);
  };

  const historyUpTo = (ts: Turn[], endExclusive: number): ChatMessage[] =>
    ts
      .slice(0, endExclusive)
      .filter((x) => !x.excluded && !x.compactedBy && !(x.role === "assistant" && variantOf(x).error))
      .flatMap((x): ChatMessage[] =>
        x.summary
          ? // Exactly what the engine stored on /api/compact, so its saved prefix still matches.
            [
              { role: "user", content: SUMMARY_USER(x.text) },
              { role: "assistant", content: SUMMARY_ACK },
            ]
          : x.role === "assistant" ? [...(variantOf(x).toolMessages || []), { role: "assistant", content: variantOf(x).text }]
            : [{ role: x.role, content: withAttachments(x.text, x.attachments) }],
      );

  /** Instructions go first as one system message: global ones, then this chat's own. */
  const withInstructions = (msgs: ChatMessage[]): ChatMessage[] => {
    const sys = [globalInstructions, meta.instructions].map((s) => (s || "").trim()).filter(Boolean).join("\n\n");
    return sys ? [{ role: "system", content: sys }, ...msgs] : msgs;
  };

  const ratioKey = `q.cpt.${model || "?"}`;
  const charsPerToken = () => {
    try {
      const v = Number(localStorage.getItem(ratioKey));
      return v > 0.5 && v < 20 ? v : 3.2; // first answer of a model: a typical mixed-text guess
    } catch {
      return 3.2;
    }
  };

  const tickToken = (phase: "thinking" | "answer", chunk: string) => {
    const m = meter.current;
    const now = Date.now();
    const exact = m.liveExact != null;
    // Exact when the engine reports its running count; otherwise estimated from characters.
    const n = exact ? Math.max(0, m.liveExact! - (m.liveSeen ?? 0)) : chunk.length / charsPerToken();
    if (exact) m.liveSeen = m.liveExact;
    m.chars += chunk.length;
    m.stamps.push({ t: now, n });
    while (m.stamps.length && now - m.stamps[0].t > 2000) m.stamps.shift();
    const span = m.stamps.length > 1 ? (now - m.stamps[0].t) / 1000 : 0;
    // Tokens that arrived after the first stamp of the window, over the window's length.
    const inWindow = m.stamps.slice(1).reduce((s, x) => s + x.n, 0);
    const tokS = span > 0.2 ? inWindow / span : m.run.tokS;
    m.run = {
      ...m.run,
      phase,
      tokS,
      tokens: exact ? m.liveExact! : m.run.tokens + n,
      estimated: !exact,
      firstTokenAt: m.run.firstTokenAt ?? now,
    };
    // Updating per chunk is free: React batches it with the text update of the same chunk.
    setLive(m.run);
  };

  /** Answer ready while the window is in the background: blink the taskbar button and mark the title. */
  const notifyDone = () => {
    if (options.notifications && isNative()) void (async () => {
      if (await isPermissionGranted() || await requestPermission() === "granted") sendNotification({ title: "Quintessentia", body: t("Answer completed") });
    })().catch(() => {});
    if (options.autoSpeak) { const text = variantOf([...turnsRef.current].reverse().find(turn => turn.role === "assistant") || { id: "", role: "assistant", text: "" }).text; if (text) void speak(text, options).catch(error => setAttachNote(String(error))); }
    if (!isNative() || document.hasFocus()) return;
    const w = getCurrentWindow();
    w.requestUserAttention(UserAttentionType.Informational).catch(() => {});
    w.setTitle(`● Quintessentia — ${meta.title || t("New chat")}`).catch(() => {});
    const restore = () => {
      w.setTitle("Quintessentia").catch(() => {});
      window.removeEventListener("focus", restore);
    };
    window.addEventListener("focus", restore);
  };

  const finishRun = (phase: LiveRun["phase"]) => {
    if (phase === "done") notifyDone();
    const m = meter.current;
    if (m.exact && m.exact > 0) {
      // Learn this model's characters-per-token from the engine's exact count.
      if (m.exact >= 20 && m.chars > 0) {
        try {
          localStorage.setItem(ratioKey, String(m.chars / m.exact));
        } catch {
          /* ignore */
        }
      }
      m.run = { ...m.run, tokens: m.exact, estimated: false };
    }
    m.run = { ...m.run, phase, endedAt: Date.now() };
    setLive(m.run);
  };

  // Counters move on every token (see tickToken). This timer only adds a point to the speed graph,
  // advances the clock while the prompt is read (no tokens yet) and notices a stall.
  useEffect(() => {
    onBusy(busy);
    if (!busy) return;
    const id = window.setInterval(() => {
      const m = meter.current;
      const now = Date.now();
      const last = m.stamps.length ? m.stamps[m.stamps.length - 1].t : 0;
      // No token for 2 s: the speed is honestly zero, not the last value.
      const tokS = last && now - last > 2000 ? 0 : m.run.tokS;
      m.run = { ...m.run, tokS, rateHistory: m.run.firstTokenAt ? [...m.run.rateHistory, tokS].slice(-120) : m.run.rateHistory };
      setLive(m.run);
    }, 250);
    return () => window.clearInterval(id);
  }, [busy]); // eslint-disable-line react-hooks/exhaustive-deps

  async function run(assistantId: string, history: ChatMessage[], resume?: AgentRun) {
    meter.current = { run: { ...idleRun, phase: "prefill", startedAt: Date.now() }, stamps: [], chars: 0 };
    setLive(meter.current.run);
    setBusy(true);
    const c = new AbortController();
    ctrl.current = c;
    // A model-opened `<think>` block and GPT-OSS (Harmony) put reasoning into the answer text; route it where it belongs.
    const harmony = new AnswerSplitter();
    const route = (pieces: Piece[]) => {
      for (const p of pieces) {
        if (p.kind === "thinking") {
          tickToken("thinking", p.text);
          patchVariant(assistantId, (v) => ({ ...v, thinking: v.thinking + p.text }));
        } else {
          tickToken("answer", p.text);
          patchVariant(assistantId, (v) => ({ ...v, text: v.text + p.text }));
        }
      }
    };
    try {
      const handlers = {
          onRequestStart: () => setRequestStarted(Date.now()),
          onRequestEnd: () => setRequestStarted(0),
          onThinking: (s: string) => route([{ kind: "thinking", text: s }]),
          onAnswer: (s: string) => route(harmony.feed(s)),
          onLive: (tokens: number) => {
            meter.current.liveExact = tokens;
          },
          onMetrics: (m: Record<string, any>) => {
            route(harmony.flush());
            const exact = Number(m.generated_tokens);
            if (Number.isFinite(exact)) meter.current.exact = exact;
            patchVariant(assistantId, (v) => ({ ...v, metrics: m }));
          },
        };
      const hasImages = history.some(message => Array.isArray(message.content) && message.content.some(p => p.type === "image_url"));
      if (hasImages && !options.visionUrl.trim()) throw new Error(t("Configure a vision provider in Workbench before sending images."));
      const completion = {
        ...(maxTokens > 0 ? { maxTokens } : {}),
        enableThinking: cfg.thinking,
        timeoutS: options.requestTimeoutS,
        ...(hasImages ? { endpoint: options.visionUrl, apiKey: options.visionKey, model: options.visionModel } : {}),
      };
      if (options.agentEnabled || resume) {
        if (!isNative()) throw new Error(t("Agent tools require the desktop application."));
        const root = await invoke<{ path: string }>("workspace_info", { path: resume?.workspace || options.workspace });
        const state = resume ? structuredClone(resume) : createRun(withInstructions(history), { ...options, workspace: root.path });
        // Current visible history wins over stale saved context after edits or deletion.
        if (resume) { state.messages = [...withInstructions(history), ...state.messages.slice(state.initialMessageCount)]; state.initialMessageCount = withInstructions(history).length; state.goal = options.goal || String([...history].reverse().find(message => message.role === "user")?.content || state.goal); }
        activeAgent.current = state.id; await invoke("agent_begin", { runId: state.id });
        const { definitions, bindings } = mcpTools();
        const result = await runAgentTurn(state, options, completion, handlers, {
          definitions,
          approve: (call, args, signal) => askApproval(bindings.has(call.function.name) ? `MCP ${bindings.get(call.function.name)!.server_id}/${bindings.get(call.function.name)!.name}` : call.function.name, args, root.path, signal, setApproval),
          execute: (call, args, signal) => executeNative(state.id, root.path, call, args, signal, bindings),
          checkpoint: async checkpoint => {
            const snapshot = structuredClone(checkpoint);
            const next = turnsRef.current.map(turn => turn.id !== assistantId ? turn : { ...turn, variants: turn.variants?.map((variant, i) => i !== (turn.cur ?? 0) ? variant : { ...variant, agent: snapshot, toolMessages: runContext(snapshot) }) });
            turnsRef.current = next; setTurns(next); await saveChat({ id: meta.id, turns: next, draft: input });
          },
          onAnswerReset: () => patchVariant(assistantId, v => ({ ...v, text: "", thinking: "" })),
        }, c.signal);
        if (result.status !== "done") { finishRun("stopped"); return; }
      } else {
        const res = await streamChat(withInstructions(history), completion, handlers, c.signal);
        if (res.finishReason) patchVariant(assistantId, (v) => ({ ...v, finishReason: res.finishReason }));
      }
      route(harmony.flush());
      finishRun("done");
    } catch (e: any) {
      if (e?.name === "AbortError") {
        if (!sendNowStopping.current) setQueuePaused(true);
        patchVariant(assistantId, (v) => ({ ...v, stopped: true }));
        finishRun("stopped");
      } else {
        setQueuePaused(true);
        patchVariant(assistantId, (v) => ({ ...v, error: String(e?.message || e) }));
        finishRun("error");
      }
    } finally {
      setBusy(false);
      ctrl.current = null;
      activeAgent.current = null; setApproval(null);
    }
  }

  // Messages typed while the model answers wait here and go out one by one.
  const [queue, setQueue] = useState<string[]>([]);
  const [queuePaused, setQueuePaused] = useState(false);
  const sendNowStopping = useRef(false);

  // ---------- attachments (text files) ----------
  const [pending, setPending] = useState<Attachment[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [attachNote, setAttachNote] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const MAX_FILE = 1024 * 1024;
  const BIG_PASTE = 4000;

  async function addFiles(files: FileList | File[]) {
    const added: Attachment[] = [];
    const skipped: string[] = [];
    for (const f of Array.from(files)) {
      if (f.type.startsWith("image/") && f.size <= 8 * MAX_FILE && ["image/png", "image/jpeg", "image/webp", "image/gif"].includes(f.type)) {
        const dataUrl = await new Promise<string>((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(String(reader.result)); reader.onerror = reject; reader.readAsDataURL(f); });
        added.push({ name: f.name, text: "", mime: f.type, dataUrl }); continue;
      }
      if (f.size > MAX_FILE || /^(image|video|audio)\//.test(f.type)) {
        skipped.push(f.name);
        continue;
      }
      const text = await f.text().catch(() => "");
      if (!text || text.includes("\u0000")) {
        skipped.push(f.name); // binary
        continue;
      }
      added.push({ name: f.name, text });
    }
    if (added.length) setPending((p) => [...p, ...added]);
    setAttachNote(skipped.length ? t("Not attached (text up to 1 MB, images up to 8 MB): {f}", { f: skipped.join(", ") }) : "");
  }

  const onPaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    if (e.clipboardData.files.length) { e.preventDefault(); void addFiles(e.clipboardData.files); return; }
    const text = e.clipboardData.getData("text/plain");
    if (text.length > BIG_PASTE) {
      // A huge paste would make the input box crawl: it becomes an attachment instead.
      e.preventDefault();
      setPending((p) => [...p, { name: `pasted-${p.length + 1}.txt`, text }]);
      setAttachNote(t("A long paste was attached as a file ({n} characters).", { n: text.length }));
    }
  };

  async function sendText(text: string, attachments?: Attachment[]) {
    const base = turnsRef.current;
    const user: Turn = { id: uid(), role: "user", text, ...(attachments?.length ? { attachments } : {}) };
    const asst: Turn = { id: uid(), role: "assistant", text: "", variants: [{ text: "", thinking: "", model }], cur: 0 };
    const next = [...base, user, asst];
    pinId.current = user.id;
    setTurns(next);
    await run(asst.id, historyUpTo(next, next.length - 1));
  }

  async function send() {
    const text = input.trim();
    if ((!text && !pending.length) || !online) return;
    setInput("");
    const atts = pending;
    setPending([]);
    setAttachNote("");
    if (busy) {
      // Queued messages carry their files along.
      setQueue((q) => [...q, text + (atts.length ? `\u0000${JSON.stringify(atts)}` : "")]);
      return;
    }
    setQueuePaused(false);
    await sendText(text, atts);
  }

  // When an answer ends cleanly, the next queued message goes out by itself (paused on manual Stop or error).
  useEffect(() => {
    if (!queue.length) {
      if (queuePaused) setQueuePaused(false);
      return;
    }
    if (busy || queuePaused || !online || compacting != null) return;
    const [first, ...rest] = queue;
    setQueue(rest);
    const [text, atts] = splitQueued(first);
    sendText(text, atts);
  }, [busy, queue, online, queuePaused]); // eslint-disable-line react-hooks/exhaustive-deps

  /** "Now": stop the current answer and send this queued message right away. */
  async function sendNow(index: number) {
    const text = queue[index];
    setQueuePaused(false);
    setQueue((q) => [text, ...q.filter((_, i) => i !== index)]);
    if (busy) {
      sendNowStopping.current = true;
      try {
        await stop();
      } finally {
        sendNowStopping.current = false;
      }
    }
  }

  async function regenerate(index: number) {
    if (busy || !online) return;
    const target = turns[index];
    if (!target || target.role !== "assistant") return;
    const variants = [...(target.variants || []), { text: "", thinking: "", model }];
    const next = turns.map((x, i) => (i === index ? { ...x, variants, cur: variants.length - 1, text: "" } : x));
    setTurns(next);
    await run(target.id, historyUpTo(next, index));
  }

  const switchVariant = (index: number, dir: -1 | 1) =>
    setTurns((ts) =>
      ts.map((x, i) => {
        if (i !== index || !x.variants) return x;
        const cur = Math.min(x.variants.length - 1, Math.max(0, (x.cur ?? 0) + dir));
        return { ...x, cur, text: x.variants[cur].text };
      }),
    );

  const toggleContext = (id: string) => setTurns((ts) => ts.map((x) => (x.id === id ? { ...x, excluded: !x.excluded } : x)));

  // ---------- editing in place ----------
  const [editing, setEditing] = useState<{ id: string; text: string } | null>(null);
  const lastUserIndex = turns.map((x) => x.role === "user" && !x.summary).lastIndexOf(true);

  async function saveEdit(index: number, regen: boolean) {
    if (!editing) return;
    const text = editing.text.trim();
    setEditing(null);
    if (!text) return;
    const target = turns[index];
    let next: Turn[];
    if (target.role === "assistant") {
      next = turns.map((x, i) => {
        if (i !== index || !x.variants) return x;
        const cur = x.cur ?? 0;
        const variants = x.variants.map((v, k) => (k === cur ? { ...v, text, edited: true } : v));
        return { ...x, variants, text };
      });
    } else {
      next = turns.map((x, i) => (i === index ? { ...x, text, edited: true } : x));
    }
    setTurns(next);
    // The last question was changed: answer it again as a new variant (the old answer stays).
    if (regen && target.role === "user") {
      const ai = next.findIndex((x, i) => i > index && x.role === "assistant");
      if (ai >= 0) {
        const t2 = next[ai];
        const variants = [...(t2.variants || []), { text: "", thinking: "", model }];
        const withVariant = next.map((x, i) => (i === ai ? { ...x, variants, cur: variants.length - 1, text: "" } : x));
        setTurns(withVariant);
        await run(t2.id, historyUpTo(withVariant, ai));
      } else {
        const asst: Turn = { id: uid(), role: "assistant", text: "", variants: [{ text: "", thinking: "", model }], cur: 0 };
        const withAsst = [...next, asst];
        setTurns(withAsst);
        await run(asst.id, historyUpTo(withAsst, withAsst.length - 1));
      }
    }
  }

  // ---------- jump between messages ----------
  const jump = (dir: -1 | 1) => {
    const box = scroller.current;
    if (!box) return;
    const items = [...box.querySelectorAll<HTMLElement>("[data-id]")];
    const top = box.scrollTop + 4;
    const target =
      dir > 0 ? items.find((el) => el.offsetTop - 12 > top) : [...items].reverse().find((el) => el.offsetTop - 12 < top - 8);
    if (target) box.scrollTo({ top: target.offsetTop - 12, behavior: "smooth" });
  };

  // ---------- compaction ----------
  // 1) The same model writes the summary from the history + one request: the history is a prefix the
  //    engine already holds, so its KV is reused and only the request itself is prefilled.
  // 2) /api/compact archives the epoch and keeps [system] + this summary; the app then sends exactly
  //    that pair first, so the next request starts with the tokens the engine stored.
  // 3) Nothing is deleted: folded messages stay in the chat and can be brought back.
  const KEEP_PAIRS = 2;
  const [compacting, setCompacting] = useState<string | null>(null);
  const [showFolded, setShowFolded] = useState<string | null>(null);
  useEffect(() => {
    const jumpToHit = () => {
      const id = localStorage.getItem(`q.jump.${meta.id}`); if (!id || loadedId !== meta.id) return;
      setChatQuery(""); setAtBottom(false);
      const turn = turnsRef.current.find(item => item.id === id); if (turn?.compactedBy) setShowFolded(turn.compactedBy);
      requestAnimationFrame(() => requestAnimationFrame(() => {
        const el = [...(scroller.current?.querySelectorAll<HTMLElement>("[data-id]") || [])].find(item => item.dataset.id === id);
        if (el) { el.scrollIntoView({ block: "center", behavior: "smooth" }); el.animate([{ background: "var(--accent-soft)" }, { background: "transparent" }], { duration: 2000 }); localStorage.removeItem(`q.jump.${meta.id}`); }
      }));
    };
    jumpToHit(); window.addEventListener("q.jump", jumpToHit); return () => window.removeEventListener("q.jump", jumpToHit);
  }, [meta.id, loadedId]);
  const activeCount = turns.filter((x) => !x.compactedBy && !x.summary).length;

  async function compactChat() {
    if (busy || !online || compacting != null) return;
    // Keep the last KEEP_PAIRS user→assistant exchanges as they are; fold everything before them.
    const live = turns.map((x, i) => ({ x, i })).filter(({ x }) => !x.compactedBy);
    let kept = 0;
    let cut = live.length;
    for (let k = live.length - 1; k >= 0 && kept < KEEP_PAIRS; k--) {
      if (live[k].x.role === "user" && !live[k].x.summary) {
        kept++;
        cut = k;
      }
    }
    const foldIdx = live.slice(0, cut).map(({ i }) => i);
    if (foldIdx.length < 2) return;
    setCompacting("");
    setBusy(true);
    const c = new AbortController();
    ctrl.current = c;
    const harmony = new AnswerSplitter();
    let summary = "";
    try {
      const sys = [globalInstructions, meta.instructions].map((s) => (s || "").trim()).filter(Boolean).join("\n\n");
      const upTo = foldIdx[foldIdx.length - 1] + 1;
      await streamChat(
        withInstructions([
          ...historyUpTo(turns, upTo),
          { role: "user", content: t(COMPACT_PROMPT) },
        ]),
        { maxTokens: 900, temperature: 0.2, enableThinking: false },
        {
          onAnswer: (s) => {
            for (const p of harmony.feed(s)) if (p.kind === "answer") summary += p.text;
            setCompacting(summary);
          },
        },
        c.signal,
      );
      for (const p of harmony.flush()) if (p.kind === "answer") summary += p.text;
      summary = summary.trim();
      if (!summary) throw new Error(t("The model returned an empty summary."));
      await compactSession(summary, 0, sys || undefined);
      const sid = uid();
      const sumTurn: Turn = { id: sid, role: "user", text: summary, summary: true };
      setTurns((ts) => {
        const next = ts.map((x, i) => (foldIdx.includes(i) ? { ...x, compactedBy: sid } : x));
        const insertAt = foldIdx[foldIdx.length - 1] + 1;
        return [...next.slice(0, insertAt), sumTurn, ...next.slice(insertAt)];
      });
    } catch (e: any) {
      if (e?.name !== "AbortError") toast(t("Compaction failed: {e}", { e: String(e?.message || e) }), "err");
    } finally {
      ctrl.current = null;
      setBusy(false);
      setCompacting(null);
    }
  }

  /** Brings the folded messages back into the context and removes the summary. */
  const undoCompaction = (sid: string) =>
    setTurns((ts) => ts.filter((x) => x.id !== sid).map((x) => (x.compactedBy === sid ? { ...x, compactedBy: undefined } : x)));

  async function copy(key: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(key);
      window.setTimeout(() => setCopied((c) => (c === key ? null : c)), 1400);
    } catch {
      /* clipboard blocked */
    }
  }

  async function stop() {
    if (!sendNowStopping.current) setQueuePaused(true);
    ctrl.current?.abort();
    if (activeAgent.current) await invoke("agent_cancel", { runId: activeAgent.current }).catch(() => {});
    try {
      await stopGeneration();
    } catch {
      /* the abort above already ends the stream locally */
    }
  }

  const scrollToBottom = () => {
    const box = scroller.current;
    if (box) box.scrollTo({ top: box.scrollHeight, behavior: "smooth" });
  };
  const lastUserId = [...turns].reverse().find((x) => x.role === "user")?.id;
  const scrollToAnswerStart = () => {
    const box = scroller.current;
    const el = lastUserId ? box?.querySelector<HTMLElement>(`[data-id="${lastUserId}"]`) : null;
    if (box && el) box.scrollTo({ top: el.offsetTop - 12, behavior: "smooth" });
  };

  const lastAssistantIndex = turns.map((x) => x.role).lastIndexOf("assistant");
  const lastMetrics = (() => {
    for (let i = turns.length - 1; i >= 0; i--) {
      const m = turns[i].role === "assistant" ? variantOf(turns[i]).metrics : undefined;
      if (m) return m;
    }
    return undefined;
  })();

  const hasInstructions = !!(globalInstructions.trim() || meta.instructions?.trim());

  async function exportChat() {
    if (!turns.length) return;
    try {
      const path = await exportMarkdown(meta.title || "chat", chatToMarkdown(meta.title, turns, t));
      toast(t("Saved: {p}", { p: path }), "ok");
    } catch (e) {
      toast(String(e), "err");
    }
  }
  jumpRef.current = jump;
  busyRef.current = busy;
  stopRef.current = stop;
  exportRef.current = exportChat;
  // Context fill: tokens of the last request vs. the limit the engine computed for this model.
  const ctxMax = Number(engine.info?.limits?.effective_context_length) || 0;
  const ctxUsed = lastMetrics ? (Number(lastMetrics.prompt_tokens) || 0) + (Number(lastMetrics.generated_tokens) || 0) : 0;
  const ctxShare = ctxMax ? ctxUsed / ctxMax : 0;
  const ctxFull = ctxShare >= 0.8;

  return (
    <div className="chat-layout">
      <ApprovalDialog pending={approval} />
      {sidebar}
    <div
      className={`chat ${dragOver ? "drag-over" : ""}`}
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes("Files")) {
          e.preventDefault();
          setDragOver(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files);
      }}
    >
      <header className="chat-head">
        <button className="iconbtn" onClick={onToggleList} title={listOpen ? t("Hide chat list") : t("Show chat list")} aria-label={t("Chat list")}>
          <IconMenu />
        </button>
        <div className="chat-title">
          <h1 title={meta.title || t("New chat")}>{meta.title || t("New chat")}</h1>
        </div>
        <button
          className="chat-model-pill"
          disabled={busy || changingModel}
          onClick={() => setModelPicker(!modelPicker)}
          title={engine.info?.model_id || cfg.model || t("Model")}
        >
          <span>{engine.info?.model_id || cfg.model || t("Model")}</span>
        </button>
        <label className={`agent-pill ${cfg.thinking ? "on" : ""}`} title={t("<think> mode")}>
          <input type="checkbox" checked={cfg.thinking} disabled={busy} onChange={(e) => onCfg({ ...cfg, thinking: e.target.checked })} />
          {t("Think")}
        </label>
        <label className={`agent-pill ${options.agentEnabled ? "on" : ""}`}>
          <input type="checkbox" checked={options.agentEnabled} disabled={busy} onChange={e => setOptions({ ...options, agentEnabled: e.target.checked })} />
          {t("Agent")}
        </label>
        <input className="in-chat-search" aria-label={t("Search this chat")} placeholder={t("Search this chat")} value={chatQuery} onChange={e => setChatQuery(e.target.value)} />
        <button className="btn ghost sm" title={t("Quote selection")} onMouseDown={e => e.preventDefault()} onClick={() => { const text = window.getSelection()?.toString(); if (text) { setInput(previous => previous + "\n" + text.split("\n").map(line => "> " + line).join("\n") + "\n\n"); composerRef.current?.focus(); } }}>{t("Quote")}</button>
        <div className="menuwrap" ref={menuRef}>
          <button className="iconbtn" onClick={() => setMenuOpen(!menuOpen)} aria-expanded={menuOpen} aria-label={t("Chat menu")} title={t("Chat menu")}>
            ⋯
          </button>
          {menuOpen && (
            <div className="menu">
              <button
                className={hasInstructions ? "on" : ""}
                onClick={() => {
                  setMenuOpen(false);
                  onOpenInstructions();
                }}
              >
                {t("Instructions")}
                {hasInstructions ? " ●" : ""}
              </button>
              <button
                disabled={!online || busy || activeCount < 6}
                title={t("The model summarizes older messages; the last exchanges stay as they are. Can be undone.")}
                onClick={() => {
                  setMenuOpen(false);
                  compactChat();
                }}
              >
                {t("Compact chat")}
              </button>
              <button
                disabled={!online || busy}
                title={t("Clears the engine's parked KV session cache without restarting the model.")}
                onClick={() => {
                  setMenuOpen(false);
                  void resetSession()
                    .then(() => toast(t("Engine KV session cache cleared."), "ok"))
                    .catch((e) => toast(String(e), "err"));
                }}
              >
                {t("Reset KV cache")}
              </button>
              <button
                disabled={!turns.length}
                onClick={() => {
                  setMenuOpen(false);
                  exportChat();
                }}
                title="Ctrl+Shift+E"
              >
                {t("Export to .md")}
              </button>
              <label className="menu-field">
                <span>{t("Max tokens (0 = auto)")}</span>
                <input type="number" min={0} max={32768} value={maxTokens} onChange={(e) => updateMaxTokens(Number(e.target.value))} />
              </label>
            </div>
          )}
        </div>
      </header>

      {/* Generation stats live in the window's bottom line, in one row. */}
      {modelPicker && (
        <div className="banner row wrap">
          <select aria-label={t("Model")} value={cfg.model || ""} onChange={e => onCfg({ ...cfg, model: e.target.value || null })}>
            <option value="">{t("Select model")}</option>
            {library.list.map(m => <option key={m.name} value={m.name}>{m.name}</option>)}
          </select>
          <select aria-label={t("Preset")} value="" onChange={e => { const preset = options.presets.find(p => p.id === e.target.value); if (preset) onCfg({ ...cfg, ...preset.engine, instructions: preset.instructions }); }}>
            <option value="">{t("Presets")}</option>
            {options.presets.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <button className="btn" disabled={busy || changingModel || !isNative()} onClick={async () => { setChangingModel(true); try { await restartEngine(cfg); setModelPicker(false); } catch (e) { setAttachNote(String(e)); } finally { setChangingModel(false); } }}>
            {t("Restart with this model")}
          </button>
          {online && engine.info?.weight_format === "q1_cubes" && (engine.info?.q1_planes_loaded ?? 0) > 1 && (
            <>
              <label className="field-inline small">
                <span>Q1 K</span>
                <select
                  aria-label="Q1 K"
                  disabled={busy || switchingK}
                  value={engine.info?.q1_planes ?? engine.info?.q1_planes_loaded ?? 1}
                  onChange={async (e) => {
                    const k = Number(e.target.value);
                    setSwitchingK(true);
                    try {
                      const res = await switchQ1({ q1Planes: k });
                      toast(t("Active Q1 depth: K={k}", { k: res.q1_planes ?? k }), "ok");
                    } catch (err) {
                      toast(String(err), "err");
                    } finally {
                      setSwitchingK(false);
                    }
                  }}
                >
                  {Array.from({ length: engine.info.q1_planes_loaded! }, (_, idx) => idx + 1).map((k) => (
                    <option key={k} value={k}>
                      K={k}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className="btn ghost sm"
                disabled={busy || switchingK}
                title={t("Pick active depth K dynamically by KL accuracy target")}
                onClick={async () => {
                  setSwitchingK(true);
                  try {
                    const res = await switchQ1({
                      calibrateKlTarget: cfg.q1_kl_target || 0.01,
                      minQ1Planes: cfg.min_q1_planes || 1,
                    });
                    toast(t("Auto-KL selected K={k}", { k: res.chosen_k ?? res.q1_planes ?? "?" }), "ok");
                  } catch (err) {
                    toast(String(err), "err");
                  } finally {
                    setSwitchingK(false);
                  }
                }}
              >
                Auto-KL
              </button>
            </>
          )}
        </div>
      )}
      {busy && requestStarted > 0 && options.requestTimeoutS > 0 && <div className="small muted timeout-line">{t("Request timeout")}: {Math.max(0, Math.ceil(options.requestTimeoutS - (Date.now() - requestStarted) / 1000))} s</div>}
      {statusSlot &&
        createPortal(
          <LiveStats
            run={live}
            gpu={gpu}
            engineInfo={engine.info}
            lastMetrics={lastMetrics}
            gpuRefresh={gpuRefresh}
            onCycleGpuRefresh={onCycleGpuRefresh}
          />,
          statusSlot,
        )}

      {compacting != null && (
        <div className="banner">
          <b>{t("Compacting the chat…")}</b>
          <span className="muted small">{compacting ? `${compacting.length} ${t("characters of summary")}` : t("the model is reading the history")}</span>
        </div>
      )}
      {compacting == null && ctxFull && (
        <div className="banner warn">
          <span>{t("The context is {p}% full. Compact the chat so the model keeps the important parts.", { p: Math.round(ctxShare * 100) })}</span>
          <button className="btn ghost" disabled={busy || !online || activeCount < 6} onClick={compactChat}>{t("Compact chat")}</button>
        </div>
      )}

      <div className="chat-wrap">
        <div className="chat-log" ref={scroller} onScroll={onScroll}>
          {turns.length === 0 && (
            <div className="empty">
              <div className="empty-mark">Q</div>
              <p>{online ? t("Type a message and the engine will stream its answer.") : t("Start the engine on the Server tab and the chat will work.")}</p>
              {!online && onOpenServer && (
                <button className="btn primary" onClick={onOpenServer}>{t("Open Server")}</button>
              )}
            </div>
          )}
          {turns.map((x, i) => {
            if (chatQuery && ![x.text, variantOf(x).thinking].join("\n").toLowerCase().includes(chatQuery.toLowerCase())) return null;
            // Folded by a compaction: hidden unless the user opens that summary's history.
            if (x.compactedBy && showFolded !== x.compactedBy) return null;
            if (x.summary) {
              const n = turns.filter((y) => y.compactedBy === x.id).length;
              return (
                <div key={x.id} data-id={x.id} className="summary-card">
                  <div className="row between wrap">
                    <b>{t("Summary of {n} earlier messages", { n })}</b>
                    <span className="actions">
                      <button onClick={() => setShowFolded(showFolded === x.id ? null : x.id)}>
                        {showFolded === x.id ? t("Hide them") : t("Show them")}
                      </button>
                      <button
                        disabled={busy}
                        onClick={() => undoCompaction(x.id)}
                        title={t("The messages return to the context; the model will reread them once.")}
                      >
                        {t("Undo compaction")}
                      </button>
                    </span>
                  </div>
                  <div className="summary-text">
                    <Markdown text={x.text} copyLabel={t("Copy")} />
                  </div>
                </div>
              );
            }
            const v = variantOf(x);
            const streaming = busy && x.role === "assistant" && i === turns.length - 1 && (x.cur ?? 0) === (x.variants?.length ?? 1) - 1;
            const streamingHere = streaming;
            return (
              <div key={x.id} data-id={x.id} className={`msg ${x.role} ${x.excluded ? "excluded" : ""} ${x.compactedBy ? "folded" : ""}`}>
                {x.role === "assistant" && v.agent && <AgentPanel run={v.agent} busy={busy}
                  resume={() => { patchVariant(x.id, value => ({ ...value, text: "", thinking: "", error: undefined })); void run(x.id, historyUpTo(turns, i), v.agent); }}
                  review={(id, result) => patchVariant(x.id, value => {
                    if (!value.agent) return value;
                    const state = structuredClone(value.agent); const record = state.journal.find(r => r.id === id); if (!record) return value;
                    record.status = "done"; record.result = result; record.endedAt = Date.now();
                    state.messages.push({ role: "tool", tool_call_id: record.callId, content: result }); state.status = "paused"; state.reason = undefined;
                    return { ...value, agent: state, toolMessages: runContext(state) };
                  })} />}
                {x.role === "assistant" && v.thinking ? (
                  <details className="thinking">
                    <summary>{streamingHere && !v.text ? t("Reasoning") + " · " + t("thinking") + "…" : t("Reasoning")}</summary>
                    <pre>{v.thinking}</pre>
                  </details>
                ) : null}
                {editing?.id === x.id ? (
                  <div className="edit-box">
                    <textarea
                      autoFocus
                      value={editing.text}
                      onChange={(e) => setEditing({ id: x.id, text: e.target.value })}
                      onKeyDown={(e) => {
                        if (e.key === "Escape") setEditing(null);
                        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) saveEdit(i, false);
                      }}
                    />
                    <div className="edit-actions">
                      <button className="btn primary" onClick={() => saveEdit(i, false)}>{t("Save")}</button>
                      {x.role === "user" && i === lastUserIndex && (
                        <button className="btn ghost" disabled={busy || !online} onClick={() => saveEdit(i, true)}>
                          {t("Save and regenerate")}
                        </button>
                      )}
                      {x.role === "user" && (
                        <button
                          className="btn ghost"
                          onClick={() => {
                            setInput(editing.text);
                            setEditing(null);
                          }}
                        >
                          {t("Send as new")}
                        </button>
                      )}
                      <button className="btn ghost" onClick={() => setEditing(null)}>{t("Cancel")}</button>
                      {x.role === "user" && i < lastUserIndex && (
                        <span className="muted small">{t("Later answers were written for the old text.")}</span>
                      )}
                    </div>
                  </div>
                ) : (
                <div className={`bubble ${x.role === "assistant" ? "md-bubble" : ""}`}>
                  {x.role === "assistant" ? (
                    v.text ? (
                      <Markdown text={v.text} streaming={streamingHere} copyLabel={t("Copy")} />
                    ) : streamingHere ? (
                      <span className="caret" />
                    ) : null
                  ) : (
                    <>
                      {x.text}
                      {x.attachments?.length ? (
                        <span className="att-list">
                          {x.attachments.map((a, k) => (
                            <span key={k} className="att-chip" title={`${a.text.length} ${t("characters")}`}>{a.dataUrl && <img className="image-attachment" src={a.dataUrl} alt={a.name} />}<IconClip small /> {a.name}</span>
                          ))}
                        </span>
                      ) : null}
                    </>
                  )}
                  {v.error && x.role === "assistant" && (
                    <div className="err-card">
                      <b>{t("The answer failed")}</b>
                      <span>{v.error}</span>
                      <button className="btn ghost" onClick={() => window.dispatchEvent(new CustomEvent("q.open-workbench", { detail: "requests" }))}>{t("Log")}</button>
                      <button className="btn ghost" disabled={busy || !online} onClick={() => regenerate(i)}>{t("Retry")}</button>
                    </div>
                  )}
                  {(x.role === "assistant" ? v.edited : x.edited) && <span className="edited-mark">{t("edited")}</span>}
                </div>
                )}

                {!streamingHere && x.role === "assistant" && v.finishReason === "length" && (
                  <div className="limit-note">
                    <span>{t("Stopped at token limit.")}</span>
                    {i === lastAssistantIndex && (
                      <button
                        className="btn ghost sm"
                        disabled={busy || !online}
                        onClick={() => void sendText(t("Continue from where you stopped."))}
                      >
                        {t("Continue")}
                      </button>
                    )}
                  </div>
                )}

                {x.role === "assistant" && (v.metrics || v.stopped || v.model) && (
                  <div className="meta">
                    {v.model && <span>{v.model}</span>}
                    {v.stopped && <span>{t("stopped")}</span>}
                    {v.metrics && (
                      <>
                        <span>{t("{n} tok/s", { n: fmt(v.metrics.decode_tok_per_s) })}</span>
                        <span>{t("{n} tok", { n: v.metrics.generated_tokens ?? "—" })}</span>
                        {v.metrics.prefill_ms != null && <span>{t("prefill {n} ms", { n: fmt(v.metrics.prefill_ms, 0) })}</span>}
                        {v.metrics.cached_prefix_tokens ? <span>{t("reused {n} tok", { n: v.metrics.cached_prefix_tokens })}</span> : null}
                        {v.metrics.expert_cache?.slots > 0 && <span>{t("expert cache {n}%", { n: v.metrics.expert_cache.hit_rate_pct })}</span>}
                        {v.metrics.peak_vram_mib != null && <span>{t("peak VRAM {n} MiB", { n: fmt(v.metrics.peak_vram_mib, 0) })}</span>}
                      </>
                    )}
                  </div>
                )}

                {!streamingHere && (
                  <div className="actions">
                    <button onClick={() => copy(x.id, x.role === "assistant" ? v.text : x.text)}>
                      {copied === x.id ? t("Copied") : t("Copy")}
                    </button>
                    <button disabled={busy} onClick={() => window.dispatchEvent(new CustomEvent("q.branch", { detail: { chatId: meta.id, turnId: x.id } }))}>{t("Branch from here")}</button>
                    {x.role === "assistant" && v.text && <button onClick={() => void speak(v.text, options).catch(error => setAttachNote(String(error)))}>{t("Read aloud")}</button>}
                    {x.role === "assistant" && v.thinking && (
                      <button onClick={() => copy(x.id + ":t", v.thinking)}>{copied === x.id + ":t" ? t("Copied") : t("Copy reasoning")}</button>
                    )}
                    <button disabled={busy || editing != null} onClick={() => setEditing({ id: x.id, text: x.role === "assistant" ? v.text : x.text })}>
                      {t("Edit")}
                    </button>
                    {x.role === "assistant" && i === lastAssistantIndex && (
                      <button disabled={busy || !online} onClick={() => regenerate(i)}>{t("Regenerate")}</button>
                    )}
                    {x.role === "assistant" && (x.variants?.length ?? 1) > 1 && (
                      <span className="variants">
                        <button disabled={busy || (x.cur ?? 0) === 0} onClick={() => switchVariant(i, -1)} aria-label={t("Previous variant")}>‹</button>
                        {(x.cur ?? 0) + 1}/{x.variants!.length}
                        <button disabled={busy || (x.cur ?? 0) === x.variants!.length - 1} onClick={() => switchVariant(i, 1)} aria-label={t("Next variant")}>›</button>
                      </span>
                    )}
                    <button
                      disabled={busy}
                      onClick={() => toggleContext(x.id)}
                      aria-label={x.excluded ? t("Return to context") : t("Remove from context")}
                      title={t("The message stays visible; the model does not see it")}
                    >
                      {x.excluded ? t("Return to context") : t("Remove from context")}
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="float-nav">
          {turns.length > 2 && (
            <span className="jump">
              <button className="btn ghost" onClick={() => jump(-1)} title={t("Previous message (Alt+↑)")} aria-label={t("Previous message (Alt+↑)")}>↑</button>
              <button className="btn ghost" onClick={() => jump(1)} title={t("Next message (Alt+↓)")} aria-label={t("Next message (Alt+↓)")}>↓</button>
            </span>
          )}
          {busy && <button className="btn ghost" onClick={scrollToAnswerStart}>↑ {t("Answer start")}</button>}
          {!atBottom && <button className="btn ghost" onClick={scrollToBottom}>↓ {t("Latest")}</button>}
        </div>
      </div>

      {queue.length > 0 && (
        <div className="queue">
          {queuePaused && !busy && (
            <button className="btn primary sm" disabled={!online} onClick={() => setQueuePaused(false)}>
              {t("Resume queue")}
            </button>
          )}
          {queue.map((q, i) => (
            <span key={i} className="queue-item" title={q}>
              <span className="queue-n">{i + 1}</span>
              <span className="queue-text">
                {splitQueued(q)[0]}
                {splitQueued(q)[1]?.length ? <> <IconClip small />{splitQueued(q)[1]!.length}</> : null}
              </span>
              <button onClick={() => sendNow(i)} title={t("Stop the current answer and send this now")}>{t("Now")}</button>
              <button onClick={() => setQueue((qq) => qq.filter((_, k) => k !== i))} aria-label={t("Remove from queue")}>✕</button>
            </span>
          ))}
        </div>
      )}
      {(pending.length > 0 || attachNote) && (
        <div className="attach-row">
          {pending.map((a, i) => (
            <span key={i} className="att-chip" title={`${a.text.length} ${t("characters")}`}>
              <IconClip small /> {a.name}
              <button onClick={() => setPending((p) => p.filter((_, k) => k !== i))} aria-label={t("Remove attachment")}>✕</button>
            </span>
          ))}
          {attachNote && <span className="muted small">{attachNote}</span>}
        </div>
      )}
      <div className="composer">
        <div className="composer-box">
          <button
            className="iconbtn attach-btn"
            onClick={() => fileInput.current?.click()}
            title={t("Attach text or images (or drop them into the chat)")}
            aria-label={t("Attach text or images (or drop them into the chat)")}
          >
            <IconClip />
          </button>
          <input
            ref={fileInput}
            type="file"
            multiple
            hidden
            onChange={(e) => {
              if (e.target.files) addFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <textarea
            ref={composerRef}
            rows={1}
            onPaste={onPaste}
            placeholder={
              !online
                ? t("engine not connected")
                : busy
                  ? t("Type the next message: it is sent after this answer (Enter)")
                  : t("Message…  (Enter to send, Shift+Enter for a new line)")
            }
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              const el = e.target;
              el.style.height = "auto";
              el.style.height = `${Math.min(180, Math.max(40, el.scrollHeight))}px`;
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
                if (composerRef.current) composerRef.current.style.height = "40px";
              }
              if (e.key === "Escape" && busy) stop();
            }}
          />
          <button className={`iconbtn ${recording ? "err" : ""}`} disabled={voiceBusy} onClick={() => void dictate()} title={t("Dictate")} aria-label={t("Dictate")}>
            {recording ? <IconStop /> : <IconMic />}
          </button>
          <button className="iconbtn" onClick={stopSpeaking} title={t("Stop speech")} aria-label={t("Stop speech")}>
            <IconVolumeOff />
          </button>
          {busy ? (
            <button className="btn danger icon" onClick={stop} title={t("Stop") + " (Esc)"} aria-label={t("Stop")}><IconStop /></button>
          ) : (
            <button
              className="btn primary icon"
              onClick={() => {
                send();
                if (composerRef.current) composerRef.current.style.height = "40px";
              }}
              disabled={!online || (!input.trim() && !pending.length)}
              title={t("Send")}
              aria-label={t("Send")}
            >
              <IconSend />
            </button>
          )}
        </div>
      </div>
    </div>
    </div>
  );
}

function fmt(v: any, d = 1) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : "—";
}
