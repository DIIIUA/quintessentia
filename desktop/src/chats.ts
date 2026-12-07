// Chats and their history. Each chat is a file `chat-<id>.json`, the list is `chats.json`.
// Files live in the app's data folder (Rust store, atomic writes, reversible delete);
// a browser preview falls back to localStorage.
import { invoke } from "@tauri-apps/api/core";
import { Json } from "./api";
import { isNative } from "./native";
import type { AgentRun } from "./agent";
import type { ChatMessage } from "./api";

/** One answer variant. Regenerating adds a variant instead of overwriting the old one. */
export interface Variant {
  text: string;
  thinking: string;
  metrics?: Json;
  model?: string;
  error?: string;
  stopped?: boolean;
  finishReason?: string;
  edited?: boolean;
  agent?: AgentRun;
  toolMessages?: ChatMessage[];
}

export interface Turn {
  id: string;
  role: "user" | "assistant";
  text: string; // user text; for assistant = current variant text (kept in sync)
  variants?: Variant[];
  cur?: number;
  excluded?: boolean; // left out of the context sent to the engine, reversible
  /** Folded into the summary turn with this id (hidden from context, shown collapsed, undoable). */
  compactedBy?: string;
  /** This turn is a context summary (sent to the model exactly as the engine stores it). */
  summary?: boolean;
  edited?: boolean;
  /** Text files sent with this message (shown as chips, sent to the model after the text). */
  attachments?: Attachment[];
}

export interface Attachment {
  name: string;
  text: string;
  mime?: string;
  dataUrl?: string;
}

/** The exact pair the engine writes into its journal on /api/compact (unified_runtime.compact_session),
 *  so the next request starts with the same tokens the engine already has. */
export const SUMMARY_USER = (s: string) => `[Context Summary]\n${s.trim()}`;
export const SUMMARY_ACK = "Understood. Continuing from the compacted context.";

export interface ChatMeta {
  id: string;
  title: string;
  created: number;
  updated: number;
  /** Instructions for this chat only, added after the global ones. */
  instructions?: string;
  pinned?: boolean;
  folder?: string;
  archived?: boolean;
  parentId?: string;
  branch?: number;
}

export interface ChatFile {
  id: string;
  turns: Turn[];
  draft?: string;
}

/** What the model receives for a user message with attachments. */
export function withAttachments(text: string, atts?: Attachment[]): ChatMessage["content"] {
  if (!atts?.length) return text;
  const files = atts.filter(a => !a.dataUrl).map((a) => {
    const ext = (a.name.split(".").pop() || "").toLowerCase();
    return `File: ${a.name}\n\`\`\`${/^[a-z0-9]{1,8}$/.test(ext) ? ext : ""}\n${a.text}\n\`\`\``;
  });
  const combined = [text, ...files].filter(Boolean).join("\n\n");
  const images = atts.filter(a => a.dataUrl && a.mime?.startsWith("image/"));
  return images.length ? [{ type: "text", text: combined }, ...images.map(a => ({ type: "image_url" as const, image_url: { url: a.dataUrl! } }))] : combined;
}

export const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);

// ---------- raw store ----------
async function read(name: string): Promise<string | null> {
  if (isNative()) return (await invoke<string | null>("store_read", { name })) ?? null;
  try {
    return localStorage.getItem(`q.store.${name}`);
  } catch {
    return null;
  }
}

async function write(name: string, content: string) {
  if (isNative()) return invoke<void>("store_write", { name, content });
  try {
    localStorage.setItem(`q.store.${name}`, content);
  } catch {
    /* storage full */
  }
}

async function remove(name: string) {
  if (isNative()) return invoke<void>("store_delete", { name });
  try {
    const v = localStorage.getItem(`q.store.${name}`);
    if (v != null) localStorage.setItem(`q.trash.${name}`, v);
    localStorage.removeItem(`q.store.${name}`);
  } catch {
    /* ignore */
  }
}

async function restore(name: string) {
  if (isNative()) return invoke<void>("store_restore", { name });
  try {
    const v = localStorage.getItem(`q.trash.${name}`);
    if (v != null) localStorage.setItem(`q.store.${name}`, v);
  } catch {
    /* ignore */
  }
}

export const storeDir = () => (isNative() ? invoke<string>("store_dir") : Promise.resolve("browser storage"));

const fileName = (id: string) => `chat-${id.replace(/[^a-zA-Z0-9_-]/g, "")}.json`;

// ---------- index ----------
export async function loadIndex(): Promise<ChatMeta[]> {
  const raw = await read("chats.json");
  if (raw) {
    try {
      return JSON.parse(raw) as ChatMeta[];
    } catch {
      /* broken index: rebuilt below from nothing */
    }
  }
  // First start: move the single chat of earlier builds into the new store.
  let legacy: Turn[] = [];
  try {
    legacy = JSON.parse(localStorage.getItem("q.chat.v1") || "[]");
  } catch {
    legacy = [];
  }
  if (legacy.length) {
    const meta = newMeta(titleFrom(legacy) || "Chat");
    await saveChat({ id: meta.id, turns: legacy });
    await saveIndex([meta]);
    return [meta];
  }
  return [];
}

export const saveIndex = (list: ChatMeta[]) => write("chats.json", JSON.stringify(list));

export function newMeta(title = ""): ChatMeta {
  const now = Date.now();
  return { id: uid(), title, created: now, updated: now };
}

export function titleFrom(turns: Turn[]): string {
  const first = turns.find((t) => t.role === "user")?.text.trim() || "";
  const line = first.split("\n")[0];
  return line.length > 48 ? line.slice(0, 46).trimEnd() + "…" : line;
}

// ---------- chat files ----------
export async function loadChat(id: string): Promise<ChatFile> {
  const raw = await read(fileName(id));
  if (raw) {
    try {
      return JSON.parse(raw) as ChatFile;
    } catch {
      /* fall through */
    }
  }
  return { id, turns: [] };
}

export const saveChat = (c: ChatFile) => write(fileName(c.id), JSON.stringify(c));
export const deleteChatFile = (id: string) => remove(fileName(id));
export const restoreChatFile = (id: string) => restore(fileName(id));

/** Full-text search over all chats (titles and messages). Loads files on demand. */
export async function searchChats(list: ChatMeta[], query: string): Promise<{ id: string; turnId: string; snippet: string }[]> {
  const q = query.trim().toLowerCase();
  if (q.length < 2) return [];
  const out: { id: string; turnId: string; snippet: string }[] = [];
  for (const m of list) {
    const c = await loadChat(m.id);
    for (const t of c.turns) {
      const text = t.role === "assistant" ? t.variants?.[t.cur ?? 0]?.text ?? t.text : t.text;
      const i = text.toLowerCase().indexOf(q);
      if (i >= 0) {
        out.push({ id: m.id, turnId: t.id, snippet: (i > 30 ? "…" : "") + text.slice(Math.max(0, i - 30), i + q.length + 50) });
        break;
      }
    }
  }
  return out;
}
