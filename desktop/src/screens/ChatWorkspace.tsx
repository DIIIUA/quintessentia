import { useEffect, useMemo, useRef, useState } from "react";
import { EngineConfig } from "../config";
import { ChatMeta, Turn, deleteChatFile, loadChat, loadIndex, newMeta, restoreChatFile, saveChat, saveIndex, searchChats, titleFrom } from "../chats";
import { streamChat } from "../api";
import { EngineState } from "../useEngine";
import { GpuState } from "../useGpu";
import { useT } from "../i18n";
import { toast } from "../toast";
import { Chat } from "./Chat";

/** Chat list + the open chat + the instructions panel. */
export function ChatWorkspace(props: {
  engine: EngineState;
  gpu: GpuState;
  cfg: EngineConfig;
  catalogActive?: boolean;
  onCfg: (c: EngineConfig) => void;
  onBusy: (b: boolean) => void;
  gpuRefresh: number;
  onCycleGpuRefresh: () => void;
  onOpenServer?: () => void;
}) {
  const t = useT();
  const [list, setList] = useState<ChatMeta[] | null>(null);
  const [openId, setOpenId] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<{ id: string; turnId: string; snippet: string }[]>([]);
  const [folder, setFolder] = useState("*");
  const [archived, setArchived] = useState(false);
  const [selectMode, setSelectMode] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [movingFolder, setMovingFolder] = useState(false);
  const [folderDraft, setFolderDraft] = useState("");
  const [titleBusy, setTitleBusy] = useState("");
  const listRef = useRef<ChatMeta[]>([]); listRef.current = list || [];
  const busyState = useRef(false); busyState.current = busy;
  const branchInFlight = useRef(false);
  useEffect(() => {
    const branch = async (event: Event) => {
      if (busyState.current) return;
      const { chatId, turnId } = (event as CustomEvent).detail;
      const parent = listRef.current.find(item => item.id === chatId); if (!parent) return;
      const chat = await loadChat(chatId); const index = chat.turns.findIndex(turn => turn.id === turnId); if (index < 0) return;
      const rootId = parent.parentId || parent.id;
      const branchNumber = Math.max(0, ...listRef.current.filter(item => item.parentId === rootId).map(item => item.branch || 0)) + 1;
      const meta = { ...newMeta(`${parent.title || t("Chat")} · ${t("Branch")} ${branchNumber}`), parentId: rootId, branch: branchNumber, folder: parent.folder, instructions: parent.instructions };
      await saveChat({ id: meta.id, turns: structuredClone(chat.turns.slice(0, index + 1)) });
      const items = [meta, ...listRef.current]; await saveIndex(items); setList(items); setOpenId(meta.id);
    };
    const listener = (event: Event) => { if (branchInFlight.current) return; branchInFlight.current = true; void branch(event).catch(error => toast(String(error), "err")).finally(() => { branchInFlight.current = false; }); };
    window.addEventListener("q.branch", listener); return () => window.removeEventListener("q.branch", listener);
  }, []);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [undo, setUndo] = useState<{ meta: ChatMeta; index: number } | null>(null);
  const [showInstr, setShowInstr] = useState(false);
  useEffect(() => {
    if (!showInstr) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShowInstr(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showInstr]);
  const [listOpen, setListOpen] = useState(() => {
    try {
      return localStorage.getItem("q.chat.list") !== "0";
    } catch {
      return true;
    }
  });
  const toggleList = () =>
    setListOpen((v) => {
      try {
        localStorage.setItem("q.chat.list", v ? "0" : "1");
      } catch {
        /* ignore */
      }
      return !v;
    });
  const undoTimer = useRef<number | undefined>(undefined);
  const searchRef = useRef<HTMLInputElement>(null);
  const keysRef = useRef<{ create: () => void; toggle: () => void; open: boolean }>({ create: () => {}, toggle: () => {}, open: true });

  // Ctrl+N new chat, Ctrl+K search, Ctrl+B show/hide the list (only while the chat tab is on screen).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const layout = document.querySelector<HTMLElement>(".chat-layout");
      if (!layout || layout.offsetParent === null || !(e.ctrlKey || e.metaKey) || e.shiftKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === "n") {
        e.preventDefault();
        keysRef.current.create();
      } else if (k === "b") {
        e.preventDefault();
        keysRef.current.toggle();
      } else if (k === "k") {
        e.preventDefault();
        if (!keysRef.current.open) keysRef.current.toggle();
        window.setTimeout(() => searchRef.current?.focus(), 0);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Load the list once; open the last used chat (or create the first one).
  useEffect(() => {
    loadIndex().then(async (l) => {
      let items = l;
      if (!items.length) {
        items = [newMeta()];
        await saveIndex(items);
      }
      let last = "";
      try {
        last = localStorage.getItem("q.chat.open") || "";
      } catch {
        /* ignore */
      }
      setList(items);
      setOpenId(items.some((m) => m.id === last) ? last : items[0].id);
    });
  }, []);

  useEffect(() => {
    try {
      if (openId) localStorage.setItem("q.chat.open", openId);
    } catch {
      /* ignore */
    }
  }, [openId]);

  // Always applied to the latest list (never to a stale copy), then saved.
  const update = (fn: (l: ChatMeta[]) => ChatMeta[]) =>
    setList((prev) => {
      const next = fn(prev || []);
      saveIndex(next).catch(() => {});
      return next;
    });
  const commit = (next: ChatMeta[]) => update(() => next);

  const sorted = useMemo(
    () => [...(list || [])].sort((a, b) => Number(!!b.pinned) - Number(!!a.pinned) || b.updated - a.updated),
    [list],
  );

  // Search titles instantly, message text after a short pause (it reads chat files).
  useEffect(() => {
    if (!list || query.trim().length < 2) {
      setHits([]);
      return;
    }
    let alive = true;
    const id = window.setTimeout(() => {
      void searchChats(list, query).then((res) => {
        if (alive) setHits(res);
      });
    }, 250);
    return () => {
      alive = false;
      window.clearTimeout(id);
    };
  }, [query, list]);

  if (!list || !openId) return <div className="page muted">{t("loading list…")}</div>;
  const meta = list.find((m) => m.id === openId) || list[0];

  const patch = (id: string, p: Partial<ChatMeta>) => update((l) => l.map((m) => (m.id === id ? { ...m, ...p } : m)));

  const create = () => {
    if (busy) return;
    // Reuse an untouched empty chat instead of piling up "New chat" entries.
    const empty = list.find((m) => !m.title && m.created === m.updated);
    if (empty) {
      setOpenId(empty.id);
      return;
    }
    const m = newMeta();
    commit([m, ...list]);
    setOpenId(m.id);
  };

  const remove = (id: string) => {
    if (busy && id === openId) return;
    const index = list.findIndex((m) => m.id === id);
    const m = list[index];
    deleteChatFile(id).catch(() => {});
    let next = list.filter((x) => x.id !== id);
    if (!next.length) next = [newMeta()];
    commit(next);
    if (id === openId) setOpenId(next[0].id);
    setUndo({ meta: m, index });
    window.clearTimeout(undoTimer.current);
    undoTimer.current = window.setTimeout(() => setUndo(null), 8000);
  };

  const restore = async () => {
    if (!undo) return;
    await restoreChatFile(undo.meta.id).catch(() => {});
    const next = [...list];
    next.splice(Math.min(undo.index, next.length), 0, undo.meta);
    commit(next);
    setOpenId(undo.meta.id);
    setUndo(null);
  };

  const onTurns = (chatId: string, turns: Turn[]) =>
    update((l) =>
      l.map((m) => {
        if (m.id !== chatId) return m;
        const title = m.title || titleFrom(turns);
        const updated = turns.length ? Date.now() : m.updated;
        return title !== m.title || (turns.length && updated - m.updated > 1500) ? { ...m, title, updated } : m;
      }),
    );

  keysRef.current = { create, toggle: toggleList, open: listOpen };
  const hitIds = new Set(hits.map((h) => h.id));
  const q = query.trim().toLowerCase();
  const filtered = sorted.filter(m => !!m.archived === archived && (folder === "*" || (m.folder || "") === folder));
  const shown = q.length >= 2 ? filtered.filter((m) => m.title.toLowerCase().includes(q) || hitIds.has(m.id)) : filtered;
  const applyMoveSelected = () => {
    const dest = folderDraft.trim();
    update(items => items.map(item => (selected.includes(item.id) ? { ...item, folder: dest } : item)));
    setSelected([]);
    setMovingFolder(false);
    setFolderDraft("");
    setSelectMode(false);
  };

  const sidebar = (
    <aside className={`chatlist ${selectMode ? "selecting" : ""}`}>
      <div className="chatlist-top">
        <button className="btn primary grow" onClick={create} disabled={busy} title="Ctrl+N">+ {t("New chat")}</button>
      </div>
      <input
        ref={searchRef}
        className="chatsearch"
        placeholder={t("Search chats…") + "  Ctrl+K"}
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => e.key === "Escape" && setQuery("")}
      />
      <div className="chatlist-items">
        <select className="chat-folder" aria-label={t("Folder")} value={folder} onChange={e => setFolder(e.target.value)}>
          <option value="*">{t("All folders")}</option>
          <option value="">{t("No folder")}</option>
          {[...new Set(list.map(m => m.folder).filter(Boolean))].sort().map(name => (
            <option key={name} value={name}>{name}</option>
          ))}
        </select>
        <div className="row between wrap small" style={{ padding: "2px 2px 4px" }}>
          <label className="row" style={{ gap: 5, cursor: "pointer" }}>
            <input type="checkbox" checked={archived} onChange={e => setArchived(e.target.checked)} />
            <span>{t("Archive")}</span>
          </label>
          <button
            className="btn ghost sm"
            disabled={busy}
            onClick={() => {
              if (selectMode) {
                setSelectMode(false);
                setSelected([]);
                setMovingFolder(false);
              } else {
                setSelectMode(true);
              }
            }}
          >
            {selectMode ? t("Done") : t("Select chats")}
          </button>
        </div>
        {selectMode && (
          <div className="row wrap" style={{ gap: 4, paddingBottom: 4 }}>
            <button className="btn ghost sm" disabled={busy} onClick={() => setSelected(selected.length === shown.length ? [] : shown.map(m => m.id))}>
              {selected.length ? t("Clear selection") : t("Select all")}
            </button>
            {selected.length > 0 && (
              <>
                <button className="btn ghost sm" disabled={busy} onClick={() => setMovingFolder(v => !v)}>{t("Move to folder")}</button>
                <button
                  className="btn ghost sm"
                  disabled={busy}
                  onClick={() => {
                    update(items => items.map(item => (selected.includes(item.id) ? { ...item, archived: !archived } : item)));
                    setSelected([]);
                    setSelectMode(false);
                  }}
                >
                  {archived ? t("Unarchive") : t("Archive")}
                </button>
              </>
            )}
          </div>
        )}
        {movingFolder && selected.length > 0 && (
          <div className="inline-form">
            <input
              autoFocus
              placeholder={t("Folder name…")}
              value={folderDraft}
              onChange={e => setFolderDraft(e.target.value)}
              onKeyDown={e => {
                if (e.key === "Enter") applyMoveSelected();
                if (e.key === "Escape") setMovingFolder(false);
              }}
            />
            <button className="btn primary sm" onClick={applyMoveSelected}>{t("Apply")}</button>
          </div>
        )}
        {shown.map((m) => {
          const snippet = hits.find((h) => h.id === m.id)?.snippet;
          const on = m.id === openId;
          return (
            <div
              key={m.id}
              className={`chatitem ${on ? "on" : ""} ${busy && !on ? "locked" : ""}`}
              onClick={() => {
                if (!busy) {
                  const hit = hits.find(h => h.id === m.id);
                  if (hit) localStorage.setItem(`q.jump.${m.id}`, hit.turnId);
                  setOpenId(m.id);
                  window.dispatchEvent(new Event("q.jump"));
                }
              }}
              title={busy && !on ? t("Wait for the answer or stop it to switch chats") : undefined}
            >
              {selectMode && (
                <input
                  type="checkbox"
                  aria-label={`${t("Select")} ${m.title || t("New chat")}`}
                  checked={selected.includes(m.id)}
                  disabled={busy}
                  onClick={e => e.stopPropagation()}
                  onChange={e => setSelected(previous => (e.target.checked ? [...previous, m.id] : previous.filter(id => id !== m.id)))}
                />
              )}
              {renaming === m.id ? (
                <input
                  autoFocus
                  className="grow"
                  defaultValue={m.title}
                  onClick={(e) => e.stopPropagation()}
                  onBlur={(e) => {
                    patch(m.id, { title: e.target.value.trim() });
                    setRenaming(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                    if (e.key === "Escape") setRenaming(null);
                  }}
                />
              ) : (
                <div className="grow chatitem-text">
                  <span className="chatitem-title">
                    {m.pinned ? "★ " : ""}
                    {m.title || t("New chat")}
                  </span>
                  {snippet && <small className="muted">{snippet}</small>}
                </div>
              )}
              <span className="chatitem-actions" onClick={(e) => e.stopPropagation()}>
                <button title={m.pinned ? t("Unpin") : t("Pin")} aria-label={m.pinned ? t("Unpin") : t("Pin")} onClick={() => patch(m.id, { pinned: !m.pinned })}>
                  {m.pinned ? "★" : "☆"}
                </button>
                <button title={t("Rename")} aria-label={t("Rename")} onClick={() => setRenaming(m.id)}>✎</button>
                <button title={t("AI title")} aria-label={t("AI title")} disabled={busy || !!titleBusy || props.engine.status !== "online"} onClick={async () => {
                  setTitleBusy(m.id); try { const chat = await loadChat(m.id); const text = chat.turns.slice(0, 6).map(turn => `${turn.role}: ${turn.text}`).join("\n").slice(0, 12000);
                    const result = await streamChat([{ role: "user", content: `Write a short title for this conversation, in its language. Output only the title.\n\n${text}` }], { maxTokens: 60, temperature: 0, preempt: false, enableThinking: false }, {}, AbortSignal.timeout(120000));
                    const title = result.answer.replace(/^['\"]|['\"]$/g, "").trim().split("\n")[0].slice(0, 120); if (title) patch(m.id, { title });
                  } catch (error) { toast(String(error), "err"); } finally { setTitleBusy(""); }
                }}>✦</button>
                <button title={t("Delete")} aria-label={t("Delete")} disabled={busy && m.id === openId} onClick={() => remove(m.id)}>✕</button>
              </span>
            </div>
          );
        })}
        {!shown.length && <p className="muted small">{t("Nothing found.")}</p>}
      </div>
      {undo && (
        <div className="undo">
          <span>{t("Chat deleted")}</span>
          <button className="btn ghost" onClick={restore}>{t("Undo")}</button>
        </div>
      )}
    </aside>
  );

  return (
    <>
      <Chat
        catalogActive={props.catalogActive}
        cfg={props.cfg}
        onCfg={props.onCfg}
        engine={props.engine}
        gpu={props.gpu}
        listOpen={listOpen}
        onToggleList={toggleList}
        onBusy={(b) => {
          setBusy(b);
          props.onBusy(b);
        }}
        gpuRefresh={props.gpuRefresh}
        onCycleGpuRefresh={props.onCycleGpuRefresh}
        meta={meta}
        globalInstructions={props.cfg.instructions || ""}
        onTurns={onTurns}
        onOpenInstructions={() => setShowInstr(true)}
        onOpenServer={props.onOpenServer}
        sidebar={listOpen ? sidebar : null}
      />
      {showInstr && (
        <div className="drawer-back" onClick={() => setShowInstr(false)}>
          <div className="drawer" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={t("Instructions")}>
            <div className="row between">
              <h2>{t("Instructions")}</h2>
              <button className="btn ghost" onClick={() => setShowInstr(false)}>{t("Close")}</button>
            </div>
            <label className="field">
              <span>{t("For all chats")}</span>
              <textarea
                rows={6}
                defaultValue={props.cfg.instructions}
                placeholder={t("E.g. answer in Russian, briefly, with examples.")}
                onBlur={(e) => props.onCfg({ ...props.cfg, instructions: e.target.value })}
              />
            </label>
            <label className="field">
              <span>{t("For this chat only")}</span>
              <textarea
                rows={6}
                defaultValue={meta.instructions || ""}
                placeholder={t("Added after the global instructions.")}
                onBlur={(e) => patch(meta.id, { instructions: e.target.value })}
              />
            </label>
            <p className="muted small">
              {t("Instructions go to the model first, as a system message. Messages removed from context stay visible in the chat.")}
            </p>
            <p className="muted small">
              {t("Changing instructions changes the start of the context, so the model rereads the chat once on the next message.")}
            </p>
          </div>
        </div>
      )}
    </>
  );
}
