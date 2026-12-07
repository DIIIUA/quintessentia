import { useEffect, useState } from "react";
import { useT } from "./i18n";

export type ToastKind = "ok" | "warn" | "err" | "info";
export interface ToastItem {
  id: number;
  kind: ToastKind;
  text: string;
}

type Listener = (items: ToastItem[]) => void;
let seq = 1;
let queue: ToastItem[] = [];
const listeners = new Set<Listener>();

function emit() {
  const copy = [...queue];
  listeners.forEach(fn => fn(copy));
}

export function toast(text: string, kind: ToastKind = "info", durationMs = 4500) {
  const id = seq++;
  queue = [...queue, { id, kind, text }].slice(-4);
  emit();
  if (durationMs > 0) {
    window.setTimeout(() => dismissToast(id), durationMs);
  }
}

export function dismissToast(id: number) {
  const next = queue.filter(item => item.id !== id);
  if (next.length !== queue.length) {
    queue = next;
    emit();
  }
}

export function ToastHost() {
  const t = useT();
  const [items, setItems] = useState<ToastItem[]>(queue);
  useEffect(() => {
    listeners.add(setItems);
    return () => {
      listeners.delete(setItems);
    };
  }, []);
  if (!items.length) return null;
  return (
    <div className="toast-stack" role="status" aria-live="polite">
      {items.map(item => (
        <div key={item.id} className={`toast ${item.kind}`} onClick={() => dismissToast(item.id)}>
          <span>{item.text}</span>
          <button
            type="button"
            className="toast-x"
            aria-label={t("Close")}
            onClick={(e) => { e.stopPropagation(); dismissToast(item.id); }}
          >
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
