// Some chat templates (SmolLM3 with /think, and other servers the app may talk to) leave the
// `<think>` tag to the model, so the reasoning arrives inside the answer text. Engines from 2.4.5
// split it themselves; this keeps older engines and saved chats readable too.
// Only a block that opens the answer counts; `<think>` later in the text is ordinary content.
// Streaming-safe: a tag split across chunks is held back until it is complete.
import { HarmonySplitter, type Piece } from "./harmony";

const OPEN = "<think>";
const CLOSE = "</think>";

export class ThinkTagSplitter {
  private state: "start" | "think" | "answer" = "start";
  private buf = "";

  feed(chunk: string): Piece[] {
    if (this.state === "answer") return chunk ? [{ kind: "answer", text: chunk }] : [];
    this.buf += chunk;
    const out: Piece[] = [];
    if (this.state === "start") {
      const head = this.buf.trimStart();
      if (head.startsWith(OPEN)) {
        this.state = "think";
        this.buf = head.slice(OPEN.length).replace(/^[\r\n]+/, "");
      } else if (OPEN.startsWith(head)) {
        return out; // may still become `<think>`
      } else {
        this.state = "answer";
        const text = this.buf;
        this.buf = "";
        return text ? [{ kind: "answer", text }] : [];
      }
    }
    const at = this.buf.indexOf(CLOSE);
    if (at >= 0) {
      if (at > 0) out.push({ kind: "thinking", text: this.buf.slice(0, at) });
      const rest = this.buf.slice(at + CLOSE.length).replace(/^[\r\n]+/, "");
      this.buf = "";
      this.state = "answer";
      if (rest) out.push({ kind: "answer", text: rest });
      return out;
    }
    let keep = 0;
    for (let k = Math.min(CLOSE.length - 1, this.buf.length); k > 0; k--) {
      if (this.buf.endsWith(CLOSE.slice(0, k))) { keep = k; break; }
    }
    const ready = this.buf.slice(0, this.buf.length - keep);
    this.buf = this.buf.slice(this.buf.length - keep);
    if (ready) out.push({ kind: "thinking", text: ready });
    return out;
  }

  /** End of the stream: held-back text belongs to the phase it was in. */
  flush(): Piece[] {
    const text = this.buf;
    this.buf = "";
    if (!text) return [];
    return [{ kind: this.state === "think" ? "thinking" : "answer", text }];
  }
}

/** The answer stream as the chat sees it: a leading `<think>` block first, then GPT-OSS Harmony markup. */
export class AnswerSplitter {
  private think = new ThinkTagSplitter();
  private harmony = new HarmonySplitter();

  feed(chunk: string): Piece[] { return this.pass(this.think.feed(chunk)); }

  flush(): Piece[] { return [...this.pass(this.think.flush()), ...this.harmony.flush()]; }

  private pass(pieces: Piece[]): Piece[] {
    return pieces.flatMap((p) => (p.kind === "thinking" ? [p] : this.harmony.feed(p.text)));
  }
}

/** A whole saved answer: moves a leading `<think>…</think>` block out of the visible text. */
export function splitThinkTags(text: string): { thinking: string; answer: string } {
  const s = new ThinkTagSplitter();
  let thinking = "";
  let answer = "";
  for (const p of [...s.feed(text), ...s.flush()]) {
    if (p.kind === "thinking") thinking += p.text;
    else answer += p.text;
  }
  return { thinking, answer };
}
