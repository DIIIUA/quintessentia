// GPT-OSS answers in the Harmony format. Until the engine splits it itself, the app does:
// `analysis` (and `commentary`) go to the reasoning block, `final` to the answer, markers are hidden.
// Two shapes are seen in practice:
//   A) with markers:   <|channel|>analysis<|message|>…<|end|><|start|>assistant<|channel|>final<|message|>…
//   B) markers dropped: analysis…assistantfinal…
// Anything else passes through untouched, so other models are never affected.
// Streaming-safe: a marker split across two chunks is held back until it is complete.

export interface Piece {
  kind: "thinking" | "answer";
  text: string;
}

const A_MARKERS = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>", "<|constrain|>"];
const B_MARKERS = ["assistantfinal", "assistantanalysis", "assistantcommentary"];

/** Length of the longest suffix of `s` that is a proper prefix of some marker (kept for the next chunk). */
function partialTail(s: string, markers: string[]): number {
  let best = 0;
  for (const m of markers) {
    for (let k = Math.min(m.length - 1, s.length); k > best; k--) {
      if (s.endsWith(m.slice(0, k))) {
        best = k;
        break;
      }
    }
  }
  return best;
}

export class HarmonySplitter {
  private mode: "undecided" | "A" | "B" | "plain" = "undecided";
  private head = "";
  private tail = "";
  // mode A
  private state: "out" | "channel" | "msg" = "out";
  private channelName = "";
  // mode A and B: which channel the text belongs to
  private channel: "analysis" | "final" = "final";

  feed(chunk: string): Piece[] {
    if (this.mode === "plain") return chunk ? [{ kind: "answer", text: chunk }] : [];
    if (this.mode === "undecided") {
      this.head += chunk;
      const h = this.head.trimStart();
      if (h === "" || h === "<") return []; // too early to tell
      if (h.startsWith("<|")) {
        if (A_MARKERS.some((m) => h.startsWith(m))) {
          this.mode = "A";
        } else if (h.length < 14) {
          return []; // may still become a marker
        } else {
          this.mode = "plain";
        }
      } else if (/^analysis[A-Z"'([*#]/.test(h)) {
        this.mode = "B";
        this.channel = "analysis";
        this.head = h.slice("analysis".length);
      } else if (h.length >= 10 || !"analysis".startsWith(h.slice(0, 8))) {
        this.mode = "plain";
      } else {
        return [];
      }
      const pending = this.mode === "A" ? h : this.head;
      this.head = "";
      if (this.mode === "plain") return pending ? [{ kind: "answer", text: pending }] : [];
      return this.scan(pending);
    }
    return this.scan(chunk);
  }

  /** End of the stream: whatever is held back belongs to the current channel. */
  flush(): Piece[] {
    if (this.mode === "undecided") {
      const h = this.head;
      this.head = "";
      this.mode = "plain";
      return h ? [{ kind: "answer", text: h }] : [];
    }
    const t = this.tail;
    this.tail = "";
    if (!t || this.mode === "plain" || (this.mode === "A" && this.state !== "msg")) return [];
    return [{ kind: this.channel === "final" ? "answer" : "thinking", text: t }];
  }

  private emit(out: Piece[], text: string) {
    if (!text) return;
    const kind = this.channel === "final" ? "answer" : "thinking";
    const last = out[out.length - 1];
    if (last && last.kind === kind) last.text += text;
    else out.push({ kind, text });
  }

  private scan(chunk: string): Piece[] {
    const markers = this.mode === "A" ? A_MARKERS : B_MARKERS;
    let s = this.tail + chunk;
    this.tail = "";
    const out: Piece[] = [];
    for (;;) {
      let at = -1;
      let mk = "";
      for (const m of markers) {
        const i = s.indexOf(m);
        if (i >= 0 && (at < 0 || i < at)) {
          at = i;
          mk = m;
        }
      }
      if (at < 0) break;
      this.text(out, s.slice(0, at));
      this.marker(mk);
      s = s.slice(at + mk.length);
    }
    const keep = partialTail(s, markers);
    this.text(out, s.slice(0, s.length - keep));
    this.tail = s.slice(s.length - keep);
    return out;
  }

  private text(out: Piece[], t: string) {
    if (!t) return;
    if (this.mode === "B") return this.emit(out, t);
    if (this.state === "channel") this.channelName += t;
    else if (this.state === "msg") this.emit(out, t);
    // state "out": role names like "assistant" between messages are not shown
  }

  private marker(m: string) {
    if (this.mode === "B") {
      this.channel = m === "assistantfinal" ? "final" : "analysis";
      return;
    }
    if (m === "<|channel|>") {
      this.state = "channel";
      this.channelName = "";
    } else if (m === "<|message|>") {
      const name = this.channelName.trim().split(/\s/)[0];
      this.channel = name === "final" ? "final" : "analysis";
      this.state = "msg";
    } else if (m === "<|constrain|>") {
      // `<|channel|>commentary to=… <|constrain|>json<|message|>`: keep reading the header
    } else {
      this.state = "out"; // <|start|>, <|end|>, <|return|>, <|call|>
    }
  }
}

/** Convenience for a whole text (tests, old saved messages). */
export function splitHarmony(text: string): { thinking: string; answer: string } {
  const s = new HarmonySplitter();
  let thinking = "";
  let answer = "";
  for (const p of [...s.feed(text), ...s.flush()]) {
    if (p.kind === "thinking") thinking += p.text;
    else answer += p.text;
  }
  return { thinking, answer };
}
