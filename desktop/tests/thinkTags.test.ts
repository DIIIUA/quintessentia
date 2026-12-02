import { test } from "node:test";
import assert from "node:assert/strict";
import { AnswerSplitter, splitThinkTags } from "../src/thinkTags";

function run(chunks: string[]) {
  const s = new AnswerSplitter();
  let thinking = "", answer = "";
  for (const p of [...chunks.flatMap((c) => s.feed(c)), ...s.flush()]) {
    if (p.kind === "thinking") thinking += p.text; else answer += p.text;
  }
  return { thinking, answer };
}

test("A model-opened <think> block goes to the reasoning, even split across chunks", () => {
  assert.deepEqual(run(["\n<th", "ink>\nPlan", " it.\n</th", "ink>\n\nDone."]), { thinking: "Plan it.\n", answer: "Done." });
  assert.deepEqual(splitThinkTags("<think>\nonly reasoning, cut off"), { thinking: "only reasoning, cut off", answer: "" });
});

test("Plain answers and later mentions of the tag stay in the answer", () => {
  assert.deepEqual(run(["<", "b>bold</b>"]), { thinking: "", answer: "<b>bold</b>" });
  assert.deepEqual(run(["Use <think> tags"]), { thinking: "", answer: "Use <think> tags" });
  assert.deepEqual(run(["<th"]), { thinking: "", answer: "<th" });
});

test("GPT-OSS Harmony still splits after the think stage", () => {
  const r = run(["<|channel|>analysis<|message|>Reason<|end|>", "<|start|>assistant<|channel|>final<|message|>Answer"]);
  assert.deepEqual(r, { thinking: "Reason", answer: "Answer" });
});
