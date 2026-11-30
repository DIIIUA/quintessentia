import { test } from "node:test";
import assert from "node:assert/strict";
import { createRun, pendingCalls, runAgentTurn, runContext } from "../src/agent";
import { DEFAULT_OPTIONS } from "../src/options";
import { streamChat } from "../src/api";
import { prepareWorkflow } from "../src/media";
import { contrast, validatePalette } from "../src/themes";
import { safeUrl } from "../src/transport";
import { executeNative, askApproval } from "../src/agentHost";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ApprovalDialog } from "../src/screens/AgentPanel";
const options = () => structuredClone({ ...DEFAULT_OPTIONS, workspace: "/test" });
const call = (id = "c1", name = "read_file", args = '{"path":"a.txt"}') => ({ id, type: "function" as const, function: { name, arguments: args } });
const response = (calls: any[] = [], answer = "done") => ({ answer, thinking: "", toolCalls: calls, usage: { completion_tokens: 3 }, metrics: { decode_s: .1 } });

test("Approval dialog initially focuses Deny and keeps explicit always-allow for the shell", () => {
  for (const tool of ["run_shell", "read_file"]) {
    const html = renderToStaticMarkup(createElement(ApprovalDialog, { pending: { tool, args: {}, workspace: "/test", decide: () => {} } }));
    const buttons = [...html.matchAll(/<button\b([^>]*)>(.*?)<\/button>/g)];
    assert.equal(buttons.length, 3);
    assert.match(buttons[0][1], /autofocus/);
    assert.equal(buttons[0][2], "Deny");
    assert.doesNotMatch(buttons[1][1] + buttons[2][1], /autofocus/);
    assert.equal(buttons[1][2], tool === "run_shell" ? "Always allow this tool" : "Always allow this tool in this folder");
    if (tool === "run_shell") assert.match(html, /does not sandbox the shell/);
  }
});

test("An explicit persistent shell approval is reused only for that workspace", async () => {
  const previousWindow = (globalThis as any).window;
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "localStorage"); const values = new Map<string, string>();
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: { getItem: (key: string) => values.get(key) || null, setItem: (key: string, value: string) => values.set(key, value) } });
  (globalThis as any).window = { dispatchEvent: () => {} };
  try {
    let pending: any; let shown = 0; const show = (value: any) => { pending = value; if (value) shown++; };
    const first = askApproval("run_shell", { command: "first" }, "/one", new AbortController().signal, show);
    assert.equal(shown, 1); pending.decide("always"); assert.equal(await first, "always");
    assert.equal(await askApproval("run_shell", { command: "second" }, "/one", new AbortController().signal, show), "always"); assert.equal(shown, 1);
    const other = askApproval("run_shell", { command: "second" }, "/two", new AbortController().signal, show);
    assert.equal(shown, 2); pending.decide("deny"); assert.equal(await other, "deny");
  } finally {
    if (descriptor) Object.defineProperty(globalThis, "localStorage", descriptor); else delete (globalThis as any).localStorage;
    if (previousWindow === undefined) delete (globalThis as any).window; else (globalThis as any).window = previousWindow;
  }
});

test("Agent requires approval, records denials, preserves ordered tool context", async () => {
  const run = createRun([{ role: "user", content: "check" }], options()); let completed = 0, executed = 0; const snapshots: string[] = [];
  await runAgentTurn(run, options(), {}, {}, { definitions: [], complete: async () => ++completed === 1 ? response([call()]) : response(),
    approve: async () => "deny", execute: async () => { executed++; }, checkpoint: state => { snapshots.push(state.status); } }, new AbortController().signal);
  assert.equal(executed, 0); assert.equal(run.status, "done"); assert.equal(run.journal[0].status, "denied");
  assert.match(String(runContext(run)[1].content), /denied/); assert.ok(snapshots.includes("approval")); assert.equal(run.tokens, 6);
});
test("Unknown tools and malformed arguments do not execute", async () => {
  for (const toolCall of [call("a", "fake_approval"), call("a", "run_shell", "[]")]) {
    let model = 0, approvals = 0; const run = createRun([], options());
    await runAgentTurn(run, options(), {}, {}, { definitions: [], complete: async () => ++model === 1 ? response([toolCall]) : response(), approve: async () => { approvals++; return "once"; }, execute: async () => assert.fail("must not execute"), checkpoint: () => {} }, new AbortController().signal);
    assert.equal(approvals, 0); assert.equal(run.status, "done");
  }
});
test("A completed tool is not repeated after pausing on a budget", async () => {
  const o = options(); o.maxSteps = 1; const run = createRun([], o); let executed = 0;
  const host = { definitions: [], complete: async () => response([call()]), approve: async () => "once" as const, execute: async () => { executed++; return { read: true }; }, checkpoint: () => {} };
  await runAgentTurn(run, o, {}, {}, host, new AbortController().signal); assert.equal(run.status, "budget"); assert.equal(executed, 1); assert.deepEqual(pendingCalls(run.messages), []);
  o.maxSteps = 3; host.complete = async () => response(); await runAgentTurn(run, o, {}, {}, host, new AbortController().signal);
  assert.equal(run.status, "done"); assert.equal(executed, 1);
});
test("An interrupted running tool requires effects review and is never replayed", async () => {
  const o = options(), run = createRun([], o), controller = new AbortController(); let calls = 0;
  const host = { definitions: [], complete: async () => response([call()]), approve: async () => "once" as const, execute: async () => { calls++; controller.abort(); throw new Error("interrupted"); }, checkpoint: () => {} };
  await runAgentTurn(run, o, {}, {}, host, controller.signal); assert.equal(run.status, "attention"); assert.equal(run.journal[0].status, "uncertain");
  await runAgentTurn(run, o, {}, {}, host, new AbortController().signal); assert.equal(calls, 1); assert.equal(run.status, "attention");
});
test("Total time budget aborts even an unlimited streaming request", async () => {
  const o = options(); o.runTimeoutS = .02; const run = createRun([], o);
  await runAgentTurn(run, o, {}, {}, { definitions: [], complete: async (_m, _o, _h, signal) => new Promise((_resolve, reject) => signal.addEventListener("abort", () => reject(new DOMException("budget", "AbortError")), { once: true })), approve: async () => "deny", execute: async () => {}, checkpoint: () => {} }, new AbortController().signal);
  assert.equal(run.status, "budget");
});
test("SSE preserves split Unicode, identical argument fragments, exact token counts", async () => {
  const saved = globalThis.fetch; const counts: number[] = []; const encoder = new TextEncoder();
  const chunks = [ { choices: [{ delta: { content: "Привет 🌍" } }], quintessentia_live: { tokens: 3, phase: "answer" } },
    { choices: [{ delta: { tool_calls: [{ index: 0, id: "call1", type: "function", function: { name: "read_file", arguments: '{"path":"' } }] } }] },
    ...["a", "a", '"}'].map(argumentsPart => ({ choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: argumentsPart } }] } }] })),
    { choices: [{ delta: {}, finish_reason: "tool_calls" }], usage: { completion_tokens: 7 } } ];
  const bytes = encoder.encode(chunks.map(x => `data: ${JSON.stringify(x)}\r\n\r\n`).join("") + "data: [DONE]\r\n\r\n");
  globalThis.fetch = async () => new Response(new ReadableStream({ start(controller) { for (let i = 0; i < bytes.length; i += 3) controller.enqueue(bytes.slice(i, i + 3)); controller.close(); } }));
  try { const result = await streamChat([{ role: "user", content: "x" }], {}, { onLive: n => counts.push(n) }, new AbortController().signal); assert.equal(result.answer, "Привет 🌍"); assert.equal(result.toolCalls[0].function.arguments, '{"path":"aa"}'); assert.deepEqual(counts, [3]); }
  finally { globalThis.fetch = saved; }
});
test("SSE errors and unfinished disconnects surface as errors", async () => {
  const saved = globalThis.fetch;
  try { for (const body of ['data: {"error":{"message":"OOM"}}\n\n', 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']) {
    globalThis.fetch = async () => new Response(body); await assert.rejects(streamChat([], {}, {}, new AbortController().signal));
  } } finally { globalThis.fetch = saved; }
});
test("Request lifecycle ends on failure so agent timeouts do not count tool time", async () => {
  const saved = globalThis.fetch; const lifecycle: string[] = [];
  globalThis.fetch = async () => new Response('data: {"error":{"message":"fixture"}}\n\n');
  try { await assert.rejects(streamChat([], {}, { onRequestStart: () => lifecycle.push("start"), onRequestEnd: () => lifecycle.push("end") }, new AbortController().signal)); assert.deepEqual(lifecycle, ["start", "end"]); }
  finally { globalThis.fetch = saved; }
});
test("Workflow changes only selected positive prompt and seed, keeps negative prompt", () => {
  const workflow = { graph: { a: { inputs: { text: "positive" } }, b: { inputs: { text: "negative" } }, c: { inputs: { seed: 1 } } }, promptNode: "a", promptInput: "text", seedNode: "c", seedInput: "seed" };
  const output = prepareWorkflow(workflow, "new", 99); assert.equal(output.a.inputs.text, "new"); assert.equal(output.b.inputs.text, "negative"); assert.equal(output.c.inputs.seed, 99); assert.equal(workflow.graph.a.inputs.text, "positive");
  assert.throws(() => prepareWorkflow({ ...workflow, promptNode: "missing" }, "x", 0));
});
test("Theme import rejects CSS execution and high-contrast palette exceeds 7:1", () => {
  assert.throws(() => validatePalette({ "--text": "url(https://example.com)" })); assert.throws(() => validatePalette({ arbitrary: "#ffffff" }));
  assert.ok(contrast("#cbd4e3", "#171b23") > 7); assert.ok(contrast("#ffffff", "#101319") > 7);
});
test("Request log strips URL credentials and secret query parameters", () => {
  const url = safeUrl("https://user:password@example.com/api?api_key=secret&x=2"); assert.ok(!url.includes("password")); assert.ok(!url.includes("=secret")); assert.match(url, /x=2/);
});
test("Native cancellation returns promptly even when an external tool cannot immediately stop", async () => {
  const previous = (globalThis as any).window; let cancelCalls = 0; let finish: ((value: unknown) => void) | undefined;
  (globalThis as any).window = { __TAURI_INTERNALS__: { invoke: (command: string) => command === "agent_authorize" ? Promise.resolve("single-use") : command === "agent_execute" ? new Promise(resolve => { finish = resolve; }) : (cancelCalls++, Promise.resolve()) } };
  try { const controller = new AbortController(); const operation = executeNative("run", "/test", call(), {}, controller.signal); const timer = setTimeout(() => controller.abort(), 5);
    await assert.rejects(operation, { name: "AbortError" }); clearTimeout(timer); assert.equal(cancelCalls, 1); finish?.({ done: true });
  } finally { if (previous === undefined) delete (globalThis as any).window; else (globalThis as any).window = previous; }
});
test("Always-allow is restricted to one folder/tool and an interrupted dialog grants nothing", async () => {
  const previousWindow = (globalThis as any).window;
  const storageDescriptor = Object.getOwnPropertyDescriptor(globalThis, "localStorage"); const values = new Map<string,string>();
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: { getItem: (key: string) => values.get(key) || null, setItem: (key: string, value: string) => values.set(key, value) } });
  (globalThis as any).window = { dispatchEvent: () => {} };
  try {
    let pending: any; let shown = 0; const show = (value: any) => { pending = value; if (value) shown++; };
    const first = askApproval("read_file", { path: "a" }, "/one", new AbortController().signal, show); pending.decide("always"); assert.equal(await first, "always");
    assert.equal(await askApproval("read_file", { path: "b" }, "/one", new AbortController().signal, show), "always"); assert.equal(shown, 1);
    const controller = new AbortController(); const otherFolder = askApproval("read_file", { path: "a" }, "/two", controller.signal, show); assert.equal(shown, 2); controller.abort(); await assert.rejects(otherFolder, { name: "AbortError" }); assert.equal(pending, null);
    const otherTool = askApproval("run_shell", { command: "echo test" }, "/one", new AbortController().signal, show); assert.equal(shown, 3); pending.decide("deny"); assert.equal(await otherTool, "deny");
  } finally { if (storageDescriptor) Object.defineProperty(globalThis, "localStorage", storageDescriptor); else delete (globalThis as any).localStorage; if (previousWindow === undefined) delete (globalThis as any).window; else (globalThis as any).window = previousWindow; }
});
