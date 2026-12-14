import { test } from "node:test";
import assert from "node:assert/strict";
import { createRun, pendingCalls, runAgentTurn, runContext } from "../src/agent";
import { DEFAULT_OPTIONS, loadOptions, saveOptions } from "../src/options";
import { streamChat, switchQ1 } from "../src/api";
import { DEFAULT_CONFIG, PRESETS, applyPreset, buildArgv, previewCommand } from "../src/config";
import { SUMMARY_USER, deleteChatFile, loadChat, newMeta, restoreChatFile, saveChat, searchChats } from "../src/chats";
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
test("compaction requests are stateless and require a complete answer across arbitrary byte splits", async () => {
  const saved = globalThis.fetch;
  const delta = (content: string, finish: string | null = null, cancelled = false) =>
    "data: " + JSON.stringify({ choices: [{ delta: { content }, finish_reason: finish }], quintessentia_cancelled: cancelled }) + "\n\n";
  const done = "data: [DONE]\n\n";
  const prefix = delta("итог 🌍") + delta(" да") + delta(" да");
  const run = async (sse: string) => {
    globalThis.fetch = async (_url, init) => {
      const body = JSON.parse(String(init?.body));
      assert.equal(body.quintessentia_purpose, "compaction");
      assert.equal(body.use_session_cache, false);
      assert.equal(body.preempt, false);
      return new Response(new ReadableStream({ start(controller) {
        for (const b of new TextEncoder().encode(sse)) controller.enqueue(Uint8Array.of(b));
        controller.close();
      } }));
    };
    return streamChat([{ role: "user", content: "x" }], { compaction: true }, {}, new AbortController().signal);
  };
  try {
    assert.equal((await run(prefix + delta("!", "stop") + done)).answer, "итог 🌍 да да!");
    for (const end of [done, delta("", "stop"), delta("", "length") + done, delta("", "stop", true) + done]) {
      await assert.rejects(run(prefix + end));
    }
    await assert.rejects(run(delta("", "stop") + done));
  } finally { globalThis.fetch = saved; }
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

test("streamChat forwards enable_thinking, omits auto max_tokens=0, and captures finishReason=length", async () => {
  const saved = globalThis.fetch;
  const bodies: any[] = [];
  globalThis.fetch = async (_url: any, init?: RequestInit) => {
    bodies.push(JSON.parse(String(init?.body || "{}")));
    return new Response(
      'data: {"choices":[{"delta":{"content":"Title"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
    );
  };
  try {
    const res = await streamChat(
      [{ role: "user", content: "Name chat" }],
      { maxTokens: 0, enableThinking: false, preempt: false },
      {},
      new AbortController().signal,
    );
    assert.equal(res.answer, "Title");
    assert.equal(res.finishReason, "length");
    assert.equal(bodies[0].enable_thinking, false);
    assert.equal(bodies[0].preempt, false);
    assert.equal("max_tokens" in bodies[0], false);

    await streamChat(
      [{ role: "user", content: "Think" }],
      { maxTokens: 512, enableThinking: true },
      {},
      new AbortController().signal,
    );
    assert.equal(bodies[1].enable_thinking, true);
    assert.equal(bodies[1].max_tokens, 512);
  } finally {
    globalThis.fetch = saved;
  }
});

test("switchQ1 posts live K depth and Auto-KL calibration payloads to /api/q1", async () => {
  const saved = globalThis.fetch;
  const calls: { url: string; body: any }[] = [];
  globalThis.fetch = async (url: any, init?: RequestInit) => {
    calls.push({ url: String(url), body: JSON.parse(String(init?.body || "{}")) });
    return new Response(JSON.stringify({ ok: true, q1_planes: 4, chosen_k: 5 }));
  };
  try {
    const manual = await switchQ1({ q1Planes: 4, lmHeadPlanes: 6 });
    assert.equal(manual.q1_planes, 4);
    assert.match(calls[0].url, /\/api\/q1$/);
    assert.deepEqual(calls[0].body, { q1_planes: 4, lm_head_planes: 6 });

    const kl = await switchQ1({ calibrateKlTarget: 0.02, minQ1Planes: 3 });
    assert.equal(kl.chosen_k, 5);
    assert.deepEqual(calls[1].body, { calibrate_kl_target: 0.02, min_q1_planes: 3 });
  } finally {
    globalThis.fetch = saved;
  }
});

test("buildArgv covers all presets for serve/doctor and previewCommand masks --api-key", () => {
  for (const preset of PRESETS) {
    const cfg = applyPreset({ ...DEFAULT_CONFIG, model: "Qwythos-9B", require_auth: true, api_key: "super-secret-key" }, preset);
    const serveArgv = buildArgv(cfg, "serve");
    assert.equal(serveArgv[0], "serve");
    assert.ok(serveArgv.includes("--speculation"));
    assert.ok(serveArgv.includes("--rssf"));
    assert.ok(!serveArgv.includes("--no-think"), "serve uses per-request enable_thinking instead of --no-think");

    const doctorArgv = buildArgv(cfg, "doctor");
    assert.equal(doctorArgv[0], "doctor");
    assert.ok(doctorArgv.includes("--speculation"));
    assert.ok(doctorArgv.includes("--rssf"));

    const preview = previewCommand(cfg, "serve");
    assert.ok(!preview.includes("super-secret-key"));
    assert.ok(preview.includes("--api-key <api-key>"));
  }
});

test("Chat store reversible delete/search and options QuotaExceededError fallback", async () => {
  const previousWindow = (globalThis as any).window;
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const values = new Map<string, string>();
  let quotaFail = false;
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => values.get(k) ?? null,
      setItem: (k: string, v: string) => {
        if (quotaFail) throw new DOMException("QuotaExceededError", "QuotaExceededError");
        values.set(k, v);
      },
      removeItem: (k: string) => values.delete(k),
    },
  });
  (globalThis as any).window = { dispatchEvent: () => {} };
  try {
    const meta = newMeta("Test Chat");
    await saveChat({
      id: meta.id,
      draft: "unsent draft",
      turns: [
        { id: "t1", role: "user", text: "Explain Volterra balance" },
        { id: "t2", role: "assistant", text: "Volterra keeps memory bounded", variants: [{ text: "Volterra keeps memory bounded", thinking: "" }], cur: 0 },
      ],
    });
    const hits = await searchChats([meta], "Volterra keeps");
    assert.equal(hits.length, 1);
    assert.equal(hits[0].turnId, "t2");

    await deleteChatFile(meta.id);
    assert.equal((await loadChat(meta.id)).turns.length, 0);
    await restoreChatFile(meta.id);
    const restored = await loadChat(meta.id);
    assert.equal(restored.turns.length, 2);
    assert.equal(restored.draft, "unsent draft");
    assert.match(SUMMARY_USER("compact list"), /^\[Context Summary\]\ncompact list$/);

    // Simulate >5 MiB skill/workflow exceeding WebView localStorage quota.
    quotaFail = true;
    const big = { ...DEFAULT_OPTIONS, goal: "large-workflow" };
    assert.doesNotThrow(() => saveOptions(big));
    assert.equal(values.has("q.options.v1"), false);
    assert.equal(loadOptions().goal, "large-workflow");
  } finally {
    if (descriptor) Object.defineProperty(globalThis, "localStorage", descriptor);
    else delete (globalThis as any).localStorage;
    if (previousWindow === undefined) delete (globalThis as any).window;
    else (globalThis as any).window = previousWindow;
  }
});
