import { test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { StatusBar, createChatStats } from "../src/screens/StatusBar";
import { idleRun } from "../src/screens/LiveStats";
import type { EngineState } from "../src/useEngine";

function render(chatStats: ReturnType<typeof createChatStats>, engine: EngineState) {
  return renderToStaticMarkup(createElement(StatusBar, {
    engine, chatStats, gpu: { status: "unavailable", reason: "test" },
    requireAuth: true, gpuRefresh: 500, onCycleGpuRefresh: () => {},
  }));
}

test("The window keeps its monitor before chat loads and when the server is offline", () => {
  for (const engine of [{ status: "connecting" }, { status: "offline", error: "unreachable" }] as const) {
    const html = render(createChatStats(), engine);
    assert.match(html, /<footer class="statusbar"/);
    assert.match(html, /class="sb-live"/);
    assert.match(html, /class="live-phase/);
    assert.match(html, /GPU/);
    assert.doesNotMatch(html, /\shidden=""/);
  }
});

test("The monitor receives chat counters, resets on chat change and stays local to its window", () => {
  const feed = createChatStats();
  const other = createChatStats();
  const engine: EngineState = { status: "online", info: { model_id: "Local", engine: { execution_device: "cuda:0" } } };
  let updates = 0;
  const unsubscribe = feed.subscribe(() => updates++);
  const run = { ...idleRun, phase: "answer" as const, tokens: 2601 };
  feed.publish(run);
  feed.publish(run);
  assert.equal(updates, 1);
  const html = render(feed, engine);
  assert.match(html, /2601/);
  assert.match(html, /CUDA/);
  assert.doesNotMatch(render(other, engine), /2601/);
  feed.publish({ ...run, phase: "done" }, { decode_tok_per_s: 37.4 });
  assert.match(render(feed, engine), /37\.4/);
  unsubscribe();
  feed.publish(idleRun);
  assert.equal(updates, 2);
  assert.doesNotMatch(render(feed, engine), /2601|37\.4/);
});
