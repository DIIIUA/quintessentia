import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer, IncomingMessage, ServerResponse } from "node:http";
import { DEFAULT_OPTIONS } from "../src/options";
import { generateMedia, transcribe, speak, stopSpeaking } from "../src/media";
import { streamChat } from "../src/api";
const workflow = { graph: { "1": { class_type: "CLIPTextEncode", inputs: { text: "positive" } }, "2": { class_type: "CLIPTextEncode", inputs: { text: "negative" } } }, promptNode: "1", promptInput: "text" };
async function fixture(handler: (request: IncomingMessage, response: ServerResponse, body: string) => void) {
  const server = createServer(async (request, response) => { let body = ""; for await (const chunk of request) body += chunk; handler(request, response, body); });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const url = `http://127.0.0.1:${(server.address() as any).port}`;
  return { url, close: () => new Promise<void>(resolve => { server.close(resolve); server.closeAllConnections(); }) };
}
const json = (response: ServerResponse, value: any) => { response.writeHead(200, { "Content-Type": "application/json" }); response.end(JSON.stringify(value)); };

test("ComfyUI submission, history and binary output work together without changing negative prompt", async () => {
  let submitted = false;
  const server = await fixture((request, response, body) => {
    if (request.url === "/prompt") { const value = JSON.parse(body); assert.equal(value.prompt["1"].inputs.text, "new scene"); assert.equal(value.prompt["2"].inputs.text, "negative"); submitted = true; json(response, { prompt_id: "ours" }); }
    else if (request.url === "/history/ours") json(response, { ours: { status: { completed: true }, outputs: { "9": { images: [{ filename: "fixture.png", type: "output" }] } } } });
    else { assert.match(request.url || "", /^\/view\?/); response.writeHead(200, { "Content-Type": "image/png" }); response.end("fixture-bytes"); }
  });
  try { const assets = await generateMedia("image", "new scene", { ...DEFAULT_OPTIONS, comfyUrl: server.url, imageWorkflow: workflow }, new AbortController().signal, () => {}); assert.ok(submitted); assert.equal(assets[0].mime, "image/png"); assert.equal(await (await fetch(assets[0].path)).text(), "fixture-bytes"); URL.revokeObjectURL(assets[0].path); }
  finally { await server.close(); }
});

test("Media timeout aborts a stalled request and removes only its own queued prompt", async () => {
  let deleted: string[] = []; let globalInterrupt = false;
  const server = await fixture((request, response, body) => {
    if (request.url === "/prompt") json(response, { prompt_id: "our-job" });
    else if (request.url === "/history/our-job") { /* deliberately leave response pending */ }
    else if (request.url === "/queue") { deleted = JSON.parse(body).delete; json(response, {}); }
    else { globalInterrupt = true; json(response, {}); }
  });
  try { await assert.rejects(generateMedia("image", "x", { ...DEFAULT_OPTIONS, comfyUrl: server.url, imageWorkflow: workflow, requestTimeoutS: .08 }, new AbortController().signal, () => {})); assert.deepEqual(deleted, ["our-job"]); assert.equal(globalInterrupt, false); }
  finally { await server.close(); }
});
test("Video mode selects its own workflow and delivers a video output", async () => {
  const videoWorkflow = { graph: { "7": { class_type: "VideoPrompt", inputs: { description: "old" } } }, promptNode: "7", promptInput: "description" };
  const server = await fixture((request, response, body) => {
    if (request.url === "/prompt") { const value = JSON.parse(body); assert.equal(value.prompt["7"].inputs.description, "video scene"); assert.equal(value.prompt["1"], undefined); json(response, { prompt_id: "video" }); }
    else if (request.url === "/history/video") json(response, { video: { status: { completed: true }, outputs: { "9": { videos: [{ filename: "fixture.mp4", type: "output" }] } } } });
    else { response.writeHead(200, { "Content-Type": "video/mp4" }); response.end("video-fixture"); }
  });
  try { const assets = await generateMedia("video", "video scene", { ...DEFAULT_OPTIONS, comfyUrl: server.url, imageWorkflow: workflow, videoWorkflow }, new AbortController().signal, () => {}); assert.equal(assets[0].mime, "video/mp4"); assert.equal(await (await fetch(assets[0].path)).text(), "video-fixture"); URL.revokeObjectURL(assets[0].path); }
  finally { await server.close(); }
});

test("Configured vision provider receives image parts and its own model/key", async () => {
  const server = await fixture((request, response, body) => {
    const value = JSON.parse(body); assert.equal(value.model, "vision-fixture"); assert.equal(value.messages[0].content[1].image_url.url, "data:image/png;base64,AA=="); assert.equal(request.headers.authorization, "Bearer fixture");
    response.writeHead(200, { "Content-Type": "text/event-stream" }); response.end('data: {"choices":[{"delta":{"content":"seen"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n');
  });
  try { const result = await streamChat([{ role: "user", content: [{ type: "text", text: "describe" }, { type: "image_url", image_url: { url: "data:image/png;base64,AA==" } }] }], { endpoint: server.url, model: "vision-fixture", apiKey: "fixture" }, {}, new AbortController().signal); assert.equal(result.answer, "seen"); }
  finally { await server.close(); }
});

test("Transcription sends multipart audio and model to the configured service", async () => {
  const server = await fixture((request, response, body) => { assert.match(String(request.headers["content-type"]), /multipart\/form-data/); assert.match(body, /fixture-audio/); assert.match(body, /whisper-fixture/); json(response, { text: "recognized" }); });
  try { assert.equal(await transcribe(new Blob(["fixture-audio"], { type: "audio/webm" }), { ...DEFAULT_OPTIONS, speechUrl: server.url, speechModel: "whisper-fixture" }, new AbortController().signal), "recognized"); }
  finally { await server.close(); }
});

test("Stop speech aborts a pending audio request and prevents late playback", async () => {
  let played = 0; const previousAudio = (globalThis as any).Audio;
  (globalThis as any).Audio = class { play() { played++; return Promise.resolve(); } pause() {} };
  const server = await fixture((_request, response) => { setTimeout(() => { if (!response.destroyed) { response.writeHead(200, { "Content-Type": "audio/wav" }); response.end("fixture-audio"); } }, 100); });
  try { const speaking = speak("hello", { ...DEFAULT_OPTIONS, ttsUrl: server.url }); setTimeout(stopSpeaking, 20); await speaking; assert.equal(played, 0); }
  finally { stopSpeaking(); if (previousAudio === undefined) delete (globalThis as any).Audio; else (globalThis as any).Audio = previousAudio; await server.close(); }
});
