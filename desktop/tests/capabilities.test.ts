import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

// tauri-plugin-http 2.9 parses scope entries as URL patterns and widens only
// search, hash and pathname. A host-only pattern such as "http://**" therefore
// matches the default port only and rejects http://127.0.0.1:8787/api/info,
// so the chat could never reach a local engine. Explicit port wildcards fix it.
test("HTTP scope allows engine URLs that carry a port", () => {
  const caps = JSON.parse(readFileSync(new URL("../src-tauri/capabilities/default.json", import.meta.url), "utf8"));
  const http = caps.permissions.find((p: any) => typeof p === "object" && p.identifier === "http:default");
  assert.ok(http, "http:default permission is missing");
  const urls = http.allow.map((entry: any) => entry.url);
  for (const url of ["http://*:*", "https://*:*", "http://**", "https://**"]) assert.ok(urls.includes(url), `${url} missing from the HTTP scope`);
});
