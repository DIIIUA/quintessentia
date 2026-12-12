import { test } from "node:test";
import assert from "node:assert/strict";
import { normalizePluginDirectory, normalizePluginFile, parseCodexToml } from "../src/pluginImport";
import { DEFAULT_OPTIONS, portableOptions } from "../src/options";
import { askApproval } from "../src/agentHost";
import { READ_ONLY_TOOLS, WORKSPACE_TOOLS } from "../src/agent";

test("Codex config.toml normalizes stdio & HTTP MCP servers and flags unsupported sections", () => {
  const toml = `
sandbox_mode = "workspace-write"
approval_policy = "on-request"

[mcp_servers.docs]
command = "npx"
args = ["-y", "@example/docs-mcp"]

[mcp_servers.docs.env]
API_MODE = "read"

[mcp_servers.remote]
url = "https://mcp.example.com/v1"
bearer_token_env_var = "REMOTE_TOKEN"

[mcp_servers.remote.http_headers]
X-Tenant = "acme"

[profiles.fast]
model = "o3"
`;
  const parsed = parseCodexToml(toml);
  assert.equal(parsed.mcp.length, 2);
  const docs = parsed.mcp.find(s => s.name === "docs")!;
  assert.equal(docs.transport, "stdio");
  assert.equal(docs.command, "npx");
  assert.deepEqual(docs.args, ["-y", "@example/docs-mcp"]);
  assert.deepEqual(docs.env, { API_MODE: "read" });
  assert.equal(docs.enabled, false);

  const remote = parsed.mcp.find(s => s.name === "remote")!;
  assert.equal(remote.transport, "http");
  assert.equal(remote.url, "https://mcp.example.com/v1");
  assert.deepEqual(remote.headers, { "X-Tenant": "acme" });
  assert.equal(remote.enabled, false);
  assert.ok(parsed.warnings.some(w => w.includes("REMOTE_TOKEN")));
  assert.ok(parsed.unsupported.some(u => u.includes("sandbox_mode")));
  assert.ok(parsed.unsupported.some(u => u.includes("profiles.fast")));
});

test("Claude Code & Antigravity plugin directory import normalizes skills/rules/MCP and lists unsupported hooks/scripts", () => {
  const claudeScan = {
    root: "/plugins/claude-pack",
    name: "claude-pack",
    files: [
      {
        path: ".claude-plugin/plugin.json",
        content: JSON.stringify({
          name: "review-suite",
          hooks: { PreToolUse: [{ command: "echo hi" }] },
          mcpServers: {
            github: { url: "https://api.example.com/mcp", auth: { type: "oauth" } },
          },
        }),
      },
      {
        path: "skills/audit/SKILL.md",
        content: "---\nname: security-audit\n---\n# Security Audit\nCheck OWASP top 10.",
      },
      {
        path: "commands/review.md",
        content: "Review staged git diff carefully.",
      },
    ],
    unsupported_paths: ["hooks/pre_tool.sh", "scripts/helper.py"],
  };
  const out = normalizePluginDirectory(claudeScan);
  assert.equal(out.sourceFormat, "claude");
  assert.equal(out.name, "review-suite");
  assert.equal(out.skills.length, 2);
  assert.ok(out.skills.some(s => s.name === "security-audit" && s.enabled === false));
  assert.ok(out.skills.some(s => s.name === "command:review" && s.enabled === false));
  assert.equal(out.mcp.length, 1);
  assert.equal(out.mcp[0].authType, "oauth");
  assert.equal(out.mcp[0].enabled, false);
  assert.ok(out.unsupported.some(u => u.includes("hooks")));
  assert.ok(out.unsupported.some(u => u.includes("hooks/pre_tool.sh")));
  assert.ok(out.unsupported.some(u => u.includes("scripts/helper.py")));

  const agy = normalizePluginFile(
    JSON.stringify({
      name: "agy-kit",
      sidecars: [{ name: "daemon" }],
      rules: [{ name: "style", content: "Keep files small." }],
      mcpServers: { local: { command: "python3", args: ["srv.py"] } },
    }),
    "plugin.json",
  );
  assert.equal(agy.sourceFormat, "antigravity");
  assert.equal(agy.skills.length, 1);
  assert.equal(agy.skills[0].name, "rule:style");
  assert.equal(agy.mcp.length, 1);
  assert.ok(agy.unsupported.some(u => u.includes("sidecars")));
});

test("portableOptions strips Basic password, OAuth/Bearer token, env and headers", () => {
  const exported = portableOptions({
    ...DEFAULT_OPTIONS,
    mcp: [
      {
        id: "m1",
        name: "Private MCP",
        transport: "http",
        url: "https://mcp.internal/rpc",
        authType: "basic",
        authUsername: "alice",
        authPassword: "super-secret-password",
        authToken: "oauth-secret-token",
        headers: { Authorization: "Bearer xyz" },
        env: { SECRET: "123" },
        enabled: true,
      },
    ],
  });
  const srv = exported.mcp![0];
  assert.equal(srv.enabled, false);
  assert.equal("authPassword" in srv, false);
  assert.equal("authToken" in srv, false);
  assert.equal("headers" in srv, false);
  assert.equal("env" in srv, false);
  assert.equal(srv.authUsername, "alice");
});

test("autoApproveReadOnly allows only read-only workspace tools and always prompts for mutating/shell tools", async () => {
  const prevWin = (globalThis as any).window;
  const desc = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const values = new Map<string, string>([
    ["q.options.v1", JSON.stringify({ ...DEFAULT_OPTIONS, autoApproveReadOnly: true })],
  ]);
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: (k: string) => values.get(k) || null,
      setItem: (k: string, v: string) => values.set(k, v),
      removeItem: (k: string) => values.delete(k),
    },
  });
  (globalThis as any).window = { dispatchEvent: () => {} };
  try {
    let prompts = 0;
    let pending: any;
    const show = (p: any) => { pending = p; if (p) prompts++; };

    for (const ro of ["read_file", "find_files", "search_files", "file_info", "git_status", "git_diff", "list_directory"]) {
      assert.ok(READ_ONLY_TOOLS.has(ro));
      const decision = await askApproval(ro, {}, "/ws", new AbortController().signal, show);
      assert.equal(decision, "once");
    }
    assert.equal(prompts, 0);

    for (const mut of ["edit_file", "write_file", "move_file", "delete_file", "run_shell", "fetch_url", "MCP s1/tool"]) {
      const p = askApproval(mut, {}, "/ws", new AbortController().signal, show);
      assert.ok(pending);
      pending.decide("deny");
      assert.equal(await p, "deny");
    }
    assert.equal(prompts, 7);
    assert.ok(WORKSPACE_TOOLS.some(t => t.function.name === "find_files"));
    assert.ok(WORKSPACE_TOOLS.some(t => t.function.name === "git_diff"));
    assert.ok(WORKSPACE_TOOLS.some(t => t.function.name === "move_file"));
  } finally {
    if (desc) Object.defineProperty(globalThis, "localStorage", desc);
    else delete (globalThis as any).localStorage;
    if (prevWin === undefined) delete (globalThis as any).window;
    else (globalThis as any).window = prevWin;
  }
});
