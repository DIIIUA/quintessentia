/**
 * Pure declarative normalizer for Quintessentia, Claude Code, Codex, and Antigravity
 * plugin manifests, skills, rules, and MCP configurations.
 * Never executes any hooks, scripts, or binaries; imported servers & skills always start disabled.
 */
import { McpServer, Skill, uid } from "./options";

export type PluginSourceFormat =
  | "quintessentia-v1"
  | "claude"
  | "codex"
  | "antigravity"
  | "mcp-json"
  | "skill-md";

export interface NormalizedPlugin {
  sourceFormat: PluginSourceFormat;
  name: string;
  skills: Skill[];
  mcp: McpServer[];
  unsupported: string[];
  warnings: string[];
}

export interface PluginDirScan {
  root: string;
  name: string;
  files: { path: string; content: string }[];
  unsupported_paths: string[];
}

function normalizeMcpEntry(raw: any, fallbackName: string, warnings: string[]): McpServer | null {
  if (!raw || typeof raw !== "object") return null;
  const command = typeof raw.command === "string" && raw.command.trim() ? raw.command.trim() : undefined;
  const url = typeof raw.url === "string" && raw.url.trim()
    ? raw.url.trim()
    : typeof raw.serverUrl === "string" && raw.serverUrl.trim()
      ? raw.serverUrl.trim()
      : typeof raw.httpUrl === "string" && raw.httpUrl.trim()
        ? raw.httpUrl.trim()
        : undefined;
  if (!command && !url) {
    warnings.push(`Skipped MCP entry "${fallbackName}": missing command and url.`);
    return null;
  }
  const rawType = String(raw.transport || raw.type || "").toLowerCase();
  const transport: "stdio" | "http" =
    rawType === "stdio" ? "stdio" :
    rawType === "http" || rawType === "sse" || rawType === "streamable-http" || (!command && !!url) ? "http" :
    "stdio";
  if (rawType === "sse") {
    warnings.push(`MCP "${fallbackName}": legacy SSE transport normalized to HTTP Streamable/SSE; verify endpoint compatibility.`);
  }
  const args = Array.isArray(raw.args) ? raw.args.map((x: unknown) => String(x)) : undefined;
  const env = raw.env && typeof raw.env === "object" && !Array.isArray(raw.env)
    ? Object.fromEntries(Object.entries(raw.env).map(([k, v]) => [k, String(v)]))
    : undefined;
  const headersRaw = raw.headers || raw.http_headers || raw.httpHeaders;
  const headers = headersRaw && typeof headersRaw === "object" && !Array.isArray(headersRaw)
    ? Object.fromEntries(Object.entries(headersRaw).map(([k, v]) => [k, String(v)]))
    : undefined;
  const authType =
    raw.authType === "basic" || raw.authType === "bearer" || raw.authType === "oauth" || raw.authType === "none"
      ? raw.authType
      : raw.auth?.type === "oauth" || raw.oauth
        ? "oauth"
        : raw.auth?.type === "basic"
          ? "basic"
          : undefined;
  if (typeof raw.bearer_token_env_var === "string" && raw.bearer_token_env_var.trim()) {
    warnings.push(`MCP "${fallbackName}": references env var ${raw.bearer_token_env_var}; configure Bearer/OAuth auth in Workbench before connecting.`);
  }
  if (raw.disabled === true) {
    warnings.push(`MCP "${fallbackName}": marked disabled in source config (imported disconnected).`);
  }
  return {
    id: uid(),
    name: String(raw.name || fallbackName || command || url),
    transport,
    ...(command ? { command } : {}),
    ...(args && args.length ? { args } : {}),
    ...(url ? { url } : {}),
    ...(env && Object.keys(env).length ? { env } : {}),
    ...(headers && Object.keys(headers).length ? { headers } : {}),
    ...(typeof raw.cwd === "string" && raw.cwd.trim() ? { cwd: raw.cwd.trim() } : {}),
    ...(authType ? { authType } : {}),
    ...(typeof raw.oauth?.clientId === "string" ? { oauthClientId: raw.oauth.clientId } : {}),
    ...(typeof raw.oauth?.scope === "string" ? { oauthScope: raw.oauth.scope } : {}),
    enabled: false,
  };
}

function extractMcpServersFromObject(obj: any, warnings: string[]): McpServer[] {
  const out: McpServer[] = [];
  const maps = [obj?.mcpServers, obj?.mcp_servers, obj?.mcp?.servers];
  for (const map of maps) {
    if (map && typeof map === "object" && !Array.isArray(map)) {
      for (const [name, entry] of Object.entries(map)) {
        const s = normalizeMcpEntry(entry, name, warnings);
        if (s) out.push(s);
      }
    }
  }
  if (Array.isArray(obj?.mcp)) {
    for (const entry of obj.mcp) {
      const s = normalizeMcpEntry(entry, String(entry?.name || "mcp"), warnings);
      if (s) out.push(s);
    }
  }
  return out;
}

function extractSkillNameFromFrontmatter(content: string, fallback: string): string {
  const m = content.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  if (m) {
    const nm = m[1].match(/^name:\s*["']?([^"'\r\n]+)["']?\s*$/m);
    if (nm && nm[1].trim()) return nm[1].trim();
  }
  return fallback;
}

/** Minimal safe declarative parser for Codex `config.toml` (`[mcp_servers.<name>]` tables). */
export function parseCodexToml(text: string): {
  mcp: McpServer[];
  unsupported: string[];
  warnings: string[];
} {
  const servers: Record<string, any> = {};
  const unsupportedSet = new Set<string>();
  const warnings: string[] = [];
  let section = "";

  const parseTomlValue = (raw: string): any => {
    const v = raw.trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
      return v.slice(1, -1).replace(/\\"/g, '"').replace(/\\\\/g, "\\");
    }
    if (v === "true") return true;
    if (v === "false") return false;
    if (/^-?\d+(\.\d+)?$/.test(v)) return Number(v);
    if (v.startsWith("[") && v.endsWith("]")) {
      const inner = v.slice(1, -1).trim();
      if (!inner) return [];
      const items: string[] = [];
      let cur = "";
      let quote: string | null = null;
      for (let i = 0; i < inner.length; i++) {
        const ch = inner[i];
        if (quote) {
          if (ch === "\\" && i + 1 < inner.length) { cur += inner[++i]; continue; }
          if (ch === quote) quote = null;
          else cur += ch;
        } else if (ch === '"' || ch === "'") {
          quote = ch;
        } else if (ch === ",") {
          if (cur.trim()) items.push(cur.trim());
          cur = "";
        } else {
          cur += ch;
        }
      }
      if (cur.trim()) items.push(cur.trim());
      return items;
    }
    return v;
  };

  for (const rawLine of text.split(/\r?\n/)) {
    const stripped = rawLine.replace(/^\s+/, "");
    if (!stripped || stripped.startsWith("#")) continue;
    const secMatch = stripped.match(/^\[([^\]]+)\]/);
    if (secMatch) {
      section = secMatch[1].trim();
      if (section.startsWith("mcp_servers.")) {
        const rest = section.slice("mcp_servers.".length);
        const parts = rest.split(".").map(p => p.replace(/^["']|["']$/g, ""));
        const name = parts[0];
        if (name && !servers[name]) servers[name] = {};
      } else if (section && !section.startsWith("mcp_servers")) {
        unsupportedSet.add(`TOML section [${section}] (Codex runtime policy/profile — not imported)`);
      }
      continue;
    }
    const kv = stripped.match(/^([A-Za-z0-9_.-]+|"[^"]+")\s*=\s*(.+)$/);
    if (!kv) continue;
    const key = kv[1].replace(/^"|"$/g, "");
    // Strip trailing inline comment outside quotes
    let valPart = kv[2];
    let inQ: string | null = null;
    for (let i = 0; i < valPart.length; i++) {
      const ch = valPart[i];
      if (inQ) {
        if (ch === "\\") { i++; continue; }
        if (ch === inQ) inQ = null;
      } else if (ch === '"' || ch === "'") {
        inQ = ch;
      } else if (ch === "#") {
        valPart = valPart.slice(0, i);
        break;
      }
    }
    const val = parseTomlValue(valPart);
    if (section.startsWith("mcp_servers.")) {
      const parts = section.slice("mcp_servers.".length).split(".").map(p => p.replace(/^["']|["']$/g, ""));
      const name = parts[0];
      if (!name) continue;
      if (!servers[name]) servers[name] = {};
      if (parts.length === 1) {
        servers[name][key] = val;
      } else if (parts[1] === "env") {
        servers[name].env = { ...(servers[name].env || {}), [key]: String(val) };
      } else if (parts[1] === "http_headers" || parts[1] === "headers") {
        servers[name].headers = { ...(servers[name].headers || {}), [key]: String(val) };
      } else {
        unsupportedSet.add(`Codex MCP sub-table [${section}]`);
      }
    } else if (!section && ["sandbox_mode", "approval_policy", "model", "shell_environment_policy"].includes(key)) {
      unsupportedSet.add(`Codex setting "${key}" (host-specific policy — skipped)`);
    }
  }

  const mcp: McpServer[] = [];
  for (const [name, entry] of Object.entries(servers)) {
    const s = normalizeMcpEntry(entry, name, warnings);
    if (s) mcp.push(s);
  }
  return { mcp, unsupported: [...unsupportedSet], warnings };
}

export function normalizePluginFile(content: string, fileName: string): NormalizedPlugin {
  const low = fileName.toLowerCase();
  const unsupported: string[] = [];
  const warnings: string[] = [];

  if (low.endsWith(".toml")) {
    const parsed = parseCodexToml(content);
    return {
      sourceFormat: "codex",
      name: fileName,
      skills: [],
      mcp: parsed.mcp,
      unsupported: parsed.unsupported,
      warnings: parsed.warnings,
    };
  }

  if (low.endsWith(".md") || low.endsWith(".txt")) {
    const name = extractSkillNameFromFrontmatter(content, fileName.replace(/\.(md|txt)$/i, ""));
    return {
      sourceFormat: "skill-md",
      name,
      skills: [{ id: uid(), name, content, enabled: false }],
      mcp: [],
      unsupported: [],
      warnings: [],
    };
  }

  const parsed = JSON.parse(content);
  if (!parsed || typeof parsed !== "object") {
    throw new Error("Configuration must be a JSON object or array");
  }

  // 1. Native Quintessentia plugin v1
  if (parsed.format === "quintessentia-plugin-v1") {
    const skills: Skill[] = (parsed.skills || []).map((skill: any) => {
      if (typeof skill?.name !== "string" || typeof skill?.content !== "string") {
        throw new Error("Invalid skill in quintessentia-plugin-v1");
      }
      return { id: uid(), name: skill.name, content: skill.content, enabled: false };
    });
    const mcp = extractMcpServersFromObject(parsed, warnings);
    return { sourceFormat: "quintessentia-v1", name: String(parsed.name || fileName), skills, mcp, unsupported, warnings };
  }

  // 2. Detect Claude / Antigravity / Codex JSON manifests vs bare MCP JSON
  const isAntigravity = Boolean(
    parsed.antigravity || parsed.sidecars || parsed.mcpApps || parsed.rules ||
    (typeof parsed.schema === "string" && parsed.schema.includes("antigravity")) ||
    low.includes("antigravity")
  );
  const isClaude = Boolean(
    parsed.commands || parsed.hooks || parsed.agents || parsed.outputStyles ||
    low.includes("claude") || (typeof parsed.name === "string" && (parsed.skills || parsed.mcpServers))
  );

  // Flag unsupported executable / runtime-specific fields explicitly (NEVER execute them!)
  for (const field of ["hooks", "scripts", "sidecars", "mcpApps", "subagents", "agents", "outputStyles", "slashCommands", "binaries", "keybindings", "sandbox"]) {
    if (parsed[field] !== undefined) {
      unsupported.push(`Field "${field}" is not supported by Quintessentia declarative import (not executed).`);
    }
  }

  const skills: Skill[] = [];
  if (Array.isArray(parsed.skills)) {
    for (const sk of parsed.skills) {
      if (typeof sk === "string") {
        warnings.push(`Skill path reference "${sk}" requires folder import ("Import plugin folder") to read SKILL.md.`);
      } else if (sk && typeof sk.name === "string" && typeof sk.content === "string") {
        skills.push({ id: uid(), name: sk.name, content: sk.content, enabled: false });
      }
    }
  }
  if (Array.isArray(parsed.rules)) {
    for (const r of parsed.rules) {
      if (r && typeof r.content === "string") {
        skills.push({ id: uid(), name: `rule:${r.name || "rule"}`, content: r.content, enabled: false });
      } else if (typeof r === "string") {
        warnings.push(`Rule path reference "${r}" requires folder import to load markdown content.`);
      }
    }
  }

  let mcp: McpServer[] = extractMcpServersFromObject(parsed, warnings);
  if (!mcp.length && (Array.isArray(parsed) || parsed.command || parsed.url)) {
    const arr = Array.isArray(parsed) ? parsed : [parsed];
    for (const item of arr) {
      const s = normalizeMcpEntry(item, String(item?.name || fileName), warnings);
      if (s) mcp.push(s);
    }
  }

  const sourceFormat: PluginSourceFormat = isAntigravity
    ? "antigravity"
    : isClaude
      ? "claude"
      : "mcp-json";

  return {
    sourceFormat,
    name: String(parsed.name || fileName),
    skills,
    mcp,
    unsupported,
    warnings,
  };
}

export function normalizePluginDirectory(scan: PluginDirScan): NormalizedPlugin {
  const skills: Skill[] = [];
  const mcp: McpServer[] = [];
  const unsupported: string[] = [];
  const warnings: string[] = [];
  let detected: PluginSourceFormat = "antigravity";
  let pluginName = scan.name || "plugin";

  const hasPath = (pred: (low: string) => boolean) => scan.files.some(f => pred(f.path.toLowerCase()));
  if (hasPath(p => p === "quintessentia-plugin.json")) detected = "quintessentia-v1";
  else if (hasPath(p => p === ".claude-plugin/plugin.json" || p === "claude.md")) detected = "claude";
  else if (hasPath(p => p === "config.toml" || p === "agents.md")) detected = "codex";
  else if (hasPath(p => p === "plugin.json" || p === "mcp_config.json" || p.startsWith("rules/"))) detected = "antigravity";

  for (const file of scan.files) {
    const low = file.path.toLowerCase();
    try {
      if (low.endsWith(".json") || low.endsWith(".toml")) {
        const sub = normalizePluginFile(file.content, file.path);
        if (sub.name && sub.name !== file.path) pluginName = sub.name;
        skills.push(...sub.skills);
        mcp.push(...sub.mcp);
        unsupported.push(...sub.unsupported.map(u => `${file.path}: ${u}`));
        warnings.push(...sub.warnings);
      } else if (low.endsWith("/skill.md") || low === "skill.md") {
        const parts = file.path.split("/");
        const fallback = parts.length >= 2 ? parts[parts.length - 2] : pluginName;
        const name = extractSkillNameFromFrontmatter(file.content, fallback);
        skills.push({ id: uid(), name, content: file.content, source: `${scan.root}/${file.path}`, enabled: false });
      } else if (low === "agents.md" || low === "claude.md") {
        skills.push({
          id: uid(),
          name: `${pluginName}/${file.path}`,
          content: file.content,
          source: `${scan.root}/${file.path}`,
          enabled: false,
        });
      } else if (low.startsWith("rules/") && low.endsWith(".md")) {
        const base = file.path.slice("rules/".length).replace(/\.md$/i, "");
        skills.push({
          id: uid(),
          name: `rule:${base}`,
          content: file.content,
          source: `${scan.root}/${file.path}`,
          enabled: false,
        });
      } else if (low.startsWith("commands/") && low.endsWith(".md")) {
        const base = file.path.slice("commands/".length).replace(/\.md$/i, "");
        skills.push({
          id: uid(),
          name: `command:${base}`,
          content: file.content,
          source: `${scan.root}/${file.path}`,
          enabled: false,
        });
        warnings.push(`Slash command "${file.path}" imported as a declarative skill (interactive slash trigger not emulated).`);
      }
    } catch (error: any) {
      warnings.push(`Skipped malformed ${file.path}: ${String(error?.message || error)}`);
    }
  }

  for (const p of scan.unsupported_paths) {
    unsupported.push(`Executable/runtime file skipped (not executed): ${p}`);
  }

  return {
    sourceFormat: detected,
    name: pluginName,
    skills,
    mcp,
    unsupported,
    warnings,
  };
}
