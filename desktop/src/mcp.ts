import { invoke } from "@tauri-apps/api/core";
import type { ToolDefinition } from "./api";
import type { McpServer } from "./options";
export interface ConnectedServer { id: string; name: string; protocol: string; tools: any[]; warnings: string[] }
export interface OAuthLoginResult {
  access_token: string;
  refresh_token?: string | null;
  expires_in?: number | null;
  scope?: string | null;
  client_id?: string | null;
  authorization_endpoint?: string;
  token_endpoint?: string;
}
const connected = new Map<string, ConnectedServer>();
export const connections = () => [...connected.values()];
export async function connectMcp(server: McpServer) {
  const result = await invoke<ConnectedServer>("mcp_connect", { config: server });
  connected.set(server.id, result); window.dispatchEvent(new Event("q.mcp")); return result;
}
export async function disconnectMcp(id: string) {
  await invoke("mcp_disconnect", { id }); connected.delete(id); window.dispatchEvent(new Event("q.mcp"));
}
export async function oauthLoginMcp(server: McpServer): Promise<OAuthLoginResult> {
  if (!server.url) throw new Error("MCP URL required for OAuth sign-in");
  return invoke<OAuthLoginResult>("mcp_oauth_login", {
    request: {
      serverId: server.id,
      serverUrl: server.url,
      clientId: server.oauthClientId || null,
      scope: server.oauthScope || null,
      authorizationUrl: server.oauthAuthUrl || null,
      tokenUrl: server.oauthTokenUrl || null,
    },
  });
}
export async function oauthCancelMcp(serverId: string): Promise<void> {
  await invoke("mcp_oauth_cancel", { serverId });
}
export function mcpTools() {
  const bindings = new Map<string, { server_id: string; name: string }>();
  const definitions: ToolDefinition[] = [];
  for (const server of connections()) for (const tool of server.tools) {
    const original = `${server.id}/${tool.name}`;
    let hash = 2166136261; for (let i = 0; i < original.length; i++) hash = Math.imul(hash ^ original.charCodeAt(i), 16777619);
    const name = `mcp_${server.id.replace(/[^a-zA-Z0-9]/g, "").slice(0, 24)}_${(hash >>> 0).toString(16)}_${String(tool.name).replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 20)}`;
    if (bindings.has(name)) throw new Error("MCP tool identifier collision; reconnect with distinct server IDs.");
    bindings.set(name, { server_id: server.id, name: tool.name });
    definitions.push({ type: "function", function: { name, description: `[${server.name}] ${tool.description || tool.name}`, parameters: tool.inputSchema || { type: "object", properties: {} } } });
  }
  return { definitions, bindings };
}
