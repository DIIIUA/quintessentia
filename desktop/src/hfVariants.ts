import { httpFetch } from "./transport";

/** A Hugging Face model reference as the engine's `download` command reads it. */
export interface HfRef {
  repo: string;
  revision?: string;
  file?: string;
}

/** One downloadable GGUF variant; split parts are named by their first part and fetched together. */
export interface GgufVariant {
  file: string;
  parts: number;
  bytes: number;
}

export interface RepoWeights {
  repo: string;
  revision: string;
  safetensors: boolean;
  variants: GgufVariant[];
}

const REPO = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/;
const SPLIT = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i;

/** Mirrors quintessentia_cli/model_reference.py closely enough to know repo, revision and chosen file. */
export function parseHfRef(value: string): HfRef | null {
  const text = value.trim();
  let repo: string;
  let revision: string | undefined;
  let file: string | undefined;
  if (text.includes("://")) {
    let url: URL;
    try { url = new URL(text); } catch { return null; }
    if (!["huggingface.co", "www.huggingface.co"].includes(url.hostname)) return null;
    const parts = url.pathname.replace(/^\/+|\/+$/g, "").split("/").map(decodeURIComponent);
    if (parts.length < 2) return null;
    repo = parts.slice(0, 2).join("/");
    if (parts.length > 2) {
      if (parts.length < 4 || !["tree", "blob", "resolve"].includes(parts[2])) return null;
      revision = parts[3];
      const leaf = parts.slice(4).join("/");
      if (parts[2] !== "tree" && leaf.toLowerCase().endsWith(".gguf")) file = leaf;
    }
  } else {
    const at = text.indexOf("::");
    repo = at >= 0 ? text.slice(0, at) : text;
    if (at >= 0) file = text.slice(at + 2) || undefined;
  }
  return REPO.test(repo) ? { repo, revision, file } : null;
}

/** Groups repository files into GGUF variants, sorted from smallest to largest. */
export function groupGgufVariants(entries: { path: string; size?: number }[]): GgufVariant[] {
  const groups = new Map<string, GgufVariant>();
  for (const entry of entries) {
    if (!entry.path.toLowerCase().endsWith(".gguf")) continue;
    const split = SPLIT.exec(entry.path);
    const key = split ? `${split[1]}-00001-of-${split[3]}.gguf` : entry.path;
    const group = groups.get(key) ?? { file: key, parts: 0, bytes: 0 };
    group.parts += 1;
    group.bytes += entry.size ?? 0;
    groups.set(key, group);
  }
  return [...groups.values()].sort((a, b) => a.bytes - b.bytes || a.file.localeCompare(b.file));
}

/** Lists a repository's weights through the public Hub API (no engine process needed). */
export async function listRepoWeights(ref: HfRef, fetcher: typeof fetch = httpFetch, timeoutMs = 15000): Promise<RepoWeights> {
  const revision = ref.revision || "main";
  let url: string | null =
    `https://huggingface.co/api/models/${ref.repo}/tree/${encodeURIComponent(revision)}?recursive=true`;
  const entries: { type?: string; path: string; size?: number }[] = [];
  for (let page = 0; url && page < 20; page += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let response: Response;
    try {
      response = await fetcher(url, { signal: controller.signal, headers: { Accept: "application/json" } });
    } finally {
      clearTimeout(timer);
    }
    if (!response.ok) throw new Error(`Hugging Face answered HTTP ${response.status} for ${ref.repo}`);
    const body = await response.json();
    if (!Array.isArray(body)) throw new Error(`Unexpected Hugging Face answer for ${ref.repo}`);
    entries.push(...body.filter((entry: any) => entry && entry.type !== "directory" && typeof entry.path === "string"));
    const next = /<([^>]+)>;\s*rel="next"/.exec(response.headers.get("link") || "");
    url = next ? next[1] : null;
  }
  return {
    repo: ref.repo,
    revision,
    safetensors: entries.some((entry) => entry.path.endsWith(".safetensors")),
    variants: groupGgufVariants(entries),
  };
}
