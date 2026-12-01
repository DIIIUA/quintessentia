import { test } from "node:test";
import assert from "node:assert/strict";
import { groupGgufVariants, listRepoWeights, parseHfRef } from "../src/hfVariants";

test("Hugging Face references keep repo, revision and an explicitly chosen GGUF file", () => {
  assert.deepEqual(parseHfRef("https://huggingface.co/bartowski/HuggingFaceTB_SmolLM3-3B-GGUF"), {
    repo: "bartowski/HuggingFaceTB_SmolLM3-3B-GGUF", revision: undefined, file: undefined,
  });
  assert.deepEqual(parseHfRef("https://huggingface.co/o/m/resolve/main/sub/m-IQ3_XXS.gguf?download=true"), {
    repo: "o/m", revision: "main", file: "sub/m-IQ3_XXS.gguf",
  });
  assert.deepEqual(parseHfRef("https://huggingface.co/o/m/tree/dev"), { repo: "o/m", revision: "dev", file: undefined });
  assert.deepEqual(parseHfRef("o/m::m-Q4_K_M.gguf"), { repo: "o/m", revision: undefined, file: "m-Q4_K_M.gguf" });
  assert.equal(parseHfRef("https://example.com/o/m"), null);
  assert.equal(parseHfRef("C:\\models\\local"), null);
});

test("Split GGUF parts form one variant named by its first part, smallest variant first", () => {
  const variants = groupGgufVariants([
    { path: "README.md", size: 10 },
    { path: "m-Q4_K_M.gguf", size: 300 },
    { path: "m-IQ3_XXS.gguf", size: 200 },
    { path: "BF16/m-BF16-00002-of-00002.gguf", size: 500 },
    { path: "BF16/m-BF16-00001-of-00002.gguf", size: 600 },
  ]);
  assert.deepEqual(variants, [
    { file: "m-IQ3_XXS.gguf", parts: 1, bytes: 200 },
    { file: "m-Q4_K_M.gguf", parts: 1, bytes: 300 },
    { file: "BF16/m-BF16-00001-of-00002.gguf", parts: 2, bytes: 1100 },
  ]);
});

test("Repository listing follows Hub pagination and reports safetensors checkpoints", async () => {
  const urls: string[] = [];
  const pages: Record<string, { body: unknown; link?: string }> = {
    "https://huggingface.co/api/models/o/m/tree/main?recursive=true": {
      body: [{ type: "directory", path: "BF16" }, { type: "file", path: "m-Q4.gguf", size: 4 }],
      link: '<https://huggingface.co/api/models/o/m/tree/main?recursive=true&cursor=2>; rel="next"',
    },
    "https://huggingface.co/api/models/o/m/tree/main?recursive=true&cursor=2": {
      body: [{ type: "file", path: "m-Q6.gguf", size: 6 }],
    },
  };
  const fetcher = (async (url: string) => {
    urls.push(url);
    const page = pages[url];
    return new Response(JSON.stringify(page.body), { status: 200, headers: page.link ? { link: page.link } : {} });
  }) as unknown as typeof fetch;
  const weights = await listRepoWeights({ repo: "o/m" }, fetcher);
  assert.equal(urls.length, 2);
  assert.equal(weights.safetensors, false);
  assert.deepEqual(weights.variants.map((v) => v.file), ["m-Q4.gguf", "m-Q6.gguf"]);

  const missing = (async () => new Response("{}", { status: 404 })) as unknown as typeof fetch;
  await assert.rejects(listRepoWeights({ repo: "o/missing" }, missing), /HTTP 404/);
});
