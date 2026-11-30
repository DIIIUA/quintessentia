import { test } from "node:test";
import assert from "node:assert/strict";
import { DEFAULT_CONFIG } from "../src/config";
import { loadModels, localModelsSnapshot } from "../src/useLocalModels";

test("An old catalog request cannot overwrite models from the newly selected engine", async () => {
  const previous = (globalThis as any).window;
  const pending: Record<string, (value: any) => void> = {};
  (globalThis as any).window = { __TAURI_INTERNALS__: { invoke: async (_command: string, args: any) => new Promise(resolve => { pending[args.args.root] = resolve; }) } };
  try {
    const first = loadModels({ ...DEFAULT_CONFIG, launch_mode: "native", quintessentia_root: "/old-engine" });
    const second = loadModels({ ...DEFAULT_CONFIG, launch_mode: "native", quintessentia_root: "/new-engine" });
    pending["/new-engine"]({ code: 0, stdout: JSON.stringify([{ name: "new-model", path: "/new/model", status: "available" }]), stderr: "", timed_out: false });
    await second;
    assert.equal(localModelsSnapshot().list[0].name, "new-model");
    pending["/old-engine"]({ code: 0, stdout: JSON.stringify([{ name: "old-model", path: "/old/model", status: "available" }]), stderr: "", timed_out: false });
    await first;
    assert.equal(localModelsSnapshot().list[0].name, "new-model");
    assert.equal(localModelsSnapshot().status, "ok");
  } finally { if (previous === undefined) delete (globalThis as any).window; else (globalThis as any).window = previous; }
});
