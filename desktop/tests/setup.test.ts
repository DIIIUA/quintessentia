import { test } from "node:test";
import assert from "node:assert/strict";
import { DEFAULT_CONFIG } from "../src/config";
import { adoptSetup, engineRoute, launchMode } from "../src/setupConfig";
import { SetupResult } from "../src/native";

const result: SetupResult = { root: "/home/test/engine", python: "/home/test/engine/.venv/bin/python", modelsDir: "/models", backend: "cuda", version: "2.4.0", engineSha256: "abc", torch: "2.14.1", transformers: "5.24.0", cuda: true, mode: "wsl", wslDistro: "Ubuntu" };
test("Verified WSL setup retains user tuning and uses its exact interpreter", () => {
  const cfg = { ...DEFAULT_CONFIG, model: "my-model", port: 8999, python_path: "C:\\custom\\python.exe" };
  const adopted = adoptSetup(cfg, result, "wsl", "Ubuntu");
  assert.equal(adopted.wsl_repo, result.root); assert.equal(adopted.wsl_python, result.python);
  assert.equal(adopted.wsl_models_dir, result.modelsDir);
  assert.equal(adopted.python_path, cfg.python_path); assert.equal(adopted.port, 8999); assert.equal(adopted.model, "my-model");
});
test("Native CPU installation is selected without changing the WSL configuration", () => {
  const adopted = adoptSetup(DEFAULT_CONFIG, { ...result, backend: "cpu", cuda: false }, "native", "");
  assert.equal(adopted.launch_mode, "native"); assert.equal(adopted.device, "cpu");
  assert.equal(adopted.python_path, result.python); assert.equal(adopted.quintessentia_root, result.root);
  assert.equal(adopted.wsl_repo, DEFAULT_CONFIG.wsl_repo);
  assert.equal(adopted.native_models_dir, result.modelsDir);
});

test("Auto on Windows runs a configured Windows engine instead of WSL; explicit choices win", () => {
  const nativeInstall = adoptSetup(DEFAULT_CONFIG, { ...result, root: "C:\Q\engine", python: "C:\Q\engine\.venv\Scripts\python.exe" }, "native", "");
  const auto = { ...nativeInstall, launch_mode: "" as const };
  assert.equal(launchMode(auto, true), "native");
  assert.deepEqual(engineRoute(auto, true), { mode: "native", wslDistro: "", wslRepo: "~/quintessentia", root: "C:\Q\engine", python: "C:\Q\engine\.venv\Scripts\python.exe" });
  assert.equal(launchMode(DEFAULT_CONFIG, true), "wsl");
  assert.equal(launchMode(DEFAULT_CONFIG, false), "native");
  const both = { ...auto, wsl_python: "/home/u/engine/.venv/bin/python" };
  assert.equal(launchMode(both, true), "wsl");
  assert.equal(engineRoute(both, true).python, both.wsl_python);
  assert.equal(launchMode({ ...auto, launch_mode: "wsl" }, true), "wsl");
  assert.equal(launchMode({ ...both, launch_mode: "native" }, true), "native");
});
