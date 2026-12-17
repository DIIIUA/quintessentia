# Changelog

## 2.7.0 — 2026-12-17

- **Selective Develop.** Original remains the default. Develop uses the native prefill path and can ask the same model to reconsider a conflicting prediction for supported constraints. Set `QUINTESSENTIA_DEVELOP_TRANSFER=weighted` for the previous Develop behavior.
- **Optional review.** Added experimental short-answer checks and incremental review, both off by default. They can add latency and introduce errors. See [scope and controls](guides/ENGINE_REFERENCE.md#original-and-develop).
- **Context diagnostics.** Decode metrics report how much offloaded KV data the engine requests again. These counters describe logical copies and do not measure physical PCIe bandwidth.

## 2.6.1 — 2026-12-15

- **Desktop monitor.** The live panel now has a dedicated row across the bottom of all eight screens, including offline setup. It stays in the window at every interface scale (90%, 100%, 110% and 125%). The navigation and page scroll above the panel. Changing tabs keeps the live counters visible.
- **Scope.** Desktop layout only. Inference, model files and server settings are unchanged.

## 2.6.0 — 2026-12-15

- **Develop.** Track the direction, order and strength of earlier evidence through local and higher-level decisions. The tensor and fused CUDA paths share the representation. A new request separates the history used by attention from the beginning of the current decision process. Pause and resume preserve the relevant boundary.
- **Verified values, experimental Python API.** Stateless greedy calls can submit one prefill value to a trusted local verifier. Only explicit confirmation ends decoding early. Ordinary generation continues after rejection. The first output row is the default for this option. Earlier layer readouts are available for comparison. [Contract and limitations](guides/VERIFIED_OUTCOME.md) · [Описание на русском](guides/VERIFIED_OUTCOME_RU.md).
- **Scope.** Chat defaults and trained weights are unchanged. Internal agreement alone does not establish correctness. No general shortcut for free-form answers or reasoning is enabled.

## 2.5.0 — 2026-12-14

- **Shared decision rule.** Forecast delivery and Develop now use the same recursive comparison with independent measurements. A witnessed disagreement can create another level of review. Per-block statistics distinguish evidence from actual changes in decisions. Hardware measurements stay within the delivery planner.

- **Generation.** Original remains the default. Experimental Develop can change the residual stream before the next decoder block. It evaluates two directions, learns when to borrow lower-layer evidence and reviews that choice on later positions. Trained weights stay fixed. Only verified positions count towards the next turn.
- **Context.** Prefix reuse and pause/resume check the generation mode. Compaction runs in isolation. Stream handling covers split reasoning markers and interrupted summaries. KV capacity accounts for placement units, restore space and RAM-backed temporary files.
- **Execution.** Delivery feedback can run in active, shadow or off mode independently of Develop. Short contiguous BF16 windows have a fused CUDA path. Develop uses ordered passes where overlapping execution cannot preserve the evidence order.
- **Numerical stability.** Both Develop implementations compare the improvement over zero movement directly using double-precision dot products. This keeps small differences from disappearing when the movement has a large unrelated component.
- **Validation.** Added CPU contract coverage for packet storage, cleanup, graph windows and context boundaries. The [ablation](benchmarks/develop_hierarchy.py) tests whether the review affects logits. Improvements in reasoning or speed on trained checkpoints remain unproven.
- Upgrading from 2.4.6 also includes the desktop and engine changes recorded under the 2.4.7 draft below.

## 2.4.7 — 2026-12-12

- **Q1 engine acceleration, MoE Disk L3 & `PoolExhausted` recovery:** unified packed weight packets (`packed_pkt`), single-DMA pinned layer slabs with persistent Q1 shells, auto-attached self-cleaning `Q1DiskL3Cache` for MoE experts (`0` in-session re-carves), and `SegmentedHybridMTPGraphRunner` for native MTP hybrids (lifting `Qwen3.5-9B` decode throughput into the `70–102 tok/s` band on RTX 3060 Ti). Transient `PoolExhausted` inside `_forward_step` no longer bricks the engine into permanent `_failed = True`; fixed RAM pool KV offloading reserves I/O headroom and adopts parked KV backing buffers zero-copy on unpark.
- **3-tier self-cleaning Disk L3 KV cache (`VRAM → Host RAM → Temp SSD`) & 8192 context-limit fix:** added `quintessentia_cli/kv_disk_l3.py` (`TempDiskKVL3Store`, `DiskKVLayerFile`, per-token symmetric INT8 quantization with `cos > 0.9998`, Linux `POSIX_FADV_DONTNEED` page-cache hygiene, shared single-layer host staging, and guaranteed cleanup on `reset()` / `close()` / `atexit` plus dead-PID orphan sweep). Fixed `calibrate_hardware_limits()` warm-up and `compute_runtime_limits()` / `plan_kv_cache()` adaptive chunk accounting so tight 8 GB cards report full hybrid/disk-offload context (e.g. `106K+` instead of collapsing to the `8192` floor).
- **Desktop IDE Agent tools, MCP Auth (Basic / Bearer / OAuth 2.0 PKCE) & Plugin Importer (Windows and Linux):**
  - **Workspace tools:** line-sliced `read_file` (up to 16 MiB), recursive `list_directory`, glob/case-insensitive `search_files`, `find_files`, `file_info`, `move_file`, read-only `git_status` / `git_diff`, `autoApproveReadOnly`, colored `edit_file` diff preview, live `agent-output` stream, plan progress bar, workspace explorer, and trash restore.
  - **MCP & Plugins:** HTTP Basic, Bearer, and browser OAuth 2.0 PKCE (RFC 9728/8414 discovery + RFC 7591 dynamic registration + loopback callback) plus a declarative Claude Code / OpenAI Codex `config.toml` / Antigravity / Quintessentia v1 plugin importer.
- **Desktop UI polish:** fixed full-height viewport rendering under non-1.0 `ui_scale` (no bottom black bar), removed right-edge text clipping in the bottom `.sb-live` telemetry widget, and added live `CONTEXT` display for external (`⇄`) client requests.

## 2.4.6 — 2026-12-07

- **Low-VRAM hybrid KV + MTP rowwise rollback fix:** `capture_cache_snapshot` now preserves the full instance state and exact sequence-sliced `keys` / `values` views (clearing transient GPU staging buffers on `PinnedOffloadedDynamicLayer`) for `PreallocatedGPUDynamicLayer` and `PinnedOffloadedDynamicLayer`, while retaining the fast `.crop()` path for `restore_cache_snapshot`. Fixes `AttributeError: 'PreallocatedGPUDynamicLayer' object has no attribute '_seq_len'` during `RowwiseVerification.restore()` when running partial layer residency or pooled CPU KV caches without modifying `src/` inference math.
- **Host RAM pool & WSL2 memory / commit protection:** `plan_pool` derives WSL2 memory budgets from the Linux guest VM allocation (`guest_total` / `guest_available`) while protecting Windows host commit headroom before and during 90% WDDM CUDA startup reservation so page-locking cannot exhaust Windows commit (`0x800705AF` / WebView2 black screen). Added a Desktop **WSL memory & fast-SSD swap** card (`.wslconfig` `memory=`, `swap=`, `swapFile=`) on Windows.
- **Advisory server doctor preflight & truthful live telemetry:** `serve` runs an advisory, non-blocking doctor preflight (`--no-doctor-preflight` to skip) exposed in `/api/info` (`doctor_preflight`) and the Server / Diagnostics tabs. Startup `calibrate_hardware_limits` runs inside a `calibration_scope` (`warmup=True`, turn counter preserved, clean reset to `READY`), and `lan_server` writes `request_id` and `client_id` directly to per-port `live_telemetry_<port>.json` so aborted or fast local turns never appear as phantom external requests. Engine `status_snapshot()` also surfaces `failed` / `failure_reason` as a red **engine error** badge if the runtime ever enters a fail-closed state.
- **Desktop workspace, security & Windows WDDM diagnostics (Windows and Linux):**
  - **Chat & engine controls:** live composer **Think** toggle (`enable_thinking`), per-turn **Max tokens** input, header **Q1 `K=1..K_loaded`** selector plus **Auto-KL** button (`POST /api/q1`), **Continue** action when generation stops at token limit (`finish_reason === "length"`), **Resume queue** button after error/stop, and **Reset KV cache** (`POST /api/reset`) in Monitor.
  - **Windows WDDM per-process VRAM detection:** `gpu_processes` supplements NVML with direct Win32 `pdh.dll` `\GPU Process Memory(*)\Dedicated Usage` queries (~2 ms, zero child processes) so consumer GeForce GPUs under WDDM report background VRAM hogs (both when stopped and when partial layer residency is active).
  - **Process, storage & network hardening:** OS-native single-instance wakeup (Win32 mutex/event on Windows, Unix domain socket on Linux), tray **Stop engine (free VRAM)** action, persistent rotating `engine-last.log` / `engine-prev.log`, guarded local model folder deletion, non-waking WSL status checks (`wsl.exe --list --running`) for port/LAN probes, quote-free elevated `fix_portproxy` with best-effort inbound firewall rule, SSRF private/loopback IP blocking on agent `fetch_url`, MCP `stderr` diagnostics & dead-child reconnect cleanup, orphan cleanup to `trash/` on backup restore with 7-day auto-prune and manual **Empty trash**, `QuotaExceededError` overflow protection for options, and unified toast notifications replacing raw browser `alert()` / `confirm()`.

## 2.4.5 — 2026-12-02

- Reasoning stays out of the answer for models whose chat template leaves `<think>` to the model (SmolLM3 with `/think`: the prompt ends at `assistant\n` and the model opens the block itself). The engine expected the block to be opened by the prompt, so the whole reasoning, tags included, arrived as the answer. The engine's stream splitter now moves a leading model-opened `<think>…</think>` block into `reasoning_content`, also when the tag is split across tokens; `<think>` later in an answer stays ordinary text. This applies to the Desktop chat, the LAN web chat and `ask`.
- Desktop chat: the Reasoning block is folded by default and shows "Reasoning · thinking…" while the model thinks, so only the answer is in view. The app also splits a leading `<think>` block itself, so older engines and chats saved before this release show the answer only.
- Small interface fixes:
  - **Workbench agent limits:** fields no longer overlap (a 220 px field minimum overflowed 180 px grid columns).
  - **Chat header:** at the minimum window width the controls wrap instead of shrinking the chat title to two letters. The Quote button uses the regular button style.
  - **Server tab:** the engine card says "running outside the app" when an external engine answers, instead of "not running".
  - **Agent panel:** step, tool-call and token counts read correctly in Russian, and stop reasons are translated.
  - **Russian interface:** it consistently uses the formal «вы».
  - **Models tab:** the "Runs in" line reads cleanly.

## 2.4.4 — 2026-12-01

- Desktop on Windows: the WSL and Windows engines keep separate model libraries, so a model downloaded by one was invisible to the other and the Models tab showed "No models found". The Models tab now has a section for the other engine's models: on request it lists them, and **Copy here** copies a model folder into this engine's library with live progress, leaving the original in place. The list is asked only on request, so a Windows session does not boot WSL by itself.
- New engine command `import-model SOURCE [--name NAME]`: copies a model folder into this engine's library through a hidden temporary folder (an unfinished copy never appears in the list), skips the Hub's `.cache` and `*.incomplete` files, and refuses a name that is already in the library. Windows engines read WSL folders through `\\wsl.localhost\<distro>\…`; WSL engines read Windows folders through `/mnt/<drive>/…`.
- Downloads and copies wait while First launch is installing an engine, so a model goes into the new engine's library instead of the previous one.
- A launch-rule test now uses real Windows paths (its strings had lost their backslashes).

## 2.4.3 — 2026-12-01

- Desktop on Windows: a Windows engine installed on First launch is now the engine every tab uses. Installing did not change the launch target; only the separate "Use this engine" button did, and the "auto" target meant WSL on Windows. So after a Windows installation the Models tab, the model list and the server could still run through WSL (the job ended with exit code 1 on a laptop without a working WSL).
- A finished installation started on First launch is adopted at once. "Auto" on Windows now picks a configured Windows engine and WSL only when no Windows engine is configured or a WSL interpreter is; an explicit Server → Advanced → Run in choice still wins.
- All tabs (Server, Models, Doctor, LAN access, First launch, model list) use one launch rule. First launch no longer sends a Windows Python path to WSL. The Models tab shows where its jobs run.

## 2.4.2 — 2026-12-01

- Downloads: a Hugging Face repository with several GGUF quantizations no longer leaves an empty model folder. A new download first lists the repository and stops before creating anything when the repository is unreachable or no GGUF file was chosen; the message names the variants and the GGUF file field.
- Desktop Models screen: a repository link without a chosen file is checked against the Hub first. When it holds several GGUF variants, the screen lists them with their sizes (split parts counted as one variant) and downloads the one you pick. Direct `.gguf` links and safetensors repositories start as before.
- Download progress: the engine now writes one live line with the bytes on disk, the total and the speed. The Hub shows its byte bars only on a terminal, so the Desktop job panel used to show only a file counter that stood still on a multi-GB file.

## 2.4.1 — 2026-12-01

- Desktop (Windows and Linux): the chat, Models, Monitor and Server screens can reach a local engine again. The HTTP permission allowed only `http://**` and `https://**`, which tauri-plugin-http 2.9 matches on the default port only, so `http://127.0.0.1:8787/api/info` was rejected with "url not allowed on the configured scope". Explicit `http://*:*` and `https://*:*` entries are added, with a regression test.

## 2.4.0 — 2026-11-30

- Preserve the original checked Linux bootstrap inside a non-ELF resource envelope: AppImage's bundler must not patch its bytes. The native supervisor verifies and restores the executable before first launch.

- Desktop first launch installs this release's checked engine and managed Python 3.12, with Windows/WSL/Linux, CPU/CUDA, a shared model library, optional test-model download and a bounded generation check. Existing engines remain selectable. Installation needs internet for dependencies, keeps system Python/drivers unchanged, and supports cancellation/retry with persistent logs.
- Engine stability: protect asynchronous expert DMA sources, keep one exact expert operator across cold/hot caches, preserve primary exceptions and memory ownership, and retain physical RAM/VRAM safeguards. Shared native expert arenas use bounded blocks; optional cache failures do not skip model work.
- Windows CUDA: choose the paired canonical NVRTC/builtins DLLs and launch batched residual kernels through the driver when the optional Linux C extension is absent. Reusable arena views remain writable across inference scopes; pooled CPU KV supports new Transformers cache argument names. Commit samples have unique revisions independent of clock resolution.
- Preserve bidirectional Q1 depth auto-fit and separate KL calibration. Calibration now uses scheduled layer delivery and restores precision on failure. Changing depth invalidates incompatible KV/recurrent state while preserving token history. Original-model fidelity remains a separate measurement.
- Correct the benchmark's initial session capture; distinguish final answers from reasoning-only output. Job logs have per-run cursors, preserve Windows CRLF/UTF-8 and update after fast cached jobs. Catalog refresh ignores obsolete responses after engine changes. Inspecting WSL distributions does not boot Linux for a native Windows session.
- Launch all 45 provided checkpoints: 39 generate tokens in three requests, six explicitly rejected. The short census alone gives 38 visible-answer checkpoints; longer server checks and independent source-fidelity metrics are reported separately. No universal architecture, lossless MTP or local-vision guarantee.
- Add independent original-source quality measurements, current EN/RU model matrices, installation guides and release validation. The full generative mirror remains shadow-only; BLOOM still has a documented fidelity limitation. See benchmarks/RELEASE_2_4_0.md and its Russian counterpart for measured scope.

- Desktop tool approval initially focuses Deny. Explicit Always allow remains available, including for shell tools, at the user's choice; the shell label no longer suggests that the working directory is a sandbox. Existing saved grants retain their behavior. Added dialog and persistent shell-approval regression checks.
- Redesigned English/Russian project homepage with current Desktop screenshots, download links, engine overview and bounded original-reference results. Detailed CLI documentation moved to `guides/ENGINE_REFERENCE.md`.

## 2.3.0 — 2026-11-29

- Windows/Linux Desktop: streamed chat, supervised WSL/native engine launch, model/download/prepare controls, GPU monitor and shared engine settings.
- Agent loop with goal/plan, budgets, explicit tool approvals, durable journal and interruption review. MCP stdio/HTTP, selected skills and declarative plugin packs; no automatic execution on import.
- Vision-provider attachments, ComfyUI workflows, STT/TTS configuration, folders/archive/bulk operations, numbered branches, backups, presets, chat model switch, quote/search, request timeout/log, high contrast and tray notifications. External media services and system integrations require configuration; installer builds do not certify every integration.
- Engine/Desktop contract: cached lazy GPU probe on Windows/Linux/WSL, advertised LAN host, authenticated HUD, exact SSE token counters, calibration, Harmony reasoning/final channels. Per-port telemetry replaces the shared-file collision; plaintext answer previews are opt-in.
- Integrates post-2.2.0 engine work: measured cache budgets, reusable host RAM pool, shared VRAM storage and prefetch corrections, memory-pressure handling, MTP/graph diagnostics and quality-reference protocol. Original-model quality and acceleration consistency remain separate tests. Historical speed figures are not new benchmarks.
- Support and independent-original evidence: see MODEL_SUPPORT.md and QUALITY_REFERENCE_PROTOCOL_RU.md. No blanket claim that every model or precision has passed. Native Windows GPU inference and all external Desktop providers were not re-benchmarked for this release.
- Release validation corrections: reject unusable page-only auto RAM grants before model loading; retain strict manual pool requests. Fix LAN-beacon shutdown races. Cancel media requests/downloads promptly and remove incomplete files, including task teardown; stopping speech prevents late audio playback.

## 2.2.0 — 2026-11-27

### Bilingual English & Russian CLI, Interactive TUI & Web UI
- **Button-driven zero-dependency Interactive TUI (`quintessentia_cli/tui.py` — `quint`, `quint menu` / `ui` / `tui`):**
  - Cross-platform raw single-key navigation (`msvcrt` + VT100 on Windows; unbuffered POSIX `os.read` PTY escape-sequence parser on Linux/WSL 2 fixing ConPTY split-arrow sequences).
  - Live searchable local model picker, quick presets (`auto`, `auto_kl`, `quality`, `balanced`, `speed`, `bf16`, `custom`), full Q1 controls (`--q1-planes`, `--cube-root-bits`, `--lm-head-planes`, `--min/max-q1-planes`, `--q1-kl-target`, `--no-auto-fit-q1`), persistent `cli_config.json`, and one-key launch of Chat, LAN Server, Benchmark, Doctor, and Hugging Face Download.
- **Full English & Russian (`EN / RU`) localization (`quintessentia_cli/i18n.py`, `cli.py`, `tui.py`, `lan_server.py`):**
  - Global `--lang en|ru` flag (before or after any subcommand, including `--help`), `QUINTESSENTIA_LANG=en|ru`, saved `cli_config.json` preference, and automatic OS locale detection.
  - Instant one-keypress **`[L]`** toggle and top-row **`Language / Язык`** selector in the TUI, `/lang en|ru` slash command in `quint chat`, localized LAN server console hotkeys/messages, and an **`EN / RU`** switcher button in the built-in LAN Web UI (`localStorage` + `/api/info` `"language"`).

### Resident Q1 Native MTP Acceleration (up to 1.91× speedup on 9B BF16)
- **Native GGUF NextN/MTP extraction & GPU-resident MTP head (`quintessentia_cli/model_source.py`, `src/native_mtp.py`):**
  - Extracts `blk.<layers>.nextn.*` weights (`eh_proj`, `enorm`, `hnorm`, `shared_head_norm`, and `mtp.layers.0.*`) directly from GGUF checkpoints (`Qwythos-9B-v2-MTP-BF16` `blk.32.*`) with zero-centered RMSNorm handling and raised 512 MiB default MTP head budget.
- **Two-stage zero-SMEM SWAR `__dp4a` multi-row (`M=2..4`) Q1 CUDA kernels (`src/quintessentia_q1_cube_nvrtc.py`):**
  - Splits Phase-1 FWHT + INT8 quantization (`ideal_q1_fwht_quant_i8_f32`) from zero-SMEM L1 `__ldg` register-only SWAR `__dp4a` multi-row GEMV (`ideal_q1_popc10_mr_gemv_f32`) with a zero-alloc `ctypes` argument cache, while keeping `M=1` on bank-conflict-free 10-bit `popc10_r2`.
- **Fused multi-row Q1 DeltaNet & zero-replay speculative rollback (`quintessentia_cli/unified_runtime.py`, `src/general_speculation.py`, `quintessentia_cli/thought_buffer.py`):**
  - Added `fused_deltanet_q1_multirow`, `install_q1_qwen35_fast_decode_unifications`, `HybridSpecSnapshotManager` zero-replay slots, fast direct-clone linear-attention cache snapshot/restore, raised default `--max-drafts 3`, and enabled automatic native MTP on resident `q1_cubes` (`doctor` reports `MTP head: weights present, on`).
  - Verified on RTX 3060 Ti 8 GB (`Qwythos-9B-v2-MTP-BF16`, `k=5`, 256 tokens greedy): **`21.17 tok/s`** (MTP off) → **`30.82 tok/s`** (`d=2`) → **`33.70 tok/s`** (auto-MTP `d=3`, `75.7%` accept, `0` replays, bit-exact `256/256` match — **1.91×** vs 2.1.0 `17.61 tok/s`).

### 80B-A3B `qwen3_next` GGUF Fix & Verification on 8 GB VRAM
- **Fixed `qwen3_next` GGUF SSM head ordering (`quintessentia_cli/gguf_arch_registry.py`):**
  - Removed erroneous `TiledToGroupedRows` / `TiledToGroupedInputs` transforms on `qwen3_next` `A_log`, `dt_bias`, `conv1d.weight`, and `out_proj.weight` (unlike `qwen35`, `qwen3next` GGUFs preserve Hugging Face grouped `[16, 2]` head order across all 6 SSM tensors).
  - Verified live on **`Huihui-Qwen3-Next-80B-A3B-Instruct-abliterated.i1-Q4_K_M`** (`46 GiB`, 48 layers, 512 experts/layer = `24,576` experts) on an 8 GB RTX 3060 Ti: boots in **`4.82 s`** with all 48 trunk layers resident and generates coherently in **`5.38–5.93 GiB` VRAM** (**`2.61 / 2.50 tok/s`**, `kv2_hit=182`, `8.96–14.53%` experts carved on demand, `0` OOM).

### Disk-Backed Token Ledger, Live 0-ms Q1 Controls & Resizable Live HUD
- **Two-layer persistent Token Ledger & context compaction (`quintessentia_cli/token_ledger.py`, `unified_runtime.py`, `tool_calling.py`, `lan_server.py`):**
  - Append-only `ledger.jsonl` archive + atomic `active_window.json` slice bound by tokenizer SHA-256 fingerprint for deterministic 100% retokenization across restarts, `.strip()` whitespace differences, `<think>` stripping, and mid-chat edits (`partial_turn_prefix` + pure-attention KV truncation).
  - Non-destructive epoch compaction via `/compact <summary>` in `quint chat` and `POST /api/compact`, incremental turn suffix fallback for base checkpoints without `chat_template`, and preserving explicit `<tool_call>` blocks even on unknown tool names.
- **Live 0-ms Q1 precision switching, KL calibration & `--rssf on|off` ablation (`unified_runtime.py`, `lan_server.py`, `src/rssf_dynamic_operators.py`):**
  - Switch active `q1_planes` on the fly in 0 ms via `/k <1..loaded>`, LAN console hotkeys `1..9`, Web UI buttons, or `POST /api/q1`; auto-calibrate smallest `k` within a KL budget via `--q1-kl-target` (`calibrate_q1_planes_by_kl`) without modifying `embed_tokens`.
  - Added clean process-level `--rssf on|off` (`QUINTESSENTIA_RSSF`) ablation switch across all active RSSF/Volterra/FDS scales (`M0–M8` + `KV`).
- **Resizable Desktop Live HUD & console lifecycle binding (`quintessentia_cli/hud/`, `live_hud_beacon.py`, `cli.py`):**
  - Uniform vector-scaled resizable WPF HUD (`CanResize`, `MinWidth=440`, `MinHeight=414`, persisted geometry), clean Windows-native host RAM & branding without misleading WSL2 labels, expanded 8,000-char answer / 4,000-char thinking scrollable preview, and automatic `console_owner_alive.flag` heartbeat so HUD closes cleanly when its parent CLI/TUI console exits.
  - Added interactive LAN server console hotkeys (`[M/Q/Esc]` stop & return to menu, `[O]` open Web UI, `[H]` Desktop HUD, `[1..9]` live Q1 `K`) and raised default `--max-request-bytes` to 16 MiB.

### Verified test results & Cycle-1 Audit (RTX 3060 Ti 8 GB, WSL 2 ext4 & Windows Native)
- **Historical 2.2.0 WSL 2 & Windows baselines (pre-audit, needs WSL+GPU re-verification after post-2.2.0 edits):**
  - Windows Native `.venv` (CUDA + CPU): **84 passed, 1 skipped** (POSIX PTY skip) across 10 core suites (`0` failed).
  - WSL 2 (CUDA + CPU): **223 / 223** passing across 19 core release suites (`test_tui_and_q1_controls`, `test_token_ledger`, `test_v21_fixes`, `test_cli_lan`, `test_rssf_dynamic_operators`, `test_tool_calling`, `test_lan_server_cancel`, `test_vram_plan`, `test_gguf_tokenizer_types`, `test_context_budget`, `test_binary_halving_q1`, `test_mirror_scales_v4`, `test_q1_cube_engine`, `test_general_speculation`, `test_speculation_joint`, `test_thought_buffer`, `test_session_state`, `test_download_preparation`, `test_model_management`); pre-audit WSL 2 census `460 passed, 10 skipped` (`untested_needs_wsl_gpu` for post-2.2.0 working tree).
- **Cycle-1 Audit & Hardening (2026-11-28, Windows CPU-safe baseline before Phase-2 code fixes):**
  - **Repository file inventory (`D:\Quintessentia Storage\Quintessentia`, excluding runtime caches/models):** `55` files in `src/` (`54` `.py` + `src/native/quintessentia_fused_quant.cu`), `24` files in `quintessentia_cli/` (`21` `.py` + `3` HUD assets), `52` `.py` files in `tests/` (`conftest.py` + `51` `test_*.py`), and `1` root `quintessentia.py` (**`128` `.py` files** in `compileall` scope; **`137` `.py` files** including `8` in `benchmarks/` and `1` in `scripts/`).
  - **Windows CPU-safe baseline (`CUDA_VISIBLE_DEVICES=""` + `PYTORCH_NVML_BASED_CUDA_CHECK=1`, `-B -p no:cacheprovider`):** Run 1b `39 passed, 3 skipped`; Run 2a `196 passed, 1 failed` (`test_stanok_contour.py:712` latency threshold `7.754 ms` vs `< 5.0 ms`), `90 skipped`; Run 2b `37 passed, 7 skipped, 4 deselected`; `13` CUDA/NVRTC suites and `2` LAN-server suites excluded on CPU-only Windows (`PeakVRAM = 0.0 MB`).
  - **Wave 1 launcher, CI & isolation hardening:** added `QUINTESSENTIA_TOKEN_LEDGER_DIR` isolation in runtime/tests/CI (`.github/workflows/cpu-contract.yml`), enforced LF/CRLF policy in `.gitattributes`, converted `Start_Quintessentia.cmd` to native Windows CRLF without hardcoded Ubuntu paths, removed personal paths from `quint` and `launch_quintessentia_ui.sh` (strictly LF without BOM), cleaned Cycle-1 `sessions/` test leak, and updated documentation (`README.md`, `MODEL_SUPPORT.md`, `CHANGELOG.md`, `HANDOFF_SOL_6_1_RU.md`).
  - **Static & EOL checks (Wave 1 scope):** `PyYAML` `yaml.safe_load` on `.github/workflows/cpu-contract.yml` passed; byte-exact EOL/BOM verified on `.gitattributes`, `.github/workflows/cpu-contract.yml`, `launch_quintessentia_ui.sh`, `quint` (strict LF, no BOM) and `Start_Quintessentia.cmd` (strict CRLF, no BOM); `*.ps1 text eol=lf` in `.gitattributes` preserves `quintessentia_hud.ps1` LF + UTF-8 BOM.

## 2.1.0 — 2026-11-26

### Unified 4-layer solver-free multi-scale balance (M0–M8 + KV + Prefill/Turn)
- **Complete 4-layer balance operators (`src/rssf_dynamic_operators.py`):**
  - Layer 1: O(1) solver-free 8-pair force balance ($\Delta_3$-margin, scale-invariant across MB and GB regimes).
  - Layer 2: Energy-conserving Volterra archive (`VolterraFDSMonitor`) tracking memory integral and drift.
  - Layer 3: Fluctuation-Dissipation balance ($\dot{E} - \lambda\dot{S}$) distinguishing calm expansion from genuine drift/overload.
  - Layer 4: Explicit `StrategyCollapse` flags (`loss_of_archive`, `scale_break`, `regime_overload`, `non_conservative_drift`).
- **Wired across every runtime scale with strict V4 isolation preserved:**
  - `M0/M5b` (`src/binary_halving_q1.py`, `src/mirror_scales_v4.py`), `M1` load balancing, `M2` region pool breathing, `M3` cold/post-prefill warmup latency drift, `M4` depth coverage/scar balance, `M6` probability-path survivors (`src/survivor_probability_path.py`), `M7` speculative depth gating, `M8` zero-sync tensor thought-buffer balance (`quintessentia_cli/thought_buffer.py`), hybrid `KV` VRAM/pinned-RAM placement (`quintessentia_cli/kv_offload.py`), and `unified_runtime.py` prefill chunk damping & turn lifecycle telemetry.
- **Bidirectional mirror-balance Q1 depth auto-fit (`auto_fit_q1_planes`):**
  - Retains whole-plane step-down (`5 -> 4 -> 3`) when large weights exceed VRAM, and adds automatic step-up refinement (`5 -> 6..8`) when a compact dense checkpoint fits inside `<= 35%` of available VRAM budget (leaving `>= 65%` headroom for KV cache), eliminating low-bit degradation on outlier-heavy small models (`BLOOM-560m` improved from gibberish at `k=5` to `31.1 tok/s` clean English at `k=8`).

### Universal architecture expansion & bug fixes (39 / 45 present checkpoints passing 3x suite)
- **4 newly unlocked checkpoints & formats:**
  - **`MiniCPM3-4B-MLA` (`minicpm3` GGUF):** native MLA config mapping (`q_lora_rank`, `kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`), accurate compressed MLA `kv_bytes_per_token` planning (fitting **62/62 layers resident** in 2.94 GiB VRAM), and asymmetric `dk != dv` support across `PreallocatedGPUDynamicLayer`, `PinnedOffloadedDynamicLayer`, and `_SharedGPUStagingPool` (`quintessentia_cli/kv_offload.py`).
  - **`BitNet-b1.58-2B` (`TQ2_0` and `I2_S`):** added `bitnet` and `bitnet-b1.58` GGUF architecture mappings (`attn_sub_norm`, `ffn_sub_norm`, `LlamaRopeReversePermute`) plus native **`GGML_TYPE_I2_S` (type 36)** 128-element interleaved ternary decoder with per-tensor trailing float32 scale (`quintessentia_cli/gguf_reader.py`, `quintessentia_cli/model_source.py`).
  - **`Qwen2-VL-2B-Instruct-AWQ`:** unwraps `qwen2_vl` / `qwen2_5_vl` pure-text 1D-mRoPE-equivalent backbone directly onto native `Qwen2` CausalLM (`21.2 tok/s`, `kv2_hit=39`, 1.67 GiB VRAM).
- **Universal GGUF & runtime bug fixes:**
  - **Interleaved RoPE reverse-permutation (`quintessentia_cli/gguf_arch_registry.py`):** extended `LlamaRopeReversePermute` to `granite`, `granitemoe`, `granitehybrid`, `smollm3`, `bitnet`, and `bitnet-b1.58`, and registered `"refact"` pre-tokenizer regex — fixing garbled `SmolLM3-3B` and stuttering `Granite-3.3-2B` into clean factual and structured outputs.
  - **Universal chat-template EOT stop tokens (`quintessentia_cli/unified_runtime.py`, `src/general_speculation.py`):** `_resolve_effective_eos_ids` automatically stops on chat-template turn terminators (`<|end|>`, `<end_of_turn>`, `<|END_RESPONSE|>`, `<|eot_id|>`, `<|im_end|>`, `<|return|>`) while protecting Harmony multi-channel `<|end|>` separators (`GPT-OSS-20B`). Eliminates leaked stop tags in `Phi-4-mini`, `Gemma-2`, and `Command-R7B`.
  - **Hybrid SSM/conv session unpark (`quintessentia_cli/unified_runtime.py`):** safely initializes `None` slots and restores `conv_kernel_size` in `QuintessentiaKVPrefixSession.unpark_to_gpu`, fixing multi-turn Run 2 crashes on `Zamba2-1.2B` (`kv2_hit=31`).
  - **Safe rejection of custom `auto_map` checkpoints (`quintessentia_cli/model_source.py`):** passes `trust_remote_code=False` and rejects unregistered `auto_map` architectures (`rwkv7`, `internlm2`) with `UnsupportedModelError` instead of triggering an interactive EOF `sys.exit(0)`.

### Desktop Live HUD Widget (Windows Native & WSL 2) & CLI upgrades
- **Bundled `Quintessentia Live HUD` (`quintessentia_cli/hud/` & `quintessentia_cli/live_hud_beacon.py`):**
  - Zero-dependency NVML + Win32 `GlobalMemoryStatusEx` + Win32 `GetSystemTimes` + `vmmemWSL` telemetry backend supporting both **Windows Native** (including CPU-only safe mode) and **WSL 2**, with PCIe wrap-glitch and micro-burst `peak_tok_s` filtering and automatic peak reset on model switch.
  - Polished dark WPF widget (`660×580`) with non-clipping KPI cards, dark thin scrollbar, `×` close button, right-click menu, truthful `WIN native` vs `WSL2` badge, `HOST CPU LOAD` bar when WSL 2 is idle, live **`BALANCE + KV`** strip (`d3` margin, `KV` GPU/RAM layers & promotions, active scales `M0..M8`, archive/scale-break alert badges), and instant stop via `stop_hud.flag` + `hud_ui.pid`.
- **CLI & Web UI upgrades (`quintessentia_cli/cli.py`, `quint.cmd`, `quintessentia_cli/lan_server.py`):**
  - Fixed `NameError: os is not defined` in `launch_desktop_hud` and added automatic local staging (`%USERPROFILE%\.quintessentia\hud`) when launching from WSL 2.
  - Added `quint hud --stop | --status | --install-desktop`, `quint bench --runs N`, piped `stdin` support for `quint ask`, `/balance` and `/hud` slash commands in `quint chat`, UTF-8 `-X utf8 -u` in `quint.cmd`, and live `KV` / `Balance` telemetry badges in the LAN Web UI and console summary.

### Verified hardware & test results (RTX 3060 Ti 8 GB, WSL 2 ext4 & Windows Native)
- **39 / 45** present checkpoints passed isolated **3-turn** execution (`R1` cold factual, `R2` KV/SSM continuation, `R3` post-reset structured) with **0 OOM, 0 timeouts, and 0 crashes**: `Qwythos-9B-BF16` **18.9 tok/s** (`5.86 GiB`, `kv2_hit=62`; `60K` decode `13.06 tok/s`, `80K` `10.17 tok/s`), `Qwen3.6-35B-A3B` **3.3 tok/s** (+73% vs 2.0.0, `5.40 GiB`), `Command-R-7B` **19.8 tok/s**, `MiniCPM3-4B-MLA` **6.7 tok/s** (`62/62` resident), `BitNet-b1.58-2B` **12.3–17.0 tok/s**, `Qwen2-VL-2B-AWQ` **21.2 tok/s**, `Zamba2-1.2B` **17.1 tok/s**, `LFM2-350M` **48.2 tok/s**, `GPT-2` **106.3 tok/s**. See [MODEL_SUPPORT.md](MODEL_SUPPORT.md) and [benchmarks/model_support_2_1_0.json](benchmarks/model_support_2_1_0.json).
- **194 / 194** `pytest` passing across 17 CUDA/CPU suites in WSL 2 plus Windows native regression verification (`test_v21_fixes`, `test_vram_plan`, `test_cli_lan`, `test_rssf_dynamic_operators`, `test_tool_calling`, `test_lan_server_cancel`, `test_gguf_tokenizer_types`, `test_context_budget`).

## 2.0.0 — 2026-11-24

### Pure Q1 Cubes V4 as default CUDA runtime
- **Default `--weight-format auto` promoted to pure `Q1` cubes V4 (`q1_cubes`, `k=5`, `root_bits=8`) on CUDA:** covers dense models, hybrid SSM/Attention models, and small/large MoE checkpoints automatically. `--feedback-mode off`, explicit `--weight-format q1|q2|q4|q6|q8|bf16`, and `--device cpu` opt-outs remain fully intact.
- **High-throughput self-contained NVRTC Q1 CUDA kernels:**
  - Bank-conflict-free `POPC10` 2-row-per-warp GEMV (`Kernel #6-R2`, batched MoE `Kernel #6c`, and `ideal_q1_popc10_r2`) plus cached native C-launcher dispatch (`_fast_k6`).
  - Single-pass CUDA Ballot Q1 carving (`Kernel #7`, >200× faster than Python-loop carving), GPU Sinkhorn scaling without large temporary FP32 buffers, and chunked pure-Q1 `lm_head` carving for large vocabularies (saving >1.1 GiB VRAM on 248k-vocab models).
  - Adaptive V4 GPU/host/disk streaming breather (`M1` load dispatcher + `M2` CUDA-event region pool + prefix-pinned host cache + `ext4` disk L3 cache with Linux `O_DIRECT` / `POSIX_FADV_DONTNEED`) replacing the rigid 3-slot conveyor ring in V4.
- **Complete V4 subsystem stack (M0–M8) & CLI ergonomics:**
  - Isolated V4 runtime components covering trunk carving, load balancing, region pooling, cold/post-prefill warmup, adaptive depth, probability-path tracking, speculative verification, and thought-buffer retention.
  - One-button launchers (`./quint` on Linux/WSL 2, `quint.cmd` / `quintessentia.cmd` on Windows), `--mode default|custom` generation profiles with GPU anti-loop sampling, and updated `doctor`, `chat`, `prepare`, `download`, and LAN server passport/UI reporting active backend/format and `--q1-planes 1..16`.

### Universal architecture & format expansion (37 / 47 checkpoints verified)
- **Hugging Face loaders (`quintessentia_cli/model_source.py`, `hf_quantized_source.py`, `src/binary_halving_q1.py`):**
  - Native `Conv1D` Q1 support (`GPT-2`: 74.31 tok/s, +30% over BF16).
  - Universal `resolve_decoder_layers` and module-level `_tied_weights_keys` sharing (`Mamba`, `Mamba2`, `Zamba2`).
  - Native packed HF **MXFP4** MoE expert streaming (`gpt-oss-20b-MXFP4` running in 3.8 GiB VRAM).
  - Direct HF **bitsandbytes 8-bit (`SCB`)** decoding without requiring `bitsandbytes` (`RecurrentGemma-2B-8bit`).
- **GGUF hybrid & SSM support (`quintessentia_cli/gguf_arch_registry.py`, `model_source.py`):**
  - Added SSM config mapping, trailing singleton squeeze for 2D `ssm_a`/`ssm_d`, `head_dim` resolution, and virtual `#cat0:` merging of split shared-MLP `gate`/`up` tensors (`Falcon-H1-0.5B`, `Granite-4.0-tiny-hybrid`).
- **`transformers 5.x` recurrent cache contract (`src/quintessentia_integrated.py`):**
  - Added native `cache` parameter handling and `_setup_cache` initialization for architectures whose forward does not return `past_key_values` (`RecurrentGemma`), plus `model.final_norm.weight` / `model.norm_f.weight` norm resolution.
- **Linux / WSL 2 NVRTC compatibility:** automatic discovery of PyTorch-bundled `libnvrtc.so*` and `libnvrtc-builtins.so*` on Linux alongside Windows CUDA support.

### Verified hardware & test results (RTX 3060 Ti 8 GB, WSL 2 ext4)
- **37 / 47** checkpoints passing end-to-end 2-turn chat on pure Q1 cubes V4 across **26 `model_type` families**: `Qwythos-9B-BF16` **19.91 tok/s** (32/32 resident, 6.0 GiB VRAM), `Command-R-7B` **15.68 tok/s**, `Llama-3.2-1B` **39.79 tok/s**, `GPT-2` **74.31 tok/s**, `Zamba2-1.2B` **14.22 tok/s**, `RecurrentGemma-2B-8bit` **15.89 tok/s**, `Qwen3.6-35B-A3B` **1.91 tok/s** (5.5 GiB VRAM), `gpt-oss-20b-MXFP4` **0.85 tok/s** (3.8 GiB VRAM). See [MODEL_SUPPORT.md](MODEL_SUPPORT.md).
- **99 / 99** `pytest` passing across core V4, Q1, CLI, download/preparation, quantized-source, and VRAM-plan suites in WSL 2.

## 1.2.0 — 2026-11-18

- Add a numbered local model catalog, selection by number/name/path, Hugging Face
  page/file links, managed downloads into a chosen directory and `prepare`.
  Downloads verify a finite first forward and automatic runtime packing by default;
  complete local snapshots can be reused offline. Split GGUF selection is explicit.
- Keep help/catalog independent of Torch initialization. Register external model
  directories, isolate revisions and retain partial downloads for retry.
- Use the lower CUDA/NVML startup free-memory reading for the GPU matched by UUID;
  expose counter/fallback diagnostics in status and doctor. Live two-process testing
  caught and corrected a Windows accounting discrepancy. This is startup sampling,
  not continuous global memory rebalancing.
- Add a fresh local roster census and a controlled resident/half/full-streaming
  comparison. Llama1B Q6 medians: 30.55 / 11.98 / 7.34 tok/s, warm RAM cache,
  MTP off; all 24 output hashes matched across two pressure settings. See
  `MODEL_SUPPORT.md` and `benchmarks/RELEASE_1_2_0.md` for results and limits.

### Common CPU/GPU execution

- Keep the streamed CPU graph running without CUDA or when GPU preparation fails;
  retire partially adopted GPU layers at a forward boundary without losing live cache.
- Add `--device cpu` / `device="cpu"` and CPU-aware doctor/session parking. Keep GPU
  preparation diagnostics visible; do not retry failed preparation on every token.
- Defer the unused CPU-start staging arena; retain its geometry until GPU transfers
  need real buffers, rather than reserving three complete layer-sized RAM slots.
- Release CPU and GPU preparation together; ready devices take work without a forced CPU-first dependency. GPU transfers use a bounded background queue.
- Adopt ready dense layers and their live cache on the same graph, then hand off to
  the existing GPU ring without replaying the prompt. Keep `--no-progressive-start` as a GPU-first reference.
- Carry the original CPU prefill map and probability-anchor values through GPU adoption;
  protect auxiliary probes against a device change and drain preparation on cancellation.
- Add common streamed draft/verify/commit: prompt lookup and an optional bounded native
  Qwen3.5 text MTP head sharing base embeddings/output projection. Verify token rows
  with decode arithmetic under one layer lease; roll back rejected KV/recurrent rows.
- Preserve retained-map preparation during verification; commit only accepted routes.
  Add execution-scoped Granite/OLMoE zero-route exclusions before reads and current-work
  preparation cuts. Probability forecasts cannot suppress nonzero required routes.
- Add `--speculation`, `--mtp-head`, `--mtp-head-budget-mib` and `--[no-]region-pruning`.
  General large-model, arbitrary dense pruning and universal native-MTP coverage remain unverified.

### Memory and probability experiments

- Bound thought-anchor log-odds influence, retain FP32 logits and the complete original probability distribution, and allow explicit input corrections. Lexical alignment remains diagnostic; it no longer verifies notes or triggers stronger-bias retries. Direct recurrent-state mixing is opt-in.
- Reduce dynamic-memory pinned staging to two expert slots, reuse views/layouts, preserve recently used experts during dense-page reclamation, share observed router rows with dispatch, and wake the producer only for missing preparation work. Dynamic placement remains experimental; a general speedup is not established.
- Use bounded positioned reads for HF globals and layer metadata, avoiding whole-shard mappings and the reproduced Windows error 1455. Global staging and physical read sizes obey the configured cap.
- Add a resumable current-model census and paired thought-buffer acceptance probes. See [development evidence](benchmarks/DEVELOPMENT_20261118.md) for scope and results; probability retention is not a semantic-memory certification.

## 1.1.0 — 2026-11-18

- Universal Q4/Q6 packed projections and compatible SwiGLU expert kernels; Q6 is the generic default. Source GGUF and runtime affine formats remain distinct and lossy.
- Bounded adapters for HF FP8 block, AWQ GEMM INT4 and GPTQ INT4; repaired SentencePiece/ByteLevel tokenizer selection and conv/recurrent/sliding session parking.
- Request context admission now checks prompt plus requested output against the planned and declared model limits before prefill or session unpark. LAN clients receive a context-length error instead of entering an oversized generation.
- Experimental shared dynamic weight arena: A owns active work/cache, B prepares a bounded next region, C reserves no payload; dense and expert pages share CUDA reader fences and transfer ownership without extra copies.
- Retained prefill-map prediction now combines normalized initial and recent activity (25%/75%). Actual routing always determines required expert computation.
- Experimental thought-buffer probes now restore complete sliding-window and conv/recurrent state. Unknown state containers fail explicitly; recurrent telemetry no longer counts nonexistent recurrent states. Original probability fields remain preserved. Lexical alignment is not a correctness verifier and reasoning improvements remain unproven.
- Added reproducible small-model benchmarking, a dated 48-checkpoint support matrix, and regression coverage for the combined memory/probability mechanisms. Not all architectures or checkpoints are supported; see `MODEL_SUPPORT.md` and `benchmarks/RELEASE_1_1_0.md`.

Changes accumulated since 1.0.0 (architecture adapters below are implementation coverage, not blanket checkpoint certification):

- Broadened Hugging Face CausalLM and VLM checkpoint support (`quintessentia_cli/model_source.py`, `src/quintessentia_integrated.py`, `src/bounded_memory_manager.py`, `src/gpu_ring_pipeline.py`): unwraps `text_config` from multimodal VLM checkpoints while ignoring vision/audio towers, supports single custom-named `.safetensors` files and all decoder root/norm/head conventions (`model.layers`, `transformer.h`, `gpt_neox.layers`, `model.decoder.layers`, `backbone.layers`, `rwkv.blocks`, `transformer.blocks`), handles Hub leaf renamings (`Mixtral`, `PhiMoE`, `Nemotron-H`, `Ernie-4.5-MoE`), streams 2D per-expert and 3D packed standard/transposed/biased MoE experts (`Qwen3/3.5-MoE`, `Mixtral`, `DeepSeek-V2/V3`, `Llama-4`, `GPT-OSS`, `OLMoE`, `GLM-4-MoE`, `MiniMax-M2`) via positioned reads + VRAM LRU cache, supports variable-shape same-name layer views (`Gemma 4` sliding vs global attention), co-existing parallel mixers (`Falcon-H1`), scaled input embeddings (`Gemma 1–4`), SSM `cache_params` / `RWKV` `state`, and base-model chat-template fallback while keeping `Qwen3.5-9B` on its fast Q4 + MTP path as default.
- Broadened zero-`mmap` GGUF support (`quintessentia_cli/gguf_arch_registry.py`, `quintessentia_cli/model_source.py`) from 3 architectures to 35+ model families (47+ GGUF architecture IDs), added multi-shard split GGUF (`*-00001-of-0000N.gguf`) discovery while ignoring `mmproj*.gguf`, added `Llama`/`DeepSeek` interleaved RoPE Q/K un-permutation, `GPT-2` `Conv1D` 2D transpose, `BLOOM` QKV un-interleaving, `Phi-2` fused QKV virtual row slicing, `Q8_1` and ternary `TQ1_0`/`TQ2_0` block dequantization, and extended pure-GGUF tokenizer building without `gguf` PyPI or sidecar files.
- Multi-turn KV and GatedDeltaNet session prefix reuse (`quintessentia chat` and LAN web chat) now works across BF16 Hugging Face and GGUF checkpoints as well as Q4 Qwen3.5.
- Self-contained NVRTC CUDA kernels (`src/quintessentia_deltanet_nvrtc.py`) accelerate `causal_conv1d_fn`, `causal_conv1d_update`, `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`, and gated/zero-centered `RMSNorm` on Windows and Linux without `causal-conv1d`, `flash-linear-attention`, or Triton, eliminating `transformers` PyTorch reference fallback warnings and multi-kernel `solve_triangular` overhead.
- Coalesced positioned disk reads and batched H2D token/expert routing transfers accelerate MoE multi-token prefill across GGUF and sharded Hugging Face checkpoints.
- LAN server exposes context-window metadata on `GET /v1/models`, `GET /api/v0/models`, `GET /props`, and `GET /api/extra/true_max_context_length` for OpenAI, LM Studio, llama.cpp, and KoboldCPP clients, and logs SSE client disconnects accurately as `cancelled`.
- Cooperative cancellation (`POST /v1/chat/stop`, client disconnect, preemption) now polls at every streamed decoder layer boundary and resets in-flight ring slots cleanly.

## 1.0.0 — 2026-11-14

- Public release: the repository now contains only the program, the CLI and its tests.
- Reads standard Hugging Face shards directly; recommended model `Qwen/Qwen3.5-9B`.
- VRAM modes `normal` and `turbo` replace the fixed `4gb`/`8gb` profiles.
- Fixed CUDA out-of-memory on long prompts: chunked prefill, last-position logits only.
- LAN server: immediate stop (`POST /v1/chat/stop`, closed connections), one generation at a time,
  guaranteed VRAM cleanup, request size limit, rotating log `logs/server.log`.
