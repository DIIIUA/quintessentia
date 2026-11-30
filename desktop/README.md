# Quintessentia Desktop

Desktop client and supervised engine launcher for Windows and Linux. Windows defaults to a WSL engine; native Windows is selectable. The same frontend and Rust source are built on both systems.

Download the NSIS `.exe` or MSI on Windows; `.deb`, `.rpm` or AppImage on Linux. Open **First launch** to choose native Windows/WSL/Linux, CPU or CUDA and a model library. The bundled checked engine and uv create an isolated managed Python3.12 environment; no system Python setup is required. Python/packages require internet and several GB for CUDA. Drivers and Windows features are not installed. Models download only after an explicit click. Existing/remote engines remain supported. [Full installation guide](../guides/INSTALLATION.md) · [По-русски](../guides/INSTALLATION_RU.md).

The generation check runs up to32 tokens and records architecture, formats, device and finite output. It is not a quality or larger-checkpoint certificate. A selected model library is shared by listing, downloading and inference, outside versioned environments. Failed installs retain logs/cache for retry; changing CPU/CUDA or OS does not silently select a different interpreter.

## Build and check

```sh
cd desktop
npm ci
npm test
npm run build
python ../installer/build_payload.py --target windows # use linux on Linux
cargo test --locked --manifest-path src-tauri/Cargo.toml --lib
npm run tauri build
```

Rust stable, Node 24+, and Tauri prerequisites are required. Linux needs WebKitGTK 4.1 and AppIndicator development packages; Windows needs MSVC and WebView2. CI builds NSIS/MSI and deb/rpm/AppImage. Local build-debug.cmd and build-linux.sh retain Anton's development setup; CI does not depend on its drive letters.

## Workbench

- Enable the agent, choose a working folder, set step/tool/token/time budgets. Every external call is reviewed with exact arguments. Always-allow grants are scoped to folder/tool and revocable. Shell commands use your account privileges. Workspace file tools reject traversal and symlink escapes; this is not a shell sandbox.
- Journal and plan survive restart. An interrupted running command is never silently repeated: inspect its effects and record the observed result before resuming. Current edited/deleted history takes precedence over saved initial context.
- Import MCP JSON (mcpServers or server objects), review commands, connect explicitly. Supports stdio and Streamable HTTP tool servers, legacy initialization and modern discovery. Configure authentication headers yourself. OAuth discovery, sampling/elicitation and the legacy standalone SSE transport are not implemented.
- Import SKILL.md and enable selected skills. Plugin packs are declarative JSON with format=quintessentia-plugin-v1, skills=[{name,content}] and mcp=[...]. Imports start disabled/disconnected. No downloaded JavaScript is loaded. Exports omit keys, MCP environment/headers and approval grants.
- Image attachments require a configured OpenAI-compatible vision provider. The local text-only runtime rejects images. Vision quality depends on that provider.
- ComfyUI image/video generation accepts API-format workflows. Choose the positive-prompt node/input and optional seed. Negative prompts remain intact. Cancel removes only this client's queued job and does not globally interrupt ComfyUI; already running jobs may finish. Native downloads stream to app-data/artifacts (512 MiB limit).
- Dictate records the microphone after a click and sends it to the configured transcription endpoint. TTS uses a configured speech endpoint or an available system voice. These endpoints are separate from the local text engine.

## Chats and storage

Search within the chat, jump from global search, quote a selection, create numbered branches, select chats, move to folders or archive. AI titles are requested explicitly without preempting generation. Presets retain model/settings/instructions; model changes restart the supervised engine.

Atomic JSON chat files live in app-data/store. Automatic backups keep JSON snapshots in backups; restore validates the snapshot and backs up the current store first. Provider secrets and approval grants are excluded from preference backups. Media artifacts are separate. Browser preview uses localStorage and has no native backups, shell or MCP execution.

The API journal keeps completion metadata for this app session without prompts, credentials or headers; errors link to it. Request timeout is optional, separate from the agent total time budget. High contrast uses a tested 7:1 palette; theme imports allow known hex color fields only. Tray/background notifications are opt-in.

See [FEATURES_FROM_FORGEMIND_RU.md](docs/FEATURES_FROM_FORGEMIND_RU.md) and [release validation](../benchmarks/RELEASE_2_4_0.md) for validation scope. An installer build is not a GPU/model-quality certification.
