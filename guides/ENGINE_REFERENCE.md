# Engine reference

## Original and Develop

`chat` and `serve` default to `--relation-mode original`. Opt in with `--relation-mode develop` or pass `"quintessentia_relation_mode": "develop"` to `/v1/chat/completions`. Repeat the field on tool-result requests when overriding the server default. Tools are supported. Compaction always uses Original. Switching modes invalidates incompatible KV state. A paused turn must resume in its starting mode.

Develop is experimental. It requires a single sequence with at least three distinct, consecutive decoder blocks on one device. Each block after the first two tests two forecasts made from preceding residual movements. It selects a direction using earlier verified positions and evidence available from lower blocks. Over time it compares local selection against borrowing that evidence, then compares local and shared assessments of the borrowing rule. Only a forecast that beats predicting zero change can contribute a transverse residual to the next block. This happens before logits. The trained weights and sampler are unchanged. Generated answers can differ.

See `quintessentia_metrics.relations.history` for accepted and restored positions and the counters `reverse_choices`, `cross_layer_choices` and `review_changed_choices`. These count decisions across blocks. None is a measure of accuracy. For L eligible blocks, a reusable prefix needs L × (8 + ceil(L / 4)) bytes per position in addition to KV. Each block stores one FP64 magnitude plus two bits per level for direction or abstention. For L = 30 the snapshot uses 480 bytes per token. The earlier sign-only layout cannot be reused. Rejected speculative positions are discarded. Short contiguous BF16 passes can use the fused CUDA kernel. Other inputs use tensor operations. Ordered execution may reduce throughput.

With `weighted_transfer_v3`, the improvement of a forecast f over zero motion is I(f) = 2⟨d,f⟩ − ‖f‖². When a forecast improves on zero, the observation is I(reverse) − I(forward). Every disagreement transfers this signed margin or its negative to the next level. Agreement or a missing comparison contributes zero above. A single informed source can still supply a direction. With no evidence at the first level the block keeps its native output. Empty upper levels keep the lower decision. The accumulated margin selects the forecast, while its measured improvement on the current motion determines the transverse gain.

Within a block, votes follow token order. For an external reading, earlier blocks contribute their inclusive prefixes in decoder order. For nonzero votes vᵢ numbered from 1, each summary records N, S = Σ vᵢ, M = Σ i·vᵢ and the last nonzero value. Joining A then B gives M = Mₐ + Mᵦ + Nₐ·Sᵦ. Use the sign of the accumulated margin S, then the sign of the weighted moment M for exactly balanced forces, then the last nonzero margin. FP64 reductions can differ in the final bits across execution paths. The summary is lossy. The packed prefix keeps position-aligned observations. Only a verified pause of the same request restores its active votes. `relations.history.by_block[...].ordered_ties` lists balanced levels and their signed directions at the prefix boundary.

Each new Develop request starts its own decision state. Prior KV and recurrent context can still inform attention. A cold replay splits prefill before the current message and clears the accumulated sum, count, order moment and last observation at every level. If the template cannot verify a message suffix, the reset occurs before the last prompt token. A confirmed pause can restore the in-progress segment, including a temporary historical prefill segment that is cleared again at the boundary.

In `relations.history`, `cached_positions` counts reused KV positions, `restored_positions` counts restored votes by position, `strategy_start` gives the absolute boundary and `active_positions` counts committed positions in the current segment. A cache hit with no restored votes is expected for a new message.

Run `python -m benchmarks.develop_hierarchy` on CPU to isolate the review step on an untrained decoder. Keep the checkpoint, token sequence, quantization and sampling settings fixed when evaluating real responses separately.

## Verified single-value inference

For a stateless Python call, pass a [VerifiedOutcome](VERIFIED_OUTCOME.md) to `stream_chat` only when the application can independently validate the entire requested value. The normal sampler remains available after rejection. No verifier is supplied by Desktop or accepted over HTTP.

## Execution feedback

The delivery planner and Develop use the same comparison in `src/scale_decision.py`. A local reading and a peer reading become the alternatives at the next level. Only a disagreement can supply evidence about which reading helped. The resulting decision flows back down to the original action. A disagreement with an observed consequence can support another comparison. Earlier blocks contribute a view of the strategy across the prefix, excluding the block under review and later positions. A new decoder level requires evidence from another preceding block at the previous level. This bounds growth by the number of participating blocks. See `relations.history.by_block` for observed evidence by level over the retained prefix and decisions changed in this call. CUDA repeats the same ordering for short BF16 windows. Evidence remains local to each domain. Timings and free bytes cannot vote on decoder content.

For the source build, `--execution-feedback active` (default) adapts prefill and speculative data delivery to observed demand. Use `shadow` for forecasts without applying them or `off` for timing alone. `--rssf off` also disables this control. See the [measurement and A/B guide in Russian](EXECUTION_FEEDBACK_RU.md).

[Project overview](../README.md) · [Русская главная](../README_RU.md) · [Desktop](../desktop/README.md) · [Model support](../MODEL_SUPPORT.md)

CLI, input formats and memory controls, reorganized on **30 November 2026** from the previous README and checked against the current command surface. Source commands below run from a cloned repository. For the new Desktop assistant, see [installation](INSTALLATION.md) / [установка](INSTALLATION_RU.md). Since 2.4.0 the installer bundles the engine source and a managed Python bootstrap. See the dated [validation record](../benchmarks/RELEASE_2_4_0.md) for the installation paths actually tested.

The default CUDA path uses V4 Q1 cubes and a shared memory budget. Legacy rotating-slot modes are separate paths. Mathematical operator names below describe runtime controls; they do not certify that every later formula is implemented inside CUDA kernels.

## Requirements

- Optional NVIDIA GPU with CUDA (tested: RTX 3060 Ti 8 GB; smaller budgets use adaptive streaming while still requiring room for individual operators). CPU-only execution is available with `--device cpu`.
- Python 3.12 and PyTorch `2.14.1`. The `cu126` runtime is tested on Linux / WSL; fresh CPU installations are tested on Windows and Linux / WSL. Fresh native Windows CUDA installation, NVRTC compilation and generation were also checked on the RTX 3060 Ti. CPU users install the CPU wheel and `installer/runtime-requirements.txt` instead of the CUDA development requirements.
- Linux / WSL 2 (recommended for native `ext4` fast I/O, `os.pread()`, `O_DIRECT`, and bundled `nvidia-cuda-nvrtc` discovery) or Windows x64.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r installer/runtime-requirements.txt
```

**Linux / WSL 2 (bash):**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r installer/runtime-requirements.txt
```

## Model

Choose a tested checkpoint from [model support](../MODEL_SUPPORT.md). Standard Hugging
Face shards (`model-0000X-of-0000N.safetensors` + `model.safetensors.index.json`),
single `.safetensors` checkpoints, and single or split `.gguf` files are read directly
with positioned I/O (`zero mmap`) — no manual converter and no second full copy on disk.

```bash
./quint download https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
```

You can point `--model` at a local folder or place checkpoints in `models/`. Original
checkpoint files are never modified. For MoE checkpoints, routed expert slices are read
on demand rather than loading all experts into memory.

Supported input weight encodings adapted on the fly into Q1 cubes (or explicit runtime formats):
- **Hugging Face `.safetensors`:** BF16/FP16, block FP8, AWQ GEMM INT4, GPTQ INT4, bitsandbytes 8-bit (`SCB`, without requiring `bitsandbytes`), and packed MXFP4 MoE experts.
- **GGUF (single or split shards):** standard and K/I-quant blocks (`Q2_K`, `Q3_K_M`, `Q4_0`, `Q4_1`, `Q4_K_M`, `Q5_*`, `Q6_K`, `Q8_*`, `IQ1_S`..`IQ4_NL`, `TQ1_0`/`TQ2_0`, and native `bitnet.cpp` `I2_S` type 36) in the implemented GGUF adapters without the external `gguf` PyPI package.
- **Architectures covered:** Dense Transformers (`Llama`, `Qwen2/3/3.5`, `Qwen2-VL` text, `Gemma 2/3`, `Phi-3/4`, `Cohere2`, `OLMo2`, `Nemotron`, `Granite`, `SmolLM3`, `ERNIE-4.5`, `BitNet-b1.58`, `GPT-2 Conv1D`, `GPT-NeoX`, `BLOOM`), MLA (`MiniCPM3`), pure SSM (`Mamba`, `Mamba2`), hybrid SSM/Attention/Griffin (`Zamba2`, `Falcon-H1`, `RecurrentGemma`, `LFM2`), and sparse/hybrid MoE (`Qwen3-Next-80B-A3B`, `Qwen3.5/3.6-MoE`, `Granite-MoE`, `Granite-4.0-Hybrid`, `GPT-OSS MXFP4`).

An adapter or recognized architecture ID is not a blanket guarantee that every checkpoint
of that family works. Multimodal checkpoints, where usable, expose only the language
portion; image/audio inference is not provided. Legacy pickle `.bin` checkpoints and
repositories requiring `trust_remote_code` are outside the validated scope.

- **`--weight-format auto` (default):** on CUDA, selects pure **Q1 cubes V4** (`q1_cubes`, `k=5`, `root_bits=8`) automatically across both dense and MoE models. On `--device cpu` (or without CUDA), uses the standard CPU streaming path.
- **Explicit formats & opt-out:** `--q1-planes N` (`1..16`) adjusts Q1 bit-plane depth; `--feedback-mode off` opts out to the legacy `auto` selector (specialized Qwen3.5 Q4 or universal Q6); explicit `--weight-format q1|q2|q4|q6|q8|bf16` is always respected.
- Self-contained NVRTC CUDA kernels handle Q1 bit-plane GEMV/carving as well as supported DeltaNet, causal convolution, and RMSNorm operations without Triton or `causal-conv1d`.

## Usage

The tracked launchers are `./quint` on Linux / WSL 2, `.\quint.cmd` or `.\quintessentia.cmd` on native Windows, and `python quintessentia.py`. They use the local Python environment; `QUINTESSENTIA_PYTHON` / `QUINTESSENTIA_VENV` can override it on Linux. With no arguments they open the interactive TUI (`menu` / `ui` / `tui`). Windows launchers also support `--wsl` / `QUINTESSENTIA_USE_WSL=1`.

**Bilingual English & Russian (`EN / RU`) interface:** Pass `--lang en` or `--lang ru` (or set `QUINTESSENTIA_LANG=en|ru`) on any command (including `--help`), press **`[L]`** inside the interactive TUI, run `/lang en|ru` inside `quint chat`, or click the **`EN / RU`** button in the LAN Web UI.

```bash
./quint                                                       # interactive button-driven TUI (arrow keys, [L] EN/RU)
./quint --lang ru menu                                        # launch interactive TUI directly in Russian
./quint --lang en --help                                      # full CLI help in English (or --lang ru for Russian)
./quint doctor [--model 1] [--device auto|cpu]                # GPU, VRAM plan, V4 Q1, MTP, RSSF & HUD readiness, LAN
./quint models                                                # numbered local model catalog
./quint ask --model 1 "Hello"                                 # default V4 Q1 cubes + anti-loop profile
echo "Summarize this" | ./quint ask --model 1 --no-think      # piped stdin prompt support
./quint ask --model 1 --q1-planes 6 --lm-head-planes 8 "Hi"   # explicit trunk K & independent lm_head precision
./quint ask --model 1 --q1-kl-target 0.05 "Explain..."        # auto-calibrate smallest K with KL <= 0.05 nats
./quint ask --model 1 --mode custom --temperature 0 "Hi"      # manual greedy sampling control
./quint bench --model 1 --runs 3                              # multi-run throughput, KV reuse & balance benchmark
./quint chat                                                  # multi-turn chat (/k, /compact, /lang, /balance, /hud)
./quint serve --hud                                           # web chat (EN/RU + live K) + OpenAI API :8787 + HUD
./quint hud                                                   # resizable Desktop HUD widget (Windows Native & WSL 2)
./quint hud --status | --stop | --install-desktop             # HUD status JSON, instant stop, or Desktop install
./quint discover                                              # find Quintessentia servers on the LAN
```

- **Diagnostics (`quint doctor`):** inspects CUDA/NVML availability, `--device auto|cpu`, `--vram-mode`, `--weight-format`, `--feedback-mode`, `--q1-planes`, `--q1-early-stop` / `--no-q1-early-stop`, `--max-slot-mib`, `--prefill-wavefront`, MTP speculation readiness (`--no-mtp`, `--speculation`, `--mtp-head`, `--mtp-head-budget-mib`), RSSF balance status (`--rssf on|off`), Desktop HUD availability (`quint hud`; `--hud` applies to `ask`/`bench`/`chat`/`serve`), LAN IPv4 addresses, and optional `--json-out`.
- **Live Q1 precision switching:** change active Q1 bit-planes on the fly without reloading weights via `/k <1..loaded>` in `quint chat`, keys `1..9` in the `serve` console, clickable `Q1 K` buttons in the Web UI, or `POST /api/q1`.
- **Disk-backed Token Ledger & context compaction (`--token-ledger` / `--session-id` / `QUINTESSENTIA_TOKEN_LEDGER_DIR`):** persists exact committed `token_ids` (`active_window.json`) and non-destructive history (`ledger.jsonl`, defaulting to `sessions/` unless overridden by `QUINTESSENTIA_TOKEN_LEDGER_DIR`) bound by tokenizer SHA-256 fingerprint for deterministic retokenization across restarts and edits, with non-destructive epoch compaction via `/compact <summary>` or `POST /api/compact`.
- **`--mode default` (default):** unlimited output until natural EOS (`--max-tokens 0`) with anti-loop GPU sampling tuned separately for `<think>` and `--no-think`. Any explicit sampling flag (`--temperature`, `--top-p`, `--top-k`, `--presence-penalty`, `--repetition-penalty`, `--seed`) overrides the profile.
- **`--mode custom`:** raw manual control (deterministic greedy unless sampling flags are passed).
- **`--rssf on|off`:** cleanly enables or disables the 4-layer RSSF/Volterra/FDS dynamic balance operators across `doctor`, `ask`, `bench`, `chat`, and `serve` for A/B testing.

### Model downloads and preparation

`models` accepts `--json` and `--check`. The latter checks adaptation metadata;
it does not run generation or certify support. Choose with `--model NUMBER`, a
catalog folder name or a full path. Plain listing and command help do not initialize PyTorch or CUDA.

```bash
./quint download https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct --directory "./models/SmolLM2-135M"
./quint ask --model "./models/SmolLM2-135M" "What is 6 times 7?"
./quint prepare --model "./models/SmolLM2-135M"
```

`download` defaults to `models/OWNER__REPO`, registers external destinations in the
local catalog, and performs a finite first-forward check with automatic runtime adaptation.
Its `quintessentia-source.json` records `ready`, an unverified download, or a failure.
`--no-verify` skips that forward. Repository IDs, model-page URLs, revision pages, and
GGUF file URLs (`--file path/model.gguf` or `OWNER/REPO::path/model.gguf`) are accepted;
numbered split GGUF shards are downloaded together.

### VRAM modes

Quintessentia measures the **free** VRAM at start and plans with it — there are no fixed card profiles.
When NVML is available it matches the CUDA device by UUID and uses the lower CUDA/NVML
free reading, so another process's allocation enters the startup budget.

| Mode | What it takes |
|---|---|
| `--vram-mode normal` (default) | most free VRAM, keeping a reserve for the OS, KV/recurrent state of `--max-context` tokens, and prefill workspace |
| `--vram-mode turbo` | all free VRAM with a minimal reserve |

If the model fits in VRAM, every layer stays resident. When weights exceed available VRAM,
V4 `q1_cubes` streams remaining trunk layers and routed MoE experts dynamically within the
available GPU/host/disk budget. Legacy `bf16`/`q4`/`q6` modes retain the bounded
rotating-slot ring pipeline.

MoE expert caches scale with measured memory instead of fixed 3 GiB GPU or 2–5 GiB
host limits. GPU cache space comes from the weight budget after trunk and workspace
reserves; host caches use a proportional share of available RAM. Under WSL, the host
budget also checks Windows physical and commit headroom. If that measurement fails,
optional host caching is disabled and disk streaming remains available. Experts are
still loaded on demand; sufficient cache capacity does not preload the whole model.

CLI/TUI `--ram-pool auto` physically locks a reusable host-RAM arena, with an operator
ceiling of 75% of Windows physical RAM; `10GiB`, `75%`, and `off` are also accepted.
The engine reports the actual OS grant separately from this ceiling. Host caches
use free capacity inside the already reserved arena. See [RAM pool controls and
platform verification](../HOST_RAM_POOL_RU.md) for WSL limits and Windows coverage.

`--max-context` reserves memory during weight planning. The server reports an advisory window
(`context_limit_enforced=false`). It preserves explicit token counts. Actual execution depends on
model support and resources. Prefill uses adaptive chunks (`--prefill-chunk`, default 512 tokens).

### Context at server startup

After the short calibration releases its buffers, the server estimates the window for the loaded model.
The hybrid CUDA path simulates whole KV layers, including VRAM staging, recurrent state, workspace,
driver headroom, host buffers and optional disk capacity. INT8 disk sizing includes per-head scales.
The search uses byte counts without allocating a full prompt. Skipping calibration uses estimated
workspace. CPU, recurrent and GPU-only paths use their own memory geometry. A new launch recalculates
the window. Extra load can still reduce speed or prevent allocations.

- Use `limits.effective_context_length` for the total input plus output window. Discovery endpoints
  return this same value throughout a run. Reserve room for the reply within the window.
- `limits.native_context_length` comes from the model configuration. When available,
  `limits.context_simulation` describes the virtual fill before rounding and the estimated layer split.
- `/api/info` and `/health` expose `limits.live_context_length` as a rough estimate for a separate new
  allocation. It can fall while the current request occupies memory. Keep using the startup window for
  compaction decisions. `available_kv_mib` reports current headroom after reserves.
- `generation.max_completed_prompt_tokens` tracks the largest prompt that produced a completed server
  response since launch. It starts at zero and can include reused prefixes. `engine.parked_session_tokens`
  counts committed prefix tokens. RAM and disk use appear in `parked_session_ram_mib` and
  `parked_session_disk_mib`.

### LAN server

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible, JSON or `stream: true` SSE (`reasoning_content` for `<think>`) |
| `POST /v1/chat/stop` | stops the running generation immediately |
| `POST /api/q1` | live Q1 bit-plane depth (`q1_planes`) switching without reloading weights |
| `POST /api/compact` | explicitly save a client-supplied summary as a new Token Ledger epoch (`active_window.json` + `ledger.jsonl`) |
| `GET /v1/models`, `GET /api/info` | model list, backend/format, active Q1 `k`, language, context length (`/api/v0/models`, `/props`, `/api/extra/true_max_context_length`), node status |
| `GET /` | built-in zero-CDN EN/RU web chat with live `Q1 K` switcher |

- One generation runs at a time. A new chat request can preempt the running one. Auxiliary compaction requests wait their turn. Disconnects cancel computation even during prefill.
- To summarize without saving, send `"quintessentia_purpose": "compaction"` and `"use_session_cache": false` with text messages to `POST /v1/chat/completions`. Each fragment and merge is an independent generation. Older ForgeMind requests are recognized by their paired system and fragment or merge headers. Keep the original messages until the final merge succeeds.
- In streaming mode concatenate `delta.content` in order. Accept only a nonempty answer with `finish_reason` equal to `stop`, followed by `[DONE]`. Discard a partial answer on errors, cancellation or premature disconnect. Non-streaming callers receive `message.content` or an error. A quoted tool call stays text.
- Compaction bypasses parked prefixes and Token Ledger reads and writes. Its KV files use a separate temporary directory per request and are released on completion or abort. The server ignores standalone ForgeMind compaction windows left by older versions on startup. Existing ledger files stay on disk. A later ordinary chat that includes the summary follows the normal session policy.
- Inspect `quintessentia_metrics.compaction_kv` for `disk_layers_at_finish`, `disk_bytes_at_finish`, `temp_created` and `temp_cleaned`. The first two values describe live KV immediately before release. The final flags distinguish a spill from a request that never opened a directory. The server log also records reused tokens, GPU and offloaded layer counts, graph verifies and unavailable windows above the segmented graph limit. That limit applies to the target window including upcoming tokens.
- `QUINTESSENTIA_KV_DISK_DIR` selects the spill volume. On Linux and WSL, when the default temporary directory is memory-backed, the engine tries `$XDG_CACHE_HOME/quintessentia/kv-l3` (default `~/.cache/quintessentia/kv-l3`). Session directories remain temporary. An explicit override takes precedence. Memory-backed files add zero independent disk capacity to the estimate.
- Request bodies above `--max-request-bytes` (default 16 MiB) return HTTP 413.
- Console hotkeys while running `serve`: `[M / Q / Esc / Ctrl+C]` stop & return to menu, `[O]` open Web UI, `[H]` toggle Desktop HUD, `[1..9]` switch Q1 `K`.
- `--require-auth` enforces a Bearer API key (open on LAN by default).
- Server logs rotate in `logs/server.log` (10 MB × 5; `--log-file`, `--no-log-file`).

## Accuracy and speed

Use [the independent original-reference results](../benchmarks/quality_reference_20261129.json) for the bounded Qwythos-9B quality check. Compare identical tokens under teacher forcing. A same-runtime cache / delivery check measures consistency, not fidelity to the original.

Older throughput tables remain in dated [benchmark reports](../benchmarks/). Their modes, peaks, context lengths and approximation policies vary; they are not current release-wide performance guarantees. No fresh GPU benchmark was run for this documentation update.

## CPU execution, speculation, and optional modes

- **CPU-only / progressive startup:** `--device cpu` runs without CUDA. When using legacy formats (`--feedback-mode off` or explicit `q4`/`q6`/`bf16`), `--progressive-start` (default) lets CPU and GPU preparation proceed in parallel (`--no-progressive-start` selects GPU-first). Direct CUDA `q1_cubes` starts straight on GPU.
- **Speculation (`--speculation auto|off|lookup|native|q1`):** supports prompt lookup, optional trained Qwen3.5 MTP head (`--mtp-head`), and Q1 draft verification with state rollback for rejected tokens.
- **Thought buffer (`--thought-anchor`):** opt-in bounded probability-field anchoring across multi-turn synthesis (off by default).
- **Wavefront prefill (`--prefill-wavefront`):** opt-in experimental chunk-pipelined prefill for Llama models under legacy BF16/Q4/Q6.

## Tests

**Linux / WSL 2 / CI (CPU-only contract):**

```bash
CUDA_VISIBLE_DEVICES="" PYTORCH_NVML_BASED_CUDA_CHECK=1 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 QUINTESSENTIA_TOKEN_LEDGER_DIR=/tmp/quintessentia-sessions \
  python -B -m pytest tests -p no:cacheprovider -q
```

**Windows PowerShell (CPU-safe when `torch==2.14.1+cu126` is installed, zero repo cache/session writes):**

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTORCH_NVML_BASED_CUDA_CHECK = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:QUINTESSENTIA_TOKEN_LEDGER_DIR = "$env:TEMP\quintessentia-sessions"
.\.venv\Scripts\python.exe -B -m pytest tests -p no:cacheprovider -q
```

Setting `PYTORCH_NVML_BASED_CUDA_CHECK=1` alongside `CUDA_VISIBLE_DEVICES=""` is required on Windows with `torch 2.14.1+cu126` so `torch.cuda.is_available()` accurately reports `False`. CUDA/NVRTC, LAN server, and local-checkpoint tests skip or require CUDA/GPU and local fixtures.
