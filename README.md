<p align="center">
  <img src="assets/quintessentia-logo.png" width="280" alt="Quintessentia — faceted crystal polyhedron bisected by an axis of symmetry">
</p>

# Quintessentia

**v2.3.0 adds [Quintessentia Desktop](desktop/README.md)** for Windows and Linux, including approved agent tools, MCP, model management, chat organization, media-provider integrations and per-port live telemetry. Installers contain the client; inference dependencies/models remain separate. See [Desktop release scope](desktop/docs/RELEASE_2_3_0_RU.md) and [model support](MODEL_SUPPORT.md). Benchmark numbers below are explicitly historical unless dated otherwise; they are not universal model-quality or native Windows GPU guarantees.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache 2.0"></a>
</p>

**Quintessentia** is a local inference engine for **Hugging Face and GGUF language models** built around **pure Q1 binary-halving cubes (V4)**, resident **native Multi-Token Prediction (MTP)**, unified **4-layer multi-scale balance (M0–M8 + KV)**, self-contained **NVRTC CUDA kernels**, disk-backed **Token Ledger** persistence, a bilingual **EN / RU interactive TUI & CLI**, a resizable **Windows/WSL 2 Desktop Live HUD**, and an OpenAI-compatible LAN server.

> **Default CUDA runtime (`V4` / `--weight-format auto`):** On NVIDIA GPUs, Quintessentia automatically runs checkpoints through pure **Q1 binary-halving cubes** (`q1_cubes`, `root_bits=8`) with bidirectional mirror-balance depth auto-fit (`k=5` default, stepping down `4->3` under tight VRAM or refining up to `k=8` for compact models fitting inside `<= 35%` VRAM budget), automatic native **MTP speculative decoding** when MTP weights are present, 4-layer solver-free balance across all runtime scales (`M0–M8`, hybrid KV placement, and chunked prefill), bank-conflict-free NVRTC CUDA kernels, and memory-budgeted adaptive streaming.
>
> **Validated across 40 / 46 present local checkpoints (2026-11-26/27 WSL 2 RTX 3060 Ti census, 0 OOM, 0 crashes)** on a single **8 GB RTX 3060 Ti** (`ext4`, isolated multi-turn suites — requires WSL + GPU re-verification after post-2.2.0 updates): from **124M–350M** (`48–106 tok/s`) and **1B** (`39–41 tok/s`) to **2B–4B MLA/BitNet/VLM** (`6.7–22.5 tok/s`), **7B–9B BF16** fully resident in 5.86–5.95 GiB (**`33.70 tok/s`** with native MTP `d=3` / **`21.17 tok/s`** without MTP), **20B MXFP4 MoE** in 3.77 GiB, **35B 256-expert MoE** in 5.40 GiB (`3.3 tok/s`), and **80B-A3B 24,576-expert MoE (`46 GiB` GGUF)** in **5.38–5.93 GiB VRAM** (`2.61 tok/s`, 4.82 s startup). Explicit `q1`, `q2`, `q4`, `q6`, `q8`, `bf16`, `--rssf off`, `--feedback-mode off`, and `--device cpu` modes remain available; see [model support](MODEL_SUPPORT.md) for the complete per-checkpoint matrix and current local inventory.

<a href="https://buymeacoffee.com/silentfish">
  <img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" width="217" height="60">
</a>


## Requirements

- Optional NVIDIA GPU with CUDA (tested: RTX 3060 Ti 8 GB; smaller budgets use adaptive streaming while still requiring room for individual operators). CPU-only execution is available with `--device cpu`.
- Python 3.12 (`3.12.11` verified on Windows x64), PyTorch `2.6.0` with CUDA 12.4 (`cu124` pinned in `requirements.txt` and verified on Windows; compatible with CUDA 12.4 / 12.6 drivers) or CPU wheel for CPU-only CI.
- Linux / WSL 2 (recommended for native `ext4` fast I/O, `os.pread()`, `O_DIRECT`, and bundled `nvidia-cuda-nvrtc` discovery) or Windows x64.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / WSL 2 (bash):**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install -r requirements.txt
```

## Model

Choose a tested checkpoint from [model support](MODEL_SUPPORT.md). Standard Hugging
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
- **GGUF (single or split shards):** standard and K/I-quant blocks (`Q2_K`, `Q3_K_M`, `Q4_0`, `Q4_1`, `Q4_K_M`, `Q5_*`, `Q6_K`, `Q8_*`, `IQ1_S`..`IQ4_NL`, `TQ1_0`/`TQ2_0`, and native `bitnet.cpp` `I2_S` type 36) across 35+ GGUF families without the external `gguf` PyPI package.
- **Architectures covered:** Dense Transformers (`Llama`, `Qwen2/3/3.5`, `Qwen2-VL` text, `Gemma 2/3`, `Phi-3/4`, `Cohere2`, `OLMo2`, `Nemotron`, `Granite`, `SmolLM3`, `ERNIE-4.5`, `BitNet-b1.58`, `GPT-2 Conv1D`, `GPT-NeoX`, `BLOOM`), MLA (`MiniCPM3`), pure SSM (`Mamba`, `Mamba2`), hybrid SSM/Attention/Griffin (`Zamba2`, `Falcon-H1`, `RecurrentGemma`, `LFM2`), and sparse/hybrid MoE (`Qwen3-Next-80B-A3B`, `Qwen3.5/3.6-MoE`, `Granite-MoE`, `Granite-4.0-Hybrid`, `GPT-OSS MXFP4`).

An adapter or recognized architecture ID is not a blanket guarantee that every checkpoint
of that family works. Multimodal checkpoints, where usable, expose only the language
portion; image/audio inference is not provided. Legacy pickle `.bin` checkpoints and
repositories requiring `trust_remote_code` are outside the validated scope.

- **`--weight-format auto` (default):** on CUDA, selects pure **Q1 cubes V4** (`q1_cubes`, `k=5`, `root_bits=8`) automatically across both dense and MoE models. On `--device cpu` (or without CUDA), uses the standard CPU streaming path.
- **Explicit formats & opt-out:** `--q1-planes N` (`1..16`) adjusts Q1 bit-plane depth; `--feedback-mode off` opts out to the legacy `auto` selector (specialized Qwen3.5 Q4 or universal Q6); explicit `--weight-format q1|q2|q4|q6|q8|bf16` is always respected.
- Self-contained NVRTC CUDA kernels handle Q1 bit-plane GEMV/carving as well as supported DeltaNet, causal convolution, and RMSNorm operations without Triton or `causal-conv1d`.

## Usage

One-button launchers pick the local environment automatically without hardcoded personal paths: `./quint` or `./launch_quintessentia_ui.sh` on Linux / WSL 2 (supports `QUINTESSENTIA_PYTHON`, `QUINTESSENTIA_VENV`, `QUINTESSENTIA_DIR`, `QUINTESSENTIA_WIN_USER`), `.\Start_Quintessentia.cmd`, `.\quint.cmd`, or `.\quintessentia.cmd` on Windows (native `.venv\Scripts\python.exe` with fallback to `python`, plus optional `--wsl` / `QUINTESSENTIA_USE_WSL=1`), or `python quintessentia.py`. Running `./quint` or `.\Start_Quintessentia.cmd` with no arguments opens the **interactive button-driven TUI** (`menu` / `ui` / `tui`).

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
- **Live 0-ms Q1 precision switching:** change active Q1 bit-planes on the fly without reloading weights via `/k <1..loaded>` in `quint chat`, keys `1..9` in the `serve` console, clickable `Q1 K` buttons in the Web UI, or `POST /api/q1`.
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
platform verification](HOST_RAM_POOL_RU.md) for WSL limits and Windows coverage.

Requests exceeding `--max-context` (prompt + requested output) are rejected before prefill
rather than silently truncating history. Prompts are prefilled in chunks (`--prefill-chunk`,
default 512 tokens), projecting only the last position onto vocabulary logits where supported.

### LAN server

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible, JSON or `stream: true` SSE (`reasoning_content` for `<think>`) |
| `POST /v1/chat/stop` | stops the running generation immediately |
| `POST /api/q1` | live 0-ms Q1 bit-plane depth (`q1_planes`) switching without reloading weights |
| `POST /api/compact` | non-destructive Token Ledger epoch compaction (`active_window.json` + `ledger.jsonl`) |
| `GET /v1/models`, `GET /api/info` | model list, backend/format, active Q1 `k`, language, context length (`/api/v0/models`, `/props`, `/api/extra/true_max_context_length`), node status |
| `GET /` | built-in zero-CDN EN/RU web chat with live `Q1 K` switcher |

- One generation runs at a time. A new request — or a disconnected client, detected even during prefill — cancels the running one and frees VRAM before starting the next (`--no-preempt` queues instead).
- Request bodies above `--max-request-bytes` (default 16 MiB) return HTTP 413.
- Console hotkeys while running `serve`: `[M / Q / Esc / Ctrl+C]` stop & return to menu, `[O]` open Web UI, `[H]` toggle Desktop HUD, `[1..9]` switch Q1 `K`.
- `--require-auth` enforces a Bearer API key (open on LAN by default).
- Server logs rotate in `logs/server.log` (10 MB × 5; `--log-file`, `--no-log-file`).

## Accuracy and speed

### Q1 Cubes V4 + Resident Native MTP + 4-Layer RSSF Balance (`--weight-format auto`) — 2026-11-27

Historical release benchmark measured live on **NVIDIA GeForce RTX 3060 Ti 8 GB** (WSL 2 native `ext4`, isolated multi-turn suites; peak decode throughput & peak VRAM — requires WSL + GPU re-verification after post-2.2.0 updates):

| Scale | Checkpoint | Disk | Q1 / Placement | Best Decode | Peak VRAM | Notes |
|---|---|---:|---|---:|---:|---|
| 124M | `37_hf_gpt2-124m` (`Conv1D`) | 0.51 GiB | `k=8` 12/12 res | **106.3 tok/s** | 225 MiB | Auto-refined `k=8` native `Conv1D` |
| 350M | `15_gguf_LFM2-350M-Q4_K_M` | 0.21 GiB | `k=8` 16/16 res | **48.2 tok/s** | 490 MiB | Clean 3/3, `kv2_hit=30` |
| 1B | `01_gguf_Llama-3.2-1B-Instruct-Q4_K_M` | 0.75 GiB | `k=8` 16/16 res | **39.2 tok/s** | 1,391 MiB | Clean 3/3, `kv2_hit=56` |
| 1.2B Hybrid | `31_hf_Zamba2-1.2B-instruct-v2` | 2.27 GiB | `k=8` 38/38 res | **17.1 tok/s** | 1,478 MiB | Shared transformer + Mamba2 (`kv2_hit=31`) |
| 2B Ternary | `25_gguf_BitNet-b1.58-2B-i2_s` | 1.11 GiB | `k=6` 30/30 res | **17.0 tok/s** | 2,108 MiB | Native `bitnet.cpp` `I2_S` (type 36) |
| 2B VLM Text | `41_hf_Qwen2-VL-2B-Instruct-AWQ` | 2.74 GiB | `k=8` 28/28 res | **21.2 tok/s** | 1,669 MiB | 1D-mRoPE-equivalent `Qwen2` AWQ text |
| 2B Griffin | `33_hf_recurrentgemma-2b-it-8bit` | 3.15 GiB | `k=6` 26/26 res | **22.5 tok/s** | 2,372 MiB | Direct 8-bit `SCB` -> Q1 cubes |
| 4B MLA | `10_gguf_MiniCPM3-4B-MLA-Q4_K_M` | 2.30 GiB | `k=5` 62/62 res | **6.7 tok/s** | 2,943 MiB | Full 62-layer compressed MLA KV (`kv2_hit=26`) |
| 7B | `08_gguf_command-r7b-12-2024-IQ3_XS` | 3.47 GiB | `k=5` 32/32 res | **19.8 tok/s** | 5,953 MiB | Fully resident in 5.95 GiB, crisp EOS |
| 9B BF16 | `Qwythos-9B-v2-MTP-BF16` (`k=5`) | 17.14 GiB | `k=5` 32/32 res | **33.70 tok/s** | 5,861 MiB | Auto-MTP `d=3` (75.7% accept, bit-exact 256/256; `21.17` OFF) |
| 20B MoE | `45_hf_gpt-oss-20b-MXFP4` | 12.84 GiB | `k=5` 24/24 + MoE | **1.0 tok/s** | 3,772 MiB | Packed MXFP4 experts on demand (`kv2_hit=127`) |
| 35B MoE | `Qwen3.6-35B-A3B` (256 experts) | 23.87 GiB | `k=5` 40/40 + MoE | **3.3 tok/s** | 5,404 MiB | +73% vs 2.0.0 (`1.91 tok/s`), `kv2_hit=32`, 0 OOM |
| 80B MoE | `Qwen3-Next-80B-A3B` (24,576 experts) | 46.00 GiB | `k=5` 48/48 + MoE | **2.61 tok/s** | 6,070 MiB | 46 GiB GGUF in 5.38–5.93 GiB VRAM, 4.82 s boot, `kv2_hit=182` |

- **Reconstruction precision:** Q1 binary-halving cubes are progressive and lossy at low plane counts (`k=4..6`), converging monotonically toward source weights as `k` increases (single-layer cosine similarity on 9B BF16: `0.9961` at `k=4`, `0.9991` at `k=5`, `0.9998` at `k=6`, `1.0000` at `k=16`). Source quantization quality still caps final output quality (for example, ultra-low-bit source GGUFs like `IQ1_S` cannot be recovered beyond their stored weights).
- **Release validation & historical baselines:** see [model_support_2_1_0.json](benchmarks/model_support_2_1_0.json) for 2.1.0, [RELEASE_2_0_0.md](benchmarks/RELEASE_2_0_0.md) and [model_support_2_0_0.json](benchmarks/model_support_2_0_0.json) for 2.0.0, and [RELEASE_1_1_0.md](benchmarks/RELEASE_1_1_0.md), [RELEASE_1_2_0.md](benchmarks/RELEASE_1_2_0.md), and [STREAMING_DECODE_20261118.md](benchmarks/STREAMING_DECODE_20261118.md) for historical Q4/Q6 baselines.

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

**Windows PowerShell (CPU-safe when `torch==2.6.0+cu124` is installed, zero repo cache/session writes):**

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:PYTORCH_NVML_BASED_CUDA_CHECK = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:QUINTESSENTIA_TOKEN_LEDGER_DIR = "$env:TEMP\quintessentia-sessions"
.\.venv\Scripts\python.exe -B -m pytest tests -p no:cacheprovider -q
```

Setting `PYTORCH_NVML_BASED_CUDA_CHECK=1` alongside `CUDA_VISIBLE_DEVICES=""` is required on Windows with `torch 2.6.0+cu124` so `torch.cuda.is_available()` accurately reports `False`. CUDA/NVRTC, LAN server, and local-checkpoint tests skip or require CUDA/GPU and local fixtures.

## License & acknowledgments

Quintessentia is an independent project licensed under [Apache-2.0](LICENSE), with gratitude to the two projects that inspired its initial direction:

- **AirLLM:** Gavin Li and contributors — [original project](https://github.com/lyogavin/airllm).
- **Colibrì:** Vincenzo Fornaro / JustVugg and contributors — [original project](https://github.com/JustVugg/colibri).

Upstream names and marks do not imply endorsement; see [NOTICE](NOTICE), [asset sources](assets/README.md), and [CHANGELOG.md](CHANGELOG.md).


The dated 2026-11-28 [current knowledge graph and audit state](GRAPHIFY_CURRENT_RU.md) connects source code, controls, author requirements and verification receipts.
