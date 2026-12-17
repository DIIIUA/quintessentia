<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/github/hero-mobile.svg">
    <img src="assets/github/hero.svg" width="100%" alt="Quintessentia — big models, your machine. Local inference engine and desktop workspace.">
  </picture>
</p>

<p align="center"><strong>Local AI across GPU, RAM and disk. A desktop to bring it together.</strong></p>

<p align="center">
  <a href="https://github.com/DIIIUA/quintessentia/releases/latest"><strong>Download Desktop</strong></a> ·
  <a href="#run-the-engine">Run the engine</a> ·
  <a href="MODEL_SUPPORT.md">Model support</a> ·
  <a href="guides/ENGINE_REFERENCE.md">Documentation</a> ·
  <a href="README_RU.md">Русский</a>
</p>

<p align="center">
  <a href="https://github.com/DIIIUA/quintessentia/releases/latest"><img src="https://img.shields.io/github/v/release/DIIIUA/quintessentia?color=5fb3a8&amp;label=release" alt="Latest release"></a>
  <a href="https://github.com/DIIIUA/quintessentia/actions/workflows/cpu-contract.yml?query=branch%3Amain"><img src="https://github.com/DIIIUA/quintessentia/actions/workflows/cpu-contract.yml/badge.svg?branch=main" alt="CPU contract checks on main"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-b6c7dc" alt="Apache 2.0 license"></a>
</p>

Quintessentia combines a **local inference engine** for supported Hugging Face and GGUF language models with a **Windows / Linux desktop workspace**. Keep weights resident when they fit; stream layers and routed experts when they do not. Use the desktop, bilingual CLI, web chat, or an OpenAI-compatible client.

## One workspace, from model to conversation

![Quintessentia Desktop 2.3.0: chat folders, conversation, model controls and navigation](assets/github/desktop-chat.png)

<sub>Current Desktop interface, captured from release source with a demonstration conversation. This image is not a model output or performance measurement.</sub>

| Work with models | Make the workspace yours | Connect your tools |
|:--|:--|:--|
| Browse local checkpoints, download from Hugging Face, choose runtime settings and start a server. | Search and branch conversations, organize folders, edit context, export chats and keep backups. EN / RU, dark / light themes. | Approved agent tools, MCP connections, skills and declarative plugins. Optional vision, speech and ComfyUI integrations. |

The native desktop includes scoped tool approvals and a request journal. External media features need configured providers; local language-model support does not imply local vision support. [Desktop guide and limits →](desktop/README.md)

<details>
<summary><strong>See the integration workbench</strong></summary>

![Desktop workbench: agent settings, MCP, skills and provider connections](assets/github/desktop-workbench.png)

<sub>Actual interface with demonstration settings. Native tools and external services are not exercised by these screenshots.</sub>

</details>

### Two ways to generate

**Original** is the default. Experimental **Develop** checks a limited set of explicit constraints before accepting a greedy prediction. It can ask the same frozen model to reconsider a conflict using a private continuation. Unsupported requests keep normal generation. Use `--relation-mode develop` in `chat` or `serve`. [Scope, costs and controls](guides/ENGINE_REFERENCE.md#original-and-develop).

For an experimental second check of short, free-form replies in Develop, set `QUINTESSENTIA_OPEN_REVIEW=selective` before startup. It delays visible answers and can make mistakes. [How a revision is accepted](guides/ENGINE_REFERENCE.md#free-form-review).

## Download Desktop

| Platform | Installers for v2.7.0 |
|:--|:--|
| **Windows x64** | [Setup .exe](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_x64-setup.exe) · [MSI](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_x64_en-US.msi) |
| **Linux x86_64** | [AppImage](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_amd64.AppImage) · [Debian / Ubuntu](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia_2.7.0_amd64.deb) · [RPM](https://github.com/DIIIUA/quintessentia/releases/download/v2.7.0/Quintessentia-2.7.0-1.x86_64.rpm) |

**First launch installs the engine for you.** Choose native Windows, WSL or Linux, select CPU/CUDA and a model folder. Desktop obtains an isolated Python, installs this release’s engine, checks the backend and offers an optional 135M test model. Internet is required for dependencies; no system Python setup is needed. Existing local and remote engines remain selectable. [First-launch guide →](guides/INSTALLATION.md) [Release notes, checksums and scope →](https://github.com/DIIIUA/quintessentia/releases/tag/v2.7.0)

**Python API** · [Verified single-value inference](guides/VERIFIED_OUTCOME.md) lets a local application check a proposed value before further decoding. Chat defaults are unchanged.

<details>
<summary><strong>See first launch</strong></summary>

![First-launch assistant: engine setup and generation check](assets/github/desktop-setup.png)

<sub>Actual release-source interface with a mocked native bridge; installation and inference are verified separately. No model/server is exercised by this screenshot.</sub>

</details>

## A model can be larger than its working memory

<picture>
  <source media="(max-width: 640px)" srcset="assets/github/engine-flow-mobile.svg">
  <img src="assets/github/engine-flow.svg" width="100%" alt="Source weights on disk feed a shared GPU working set and reusable host RAM; execution produces tokens for Desktop, CLI and API clients">
</picture>

- **Read what is needed.** Read supported tensors and routed expert slices on demand, without modifying the checkpoint or requiring a second complete model copy.
- **Reconstruct progressively.** Q1 cubes store bit planes; active depth `k` controls reconstruction precision. Lower depths approximate the source. More planes refine it; they cannot restore information missing from an already quantized checkpoint.
- **Fit the machine.** Measure free VRAM, budget weights and KV / recurrent state, and use GPU, reusable host RAM and disk within those limits. The default V4 path uses a shared GPU budget for resident and prepared data; legacy streaming modes remain available.
- **Accelerate when supported.** Self-contained NVRTC CUDA kernels, caching and delivery ahead of use; native MTP when the checkpoint supplies a compatible head. CPU-only execution is also available. Gains depend on the model, context and I/O path.

This is an experimental runtime with per-checkpoint results. Individual operators still need enough working memory. [Formats, controls and memory planning →](guides/ENGINE_REFERENCE.md)

## Run the engine

Use **Python 3.12**. Linux / WSL 2 is the recommended CUDA environment; native Windows and CPU modes are available. The pinned CUDA setup uses PyTorch 2.14.1 + CUDA 12.6 wheels.

<details>
<summary><strong>Linux / WSL 2 — install from source</strong></summary>

```bash
git clone https://github.com/DIIIUA/quintessentia.git
cd quintessentia
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r installer/runtime-requirements.txt
./quint
```

</details>

<details>
<summary><strong>Windows — install the native engine from source</strong></summary>

```powershell
git clone https://github.com/DIIIUA/quintessentia.git
cd quintessentia
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r installer/runtime-requirements.txt
.\quint.cmd
```

</details>

From the repository directory, download a checkpoint, inspect the catalog and start the API:

```bash
./quint download https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
./quint models
./quint serve --model 1 --port 8787
```

On native Windows, replace `./quint` with `.\quint.cmd`. The download command adapts supported weights automatically and performs a first-forward check unless `--no-verify` is passed. This is not a quality benchmark.

Connect Desktop to `http://127.0.0.1:8787`, or point an OpenAI-compatible client at `http://127.0.0.1:8787/v1`. The server also serves a web chat. For access beyond your machine, use `--require-auth`; LAN advertisement can be set with `--advertise-host`. [CLI, API and authentication →](guides/ENGINE_REFERENCE.md#lan-server)

## Supported models: check the checkpoint

Adapters cover dense Transformers, selected MoE, MLA, SSM and hybrid architectures. Inputs include supported **Hugging Face safetensors** and **single / split GGUF** encodings, with on-demand adaptation.

| Start here | What it tells you |
|:--|:--|
| [Model support matrix](MODEL_SUPPORT.md) | Checkpoint results, recognized adapters, failures and validation boundaries. |
| [Original-reference evidence](benchmarks/quality_reference_20261129.json) | Quality against an independent BF16 reference, with provenance and limits. |
| [Release history](CHANGELOG.md) | Which behavior changed, and when a result was measured. |

Multimodal checkpoints expose only supported language paths in the engine. Legacy pickle `.bin` and `trust_remote_code` checkpoints are outside the validated scope. The new [45-checkpoint census](MODEL_SUPPORT.md) records 39 token-generating checkpoints, including one without a final answer in the short budget, and six explicit rejections. It separates generation from quality.

## Fidelity is measured against the original

Two checks answer different questions: comparing the same runtime with and without an optimization checks **internal consistency**; comparing with the original source model checks **reconstruction quality**. Both matter.

One bounded example: **Qwythos-9B-v2**, independent BF16 reference, teacher forcing on the same two EN / RU sequences, **254 predictions**, measured **29 November 2026**:

| Active planes¹ | KL ↓ | Top-1 agreement ↑ | Engine perplexity | Reference perplexity |
|:--|--:|--:|--:|--:|
| `k=5` | 0.013603 | 88.98% | 17.6178 | 17.3501 |
| `k=8` | 0.004366 | 96.06% | 17.2965 | 17.3501 |

<sub>¹ `root_bits=8`; head planes match `k`. Short sequences do not establish a universal quality threshold; a lower sample perplexity is not proof of a better model. Author provenance was checked on 28 matrix slices, not every weight byte. Independent source-GGUF checks for GPT-OSS and Huihui, and new small-checkpoint results, are [reported separately](benchmarks/RELEASE_2_4_0.md); source GGUF is not author BF16.</sub>

The [same evidence file](benchmarks/quality_reference_20261129.json) records a **separate short HTTP run**: 55.34 decode tok/s and 22.37 tok/s over the whole request on the test machine. That is not a long-context result or a `k=8` speed measurement. Older peak-speed tables remain in dated [benchmark reports](benchmarks/).

## Explore the project

| Use it | Understand it | Build it |
|:--|:--|:--|
| [Desktop](desktop/README.md) | [Engine reference](guides/ENGINE_REFERENCE.md) | [Desktop release scope](benchmarks/RELEASE_2_4_0.md) |
| [Model matrix](MODEL_SUPPORT.md) | [Host RAM pool](HOST_RAM_POOL_RU.md) | [CPU contract checks](.github/workflows/cpu-contract.yml) |
| [Downloads](https://github.com/DIIIUA/quintessentia/releases) | [Knowledge graph · dated 28 Nov](GRAPHIFY_CURRENT_RU.md) | [Report a reproducible issue](https://github.com/DIIIUA/quintessentia/issues) |

## License and origins

Created by **Anton / DIIIUA**. [Apache-2.0](LICENSE). Quintessentia is independent, with gratitude to **[AirLLM](https://github.com/lyogavin/airllm)** and **[Colibrì](https://github.com/JustVugg/colibri)** for the ideas that inspired its initial direction. Upstream names do not imply endorsement. [Notice](NOTICE) · [Artwork](assets/README.md) · [Support development](https://buymeacoffee.com/silentfish)
