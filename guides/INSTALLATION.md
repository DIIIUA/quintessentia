# Installation and first launch

[Русский](INSTALLATION_RU.md) · [Desktop](../desktop/README.md) · [Engine reference](ENGINE_REFERENCE.md) · [Model support](../MODEL_SUPPORT.md)

Since 2.4.0 the installer includes the engine source and managed Python bootstrap. The first
launch downloads Python and runtime dependencies; it is not an offline installer.
See the [validation record](../benchmarks/RELEASE_2_4_0.md) for tested installation paths and limitations.

## Desktop

Install the Windows x64 NSIS/MSI or Linux x86-64 deb/rpm/AppImage. Open **First
launch**. Existing users can open it from the navigation without losing settings.

1. Choose **WSL / Linux** or **Windows** on Windows. Linux uses its native runtime.
   WSL and a Linux distribution must already exist. If they do not, choose native
   Windows or install WSL with Microsoft's normal OS setup first. The assistant
   does not change Windows features, reboot the PC or install NVIDIA drivers.
2. Choose **NVIDIA CUDA** or **CPU**. CUDA requires a working NVIDIA driver. A CUDA
   probe must pass; a failed probe is reported rather than silently labelling CPU
   execution as CUDA. CPU is a separate selectable installation.
3. Optionally enter an absolute **model library folder**. In WSL, enter a Linux
   path such as `/home/you/models`. Leaving it empty creates a shared library
   outside the versioned engine environments. Existing checkpoints are not copied
   or deleted. Listing, selection, downloads and TUI use this same library.
4. Click **Install / retry**. The packaged engine is checksum-checked. Bundled uv
   obtains a managed Python 3.12 and installs PyTorch and pinned runtime packages
   in an isolated environment. No system Python installation is required. Internet
   access and disk space are needed: the CUDA environment can consume several GB.
   The journal shows the current command and errors; completed downloads are
   reused on retry. **Cancel installation** asks the installer to stop its own
   dependency-install child; it does not terminate other applications.
5. After CLI and backend probes pass, click **Use this engine**. This selects its
   exact interpreter and source root. Your model choice and tuning are retained;
   selecting CPU explicitly selects CPU execution.
6. Refresh the local model list, select a checkpoint and click **Run generation
   check**. Alternatively explicitly download the optional
   `HuggingFaceTB/SmolLM2-135M-Instruct` checkpoint (about 270 MB), refresh and
   select it. The check generates up to 32 tokens. Inspect the answer and journal.
7. Open **Server** to start the model server, then use **Chat**. To use a server
   that already exists locally or remotely, skip installation and choose **Use an
   existing or remote engine**; enter its URL and, if required, API key.

A successful environment probe is not a generation test. A generated answer is
not proof of model quality, full architectural support, multimodal support or
compatibility with every larger checkpoint. Quality against source weights uses
teacher-forced KL, top-1 and perplexity; see the support matrix and validation
notes. WSL measurements do not certify every native Linux distribution or native
Windows CUDA behavior. Windows uses available fallbacks where Linux-only optional
kernels are absent.

The same bounded check is available from the CLI, with a machine-readable report:

```bash
./quint prepare --model 1 --generation-tokens 32 --json
```

The report records the actual `architecture`, source/runtime formats, execution
device, finite first forward and generation metrics. `quality_against_source` is
`not_measured` and `larger_checkpoints_verified` is `false`: a successful small
checkpoint checks this adapter path, not every larger variant. Omit
`--generation-tokens` to keep the existing first-forward-only preparation.

## Files and updates

- Native Windows: the application's local-data directory, `engine/envs/`.
- Linux and WSL: `~/.local/share/quintessentia/envs/` (under `XDG_DATA_HOME` when
  configured). Windows Desktop in WSL and Linux Desktop reuse this Linux engine,
  package cache and model library instead of creating two Linux installations.
- Python downloads, package cache and managed models are siblings of `envs`.
- An environment identity includes release version, engine payload hash and
  CPU/CUDA backend. A new engine does not overwrite a manually installed checkout.
- `quintessentia.install.json` in a managed engine contains the absolute
  `models_dir`. `QUINTESSENTIA_MODELS_DIR` overrides it; a source checkout without
  either setting continues to use its own `models/` directory.
- Cancelled/failed environments are retained for retry and diagnosis. They are not
  selected as the working engine until validation succeeds. Uninstalling Desktop
  does not deliberately remove downloaded models or managed Python environments.

## Source/developer installation

Python 3.12 is required. The managed runtime currently pins PyTorch 2.14.1,
Transformers 5.24.0 and the packages in
[`installer/runtime-requirements.txt`](../installer/runtime-requirements.txt).
Install the chosen PyTorch backend first, then the runtime requirements.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r installer/runtime-requirements.txt
.venv/bin/python quintessentia.py --help
```

For CPU, replace `cu126` with `cpu`. On native Windows use `python -m venv .venv`
and `.venv\Scripts\python.exe` for the remaining commands. Developer tests also
need pytest; end users do not. Do not run CPU and CUDA installs into the same
environment while it serves a model.

Desktop builds require the checked engine payload before Cargo/Tauri:

```bash
python installer/build_payload.py --target linux  # windows on Windows (includes WSL uv)
cd desktop
npm ci
npm test
npm run build
cargo test --locked --manifest-path src-tauri/Cargo.toml --lib
npm run tauri build
```

The build checks the SHA256 of fixed official uv archives. The engine bundle
contains source, runtime requirements and notices, never weights, caches, secrets
or user configuration. uv license texts accompany it. Release builds must rebuild
the payload after source changes. See [uv installation](https://docs.astral.sh/uv/getting-started/installation/),
[managed Python](https://docs.astral.sh/uv/guides/install-python/) and
[PyTorch installation](https://pytorch.org/get-started/locally/) for upstream behavior.
