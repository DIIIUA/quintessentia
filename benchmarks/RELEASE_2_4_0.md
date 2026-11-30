# Quintessentia 2.4.0 — validation record

[Русский](RELEASE_2_4_0_RU.md) · [Checkpoint matrix](../MODEL_SUPPORT.md) · [First launch](../guides/INSTALLATION.md)

Dated validation for the 2.4.0 source and managed installation paths. Packaged installer artifacts are built by the linked GitHub Actions workflow; hashes accompany the release.

## What changed

The release combines the stabilized layer/expert delivery path with managed Desktop first launch. DMA sources survive until transfers finish; failed fences are not ignored. Exact expert execution no longer switches operators between hot/cold cache paths. Optional cache admission failures do not silently skip model work. Manual RAM requests stay strict; automatic reservation selects a real reusable locked grant and reports retries.

Windows uses the canonical NVRTC compiler/builtins DLL pair. The batched residual kernel now has a direct NVRTC driver launcher when the optional Linux C extension is absent. Reusable arena views remain writable across inference-mode boundaries. CPU KV uses the shared pool with both old `past_key_values` and newer `cache` Transformers interfaces. Commit samples have independent sequence IDs even when the Windows clock returns the same timestamp.

Gemini’s bidirectional depth selection remains: decrease precision to fit memory; refine small dense checkpoints up to 8 planes when spare capacity permits. KL calibration is a separate option against **loaded Q1 depth**, not an independent original. It now uses the actual scheduled inference path and restores precision on failure. A live precision change invalidates parked KV/recurrent numerical state while retaining token history.

Desktop installs a checked engine payload and managed Python 3.12 through bundled pinned uv. CPU/CUDA and Windows/WSL/Linux are selectable. Models remain outside versioned environments. Exact interpreter/library selection, download→model list→generation check, job-scoped logs, cancellation/retry and Windows CRLF output are handled by the same native supervisor used in production. Enumerating WSL distributions no longer boots WSL in native Windows mode.

## New 45-checkpoint census

[JSON](model_support_2_4_0.json): 45 attempted, 39 token-generating checkpoints, 6 explicit unsupported inputs. 38 produced visible final answers in all 3 turns. GPT-OSS20B did not reach a final answer within 64 tokens; the longer HTTP/SSE check now reaches final answer `42` after 85 tokens including reasoning. See [session results](server_sessions_20261130.json). The initial harness failed to save turn1KV; this series is **not** KV-reuse proof. The repaired command has independent continuation/reset checks. No throughput number here is a peak SSE-chunk rate.

## Independent source fidelity

[Machine-readable measurements, tokens and precision controls](quality_reference_20261130.json). One 128-token EN/RU passage per tokenizer, 127 predictions, same IDs under teacher forcing. HF originals execute independently through Transformers FP32 on CPU; GGUF originals through llama.cpp b12855 CPU. Engine uses its GPU path. GGUF is a quantized source reference, not author BF16. A lower sample PPL does not establish a better model.

| Checkpoint | Configuration | KL(source ∥ engine) | Top1 | Source PPL → engine PPL |
|:--|:--|--:|--:|--:|
| `37_hf_gpt2-124m` | k=8 | 0.019686 | 84.25% | 35.5595 → 34.8361 |
| `38_hf_bloom-560m` | k=8 | 0.186957 | 61.42% | 22.5516 → 27.4771 |
| `16_gguf_Quant_SmolLM2-135M-Q2_K` | k=8 | 0.012398 | 89.76% | 27.1988 → 27.2359 |
| `01_gguf_Llama-3.2-1B-Instruct-Q4_K_M` | k=8 | 0.004315 | 99.21% | 20.1539 → 20.4180 |
| `38_hf_bloom-560m` | k=16 | 0.118832 | 66.93% | 22.5516 → 26.0209 |
| `37_hf_gpt2-124m` | k=16 | 0.018314 | 80.31% | 35.5595 → 34.8827 |
| `38_hf_bloom-560m` | BF16 runtime | 0.110051 | 67.72% | 22.5516 → 25.8043 |
| `37_hf_gpt2-124m` | BF16 runtime | 0.018146 | 77.95% | 35.5595 → 36.0881 |

BLOOM remains a fidelity limitation: raising configured depth from 8 to 16 did not eliminate drift. Independent BF16 execution also differs from FP32 (KL 0.1062 on this passage), while independent FP16 differs much less (KL 0.00158). This identifies compute precision as a separate factor; it does not explain every difference or establish a complete fix. GPT2 likewise has nonzero BF16-vs-FP32 drift. Neither is labelled original-equivalent merely because it generated text.

Previous larger-source tests, before authorized removal of the two large Linux checkpoints:

| Checkpoint / reference | Predictions | KL | Top1 | PPL source → engine |
|:--|--:|--:|--:|--:|
| Qwythos9B k5 / independent BF16 |254|0.013603|88.98%|17.3501 →17.6178|
| Huihui80B k5 / source GGUF |31|0.009144|96.77%|19.1313 →19.6382|
| GPT-OSS120B k5 / source MXFP4 GGUF |31|0.030749|90.32%|472.4351 →480.0733|

Absolute PPL across models is not comparable: prompts/tokenizers/context formats differ. The GPT-OSS plain-text passage has high PPL and is not a Harmony capability benchmark. Its independent CPU reference took 857.41 s. No second full checkpoint was required.

## Earlier real HTTP/SSE measurements

The stabilized Linux path generated 384 tokens at 1.50 tok/s on Huihui80B and 1.52 tok/s on GPT-OSS120B. Qwythos9B generated 384 tokens at 53.42 tok/s with MTP and 47.25 without; these single runs followed different trajectories. At 30,000 prompt tokens: auto chose k=4, prefill 46.346 s, 768 decode tokens at 36.66 tok/s, needle retrieved, 2 CUDA-graph captures and 1 window rollover. This validates execution/window rollover, not k=4 quality at 30k.

Teacher-forced expert delivery on/off/on gave byte-identical logits for the two large MoE models. MTP and non-MTP free greedy IDs differed at token 43; M1/M3 teacher logits differed by max 0.6484375. Rejected-tail rollback checks kept committed rows identical. Universal bitwise MTP equivalence is therefore not claimed.

## Installation checks and limits

Actual managed Windows CPU, Windows CUDA and Windows→WSL CPU installation ran CLI/backend probes and generated text. Windows CUDA additionally compiled and launched a project NVRTC kernel. Native Windows GGUF with auto RAM locked 7.435 GiB and passed 3 turns; continued-prefix hit 73, reset hit 0. The initial maximum-to-minimum selection took several minutes. A separate tiny 135M checkpoint’s high decode rates are not 9B claims.

Native Linux CUDA installation through the production Rust supervisor also passed; its fresh managed environment generated on SmolLM2-135M and Qwen3.5-0.8B. The Linux Desktop executable builds from the same source. Frontend first-launch flow was exercised in headless Chromium with a mocked native bridge, separately from real native supervisor/installer checks. A screenshot is not proof that a model ran. The frontend check also confirmed no hidden engine/catalog startup before choosing an installation, followed by selection, download and a 32-token generation request. Native GUI installer interaction was not tested on every desktop distribution.

Physical memory safeguards remain. No promise that Windows must grant every requested pinned size. Driver/OS overhead exists outside the application pool. Other GPU generations, all 45 checkpoints on native Windows, and every external Desktop provider are not certified.

Mirror mathematics remains **shadow-only**, leaving model answers unchanged. The full generative mechanism for all 16 typed relations is unfinished. Approximate expert-skipping modes require explicit selection; their results must not be mixed with exact execution.

## Regression evidence

- Native Windows full suite, WSL stopped: **737 passed, 13 skipped**, plus 2 subtests.
- Linux CPU full suite: **540 passed, 213 skipped**, plus 2 subtests.
- Desktop TypeScript: **24 passed**; type checking and production frontend build passed. Windows native Rust contracts: **17 passed, 1 ignored**.
- Final installer identity/locking/cancellation contracts: **13 passed**. Native Linux managed CUDA installation: **1 end-to-end Rust test passed**, followed by two real model generations. These overlapping suites are not added together.

The native model constructor is isolated from optional FLA global registrations, fixing a Mamba crash after Qwen in the same process. Separate [HTTP/SSE tests](server_sessions_20261130.json) cover first request, continuation and explicit reset for SmolLM2, Qwen3.5, GPT-OSS-20B and Mamba. Original failure evidence is retained, not counted as a pass.

Engine archives have deterministic ordering, timestamps, permissions and LF text. Windows/Linux use the same canonical source hash; both archive bytes and canonical contents are verified before extraction. A cross-process prefix lock prevents concurrent installation into one environment. Models are outside these environments.

Packaged-resource inspection found that AppImage linuxdeploy rewrote the embedded uv ELF, breaking its checksum. The release stores Linux uv in a non-ELF envelope and restores the checked original before execution; the physical memory and source checks remain enabled.
