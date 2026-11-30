# Model support — Quintessentia 2.4.0

[Русский](MODEL_SUPPORT_RU.md) · [Installation](guides/INSTALLATION.md) · [Validation](benchmarks/RELEASE_2_4_0.md)

On 30 November, **all 45 provided small checkpoints were launched** through the real CLI on WSL2 / RTX3060Ti8GiB: **39 generated tokens in all three turns;6 were rejected**. Of those39,38 produced visible final text in every turn;GPT-OSS20B exhausted the64-token budget without a final answer. Source transfer:327 files,68,073,860,384 bytes, full SHA256 equality. The [machine-readable census](benchmarks/model_support_2_4_0.json) retains all three measurements and answer previews.

This table records token generation and visible-answer status separately. It does not certify original-model fidelity, local vision, every quantization/variant, or every larger model in a family. A common runtime handles adaptation, memory and execution; architecture-specific tensor/schema contracts still need validation.

## Current checkpoint census

Fresh process per checkpoint; automatic precision and memory selection; three greedy requests, up to64 new tokens each. Decode rates exclude loading and prefill; peak VRAM is framework allocated memory, not total NVML usage. These short requests are not long-context or large-model speed claims.

The first version of `bench` did not save the initial turn's session. Consequently **this batch does not establish KV reuse**. The command is fixed; separate cache/reset checks are documented with the release. The table retains the original measurements without pretending they came from the repaired harness.

| Checkpoint | Observed architecture | k | Decode1/2/3 tok/s | Peak MiB | Result |
|:--|:--|--:|--:|--:|:--|
| `01_gguf_Llama-3.2-1B-Instruct-Q4_K_M` | `llama` | 8 | 107.91 / 134.16 / 133.36 | 1228 | generated |
| `02_gguf_SmolLM3-3B-IQ3_XXS` | `smollm3` | 5 | 60.23 / 78.74 / 78.38 | 2299 | generated |
| `03_gguf_Phi-4-mini-instruct-IQ3_XXS` | `phi3` | 5 | 11.15 / 14.85 / 13.82 | 2856 | generated |
| `04_gguf_granite-3.3-2b-instruct-Q4_K_M` | `granite` | 5 | 87.83 / 87.78 / 88.44 | 2018 | generated |
| `05_gguf_gemma-3-1b-it-Q4_K_M` | `gemma3_text` | 8 | 14.37 / 12.00 / 12.16 | 998 | generated |
| `06_gguf_gemma-2-2b-it-Q4_K_M` | `gemma2` | 5 | 10.95 / 11.13 / 11.43 | 1957 | generated |
| `07_gguf_OLMo-2-0425-1B-Q4_K_M` | `olmo2` | 8 | 65.51 / 121.51 / 122.12 | 1428 | generated |
| `08_gguf_command-r7b-12-2024-IQ3_XS` | `cohere2` | — | 11.45 / 12.29 / 12.16 | 4938 | generated |
| `09_gguf_gemma-3n-E2B-it-Q2_K_L` | `None` | — | — | — | GGUF gemma3n is not mapped |
| `10_gguf_MiniCPM3-4B-MLA-Q4_K_M` | `minicpm3` | 5 | 36.09 / 36.36 / 39.25 | 2897 | generated |
| `11_gguf_Nemotron-Mini-4B-IQ3_M` | `nemotron` | 5 | 59.82 / 68.69 / 67.80 | 2516 | generated |
| `12_gguf_Qwen3.5-0.8B-Q4_K_M` | `qwen3_5_text` | 8 | 107.29 / 116.31 / 133.93 | 822 | generated |
| `13_gguf_Falcon-H1-0.5B-Q4_K_M` | `falcon_h1` | 8 | 9.64 / 8.41 / 10.08 | 620 | generated |
| `14_gguf_granite-4.0-tiny-hybrid-IQ3_XXS` | `granitemoehybrid` | 5 | 2.68 / 2.73 / 2.86 | 3437 | generated |
| `15_gguf_LFM2-350M-Q4_K_M` | `lfm2` | 8 | 25.21 / 36.45 / 33.42 | 452 | generated |
| `16_gguf_Quant_SmolLM2-135M-Q2_K` | `llama` | 8 | 81.08 / 196.64 / 192.95 | 231 | generated |
| `17_gguf_Quant_Qwen2.5-0.5B-Q3_K_M` | `qwen2` | 8 | 86.38 / 130.08 / 132.97 | 516 | generated |
| `18_gguf_Quant_Qwen2.5-0.5B-Q4_0` | `qwen2` | 8 | 102.03 / 142.19 / 146.46 | 517 | generated |
| `19_gguf_Quant_Llama-3.2-1B-Q4_1` | `llama` | 8 | 104.19 / 131.71 / 138.88 | 1229 | generated |
| `20_gguf_Quant_SmolLM2-135M-IQ4_XS` | `llama` | 8 | 176.17 / 193.18 / 201.26 | 231 | generated |
| `21_gguf_Quant_Llama-3.2-1B-IQ4_NL` | `llama` | 8 | 118.82 / 122.09 / 129.84 | 1229 | generated |
| `22_gguf_Quant_Llama-3.2-1B-IQ2_XXS` | `llama` | 8 | 108.73 / 136.23 / 129.17 | 1391 | generated |
| `23_gguf_Quant_Llama-3.2-1B-IQ1_S` | `llama` | 8 | 56.13 / 119.26 / 125.22 | 1390 | generated |
| `24_gguf_BitNet-b1.58-2B-TQ2_0` | `bitnet` | 6 | 66.52 / 70.35 / 72.58 | 2076 | generated |
| `25_gguf_BitNet-b1.58-2B-i2_s` | `bitnet` | 6 | 55.37 / 71.93 / 71.61 | 2076 | generated |
| `26_hf_Qwen3-0.6B-FP8` | `qwen3` | 8 | 86.17 / 121.55 / 124.12 | 657 | generated |
| `27_hf_ERNIE-4.5-0.3B-PT` | `ernie4_5` | 8 | 150.50 / 217.65 / 212.82 | 527 | generated |
| `28_hf_granite-3.1-1b-a400m-MoE` | `granitemoe` | 5 | 15.69 / 17.15 / 18.45 | 2554 | generated |
| `29_hf_mamba-130m` | `mamba` | 8 | 28.51 / 29.96 / 24.55 | 241 | generated |
| `30_hf_mamba2-370m` | `mamba2` | 8 | 11.63 / 12.97 / 13.87 | 553 | generated |
| `31_hf_Zamba2-1.2B-instruct-v2` | `zamba2` | 8 | 11.06 / 11.52 / 12.92 | 1421 | generated |
| `32_hf_rwkv7-0.1B-g1` | `None` | — | — | — | Requires unverified custom remote code (RWKV7) |
| `33_hf_recurrentgemma-2b-it-8bit` | `recurrent_gemma` | 5 | 11.40 / 13.93 / 13.81 | 2017 | generated |
| `34_hf_xlstm-german-wikipedia` | `None` | — | — | — | Nonstandard xLSTM configuration / external executor |
| `35_hf_RWKV4-169m-bin` | `None` | — | — | — | Only legacy pickle .bin weights |
| `36_hf_OpenELM-270M-Instruct` | `None` | — | — | — | Nonstandard OpenELM schema / external code |
| `37_hf_gpt2-124m` | `gpt2` | 8 | 68.06 / 81.38 / 80.56 | 213 | generated |
| `38_hf_bloom-560m` | `bloom` | 8 | 29.04 / 26.67 / 29.45 | 600 | generated |
| `39_hf_pythia-410m` | `gpt_neox` | 8 | 36.63 / 35.33 / 36.52 | 443 | generated |
| `40_hf_SmolVLM2-256M` | `llama` | 8 | 134.86 / 198.89 / 209.35 | 230 | generated |
| `41_hf_Qwen2-VL-2B-Instruct-AWQ` | `qwen2` | 8 | 60.15 / 89.05 / 93.91 | 1631 | generated |
| `42_hf_Qwen2.5-0.5B-AWQ` | `qwen2` | 8 | 103.15 / 151.74 / 133.66 | 514 | generated |
| `43_hf_Qwen2.5-0.5B-GPTQ-Int4` | `qwen2` | 8 | 145.77 / 151.52 / 156.57 | 517 | generated |
| `44_hf_internlm2_5-1_8b-chat` | `None` | — | — | — | Requires unverified custom remote code (InternLM2) |
| `45_hf_gpt-oss-20b-MXFP4` | `gpt_oss` | 5 | 0.97 / 0.99 / 0.99 | 5827 | Token generation only; no visible final answer within64-token budget; longer Harmony check pending |

## Formats exercised

GGUF:24 of25 checkpoints generated, covering Q4_K_M, Q2_K, Q3_K_M, Q4_0, Q4_1, IQ3, IQ4, IQ2, IQ1 and BitNet TQ2_0/I2_S sources. The rejected GGUF is Gemma3n; it is not treated as ordinary Gemma3.

HF safetensors: dense, MoE, SSM and hybrid text paths; selected FP8, bitsandbytes8-bit, AWQ, GPTQ and MXFP4 sources generated. SmolVLM2 and Qwen2-VL validate their **text branch only**. Extremely low-bit source weights retain their original quantization loss, even at more reconstruction planes.

## Fidelity and larger checkpoints

See [independent quality measurements](benchmarks/RELEASE_2_4_0.md) and the [reference protocol](QUALITY_REFERENCE_PROTOCOL_RU.md). Cache-on/cache-off agreement measures internal consistency; teacher-forced comparison against independent source weights measures fidelity. Neither can replace the other. A lower perplexity on one small sample is not evidence of a better model.

Previous large-checkpoint server/reference tests (Qwythos9B, Huihui80B and GPT-OSS120B) are reported separately. Some MTP greedy tokens differ from non-MTP execution; lossless MTP equivalence is not established for every case. The mirror transition remains shadow-only and does not modify model answers.

## Explicit limitations

Gemma3n, RWKV7, xLSTM, OpenELM, InternLM2 custom-code variants, and legacy pickle-only RWKV4 did not run. No remote code was automatically trusted. Invalid/unsupported input is now checked before RAM-pool reservation and GPU planning.

Windows-native CUDA has a separate fresh managed-install/custom-kernel/model-generation check, not a repeat of all45 WSL models. Other GPU generations and native Linux distributions need their own hardware validation. The default memory budget does not imply a guarantee that every individual operator fits.

Historical measurements: [2.1 census](benchmarks/model_support_2_1_0.json), [2.0 census](benchmarks/model_support_2_0_0.json). Their model sets, prompts, optimizations and precision differ; do not compare their speeds as controlled A/B results.

Additional real HTTP/SSE checks: GPT-OSS-20B reached final answer `42` after 85 tokens (including reasoning), continued with a 174-token prefix hit, and reproduced the initial IDs after reset. Mamba passed continuation/reset after isolating the native architecture registry from optional FLA registrations; this base checkpoint still gives poor chat answers. [Session results](benchmarks/server_sessions_20261130.json).
