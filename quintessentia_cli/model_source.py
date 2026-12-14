"""Model discovery and weight sources for Quintessentia.

Three on-disk formats are supported:

* ``quintessentia`` — the per-layer container (``config.hf.json``, ``model-00000.safetensors`` …
  ``model-globals.safetensors``, optional ``model-mtp.safetensors``).
* ``hf`` — a standard Hugging Face download (``config.json`` + ``model.safetensors.index.json``
  + ``model-00001-of-0000N.safetensors``, or a single ``model.safetensors``). Shards are read
  directly; no converter and no second copy of the weights on disk are needed.
* ``gguf`` — a folder containing one ``.gguf`` checkpoint of a supported ``transformers`` GGUF
  architecture (such as ``qwen35moe`` / ``qwen35``). Dense trunk tensors are unpacked into the
  BF16 ring while routed MoE experts stay in the ``.gguf`` file and are read by positioned byte
  slices on demand (with an optional budgeted VRAM hot-expert slot arena), without ``mmap`` and
  without writing sidecar files into the model folder.

The module also provides ``PreadSafetensorsReader``: a dependency-free reader that fetches
tensor byte ranges with positioned reads instead of ``mmap`` (Windows ``mmap`` inflates the
process working set and was the source of ``0xc0000005`` crashes).
"""
from __future__ import annotations

import weakref

from .host_memory_pool import pooled_empty, pooled_bytes, pooled_cpu, arena_allowance, PoolExhausted

import collections.abc
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path, PurePosixPath
import queue
import re
import struct
import threading
import types
from typing import Any, Iterable

from quintessentia_cli.gguf_reader import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_F64,
    GGML_TYPE_I8,
    GGML_TYPE_I16,
    GGML_TYPE_I32,
    GGML_TYPE_I64,
    GGML_TYPE_I2_S,
    GGML_TYPE_MXFP4,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q8_1,
    GGML_TYPE_Q8_K,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_TQ2_0,
    GGUFError,
    GGUFReader,
)

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-9B"
SUPPORTED_MODEL_TYPES = ("qwen3_5_text", "qwen3_5")

# quintessentia_cli/kernels.py specializes the fused Q4 kernels to this geometry.
# A Qwen3.5 hybrid whose config differs stays on the BF16 ring instead of a wrong kernel.
FAST_KERNEL_FIELDS = {
    "hidden_size": 4096,
    "head_dim": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}

_VISION_OR_AUDIO_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "audio_tower.",
    "model.audio_tower.",
    "audio_model.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "aligner.",
    "model.aligner.",
    "embed_vision.",
    "model.embed_vision.",
    "embed_audio.",
    "model.embed_audio.",
    "vit.",
    "model.vit.",
    "connector.",
    "model.connector.",
    "mm_projector.",
    "model.mm_projector.",
)

_IGNORED_BUFFER_SUFFIXES = (
    ".rotary_emb.inv_freq",
    ".attn.bias",
    ".attn.masked_bias",
    ".attention.bias",
    ".attention.masked_bias",
)

_LAYER_RE = re.compile(
    r"^(?:"
    r"model\.language_model\.layers|"
    r"language_model\.model\.layers|"
    r"language_model\.layers|"
    r"model\.decoder\.layers|"
    r"model\.layers|"
    r"transformer\.h|"
    r"transformer\.blocks|"
    r"gpt_neox\.layers|"
    r"gpt_neox_japanese\.layers|"
    r"backbone\.layers|"
    r"backbone\.blocks|"
    r"rwkv\.blocks|"
    r"biogpt\.layers|"
    r"layers|"
    r"h"
    r")\.(\d+)\.(.+)$"
)
_GLOBAL_ALIASES = {
    "model.embed_tokens.weight": (
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "model.tok_embeddings.weight",
        "model.embeddings.weight",
        "model.decoder.embed_tokens.weight",
        "transformer.wte.weight",
        "transformer.word_embeddings.weight",
        "gpt_neox.embed_in.weight",
        "gpt_neox_japanese.embed_in.weight",
        "backbone.embeddings.weight",
        "backbone.embedding.weight",
        "rwkv.embeddings.weight",
        "biogpt.embed_tokens.weight",
        "embed_tokens.weight",
        "wte.weight",
        "word_embeddings.weight",
    ),
    "model.norm.weight": (
        "model.language_model.norm.weight",
        "language_model.model.norm.weight",
        "model.norm.weight",
        "model.norm_f.weight",
        "model.final_norm.weight",
        "model.embedding_norm.weight",
        "model.final_layernorm.weight",
        "model.decoder.final_layer_norm.weight",
        "transformer.ln_f.weight",
        "transformer.norm_f.weight",
        "gpt_neox.final_layer_norm.weight",
        "gpt_neox_japanese.final_layer_norm.weight",
        "backbone.norm_f.weight",
        "rwkv.ln_out.weight",
        "biogpt.layer_norm.weight",
        "norm.weight",
        "ln_f.weight",
    ),
    "lm_head.weight": (
        "lm_head.weight",
        "model.language_model.lm_head.weight",
        "language_model.lm_head.weight",
        "embed_out.weight",
        "output_projection.weight",
        "output.weight",
        "head.weight",
    ),
}
_OPTIONAL_GLOBAL_ALIASES = {
    "model.norm.bias": (
        "model.language_model.norm.bias",
        "language_model.model.norm.bias",
        "model.norm.bias",
        "model.norm_f.bias",
        "model.embedding_norm.bias",
        "model.final_layernorm.bias",
        "model.decoder.final_layer_norm.bias",
        "transformer.ln_f.bias",
        "transformer.norm_f.bias",
        "gpt_neox.final_layer_norm.bias",
        "gpt_neox_japanese.final_layer_norm.bias",
        "backbone.norm_f.bias",
        "rwkv.ln_out.bias",
        "biogpt.layer_norm.bias",
        "norm.bias",
        "ln_f.bias",
    ),
    "lm_head.bias": (
        "lm_head.bias",
        "model.language_model.lm_head.bias",
        "language_model.lm_head.bias",
        "embed_out.bias",
        "output_projection.bias",
        "head.bias",
    ),
}
_EXTRA_GLOBAL_RENAMES = {
    "wpe.weight": "transformer.wpe.weight",
    "word_embeddings_layernorm.weight": "transformer.word_embeddings_layernorm.weight",
    "word_embeddings_layernorm.bias": "transformer.word_embeddings_layernorm.bias",
    "decoder.embed_positions.weight": "model.decoder.embed_positions.weight",
    "decoder.project_in.weight": "model.decoder.project_in.weight",
    "decoder.project_out.weight": "model.decoder.project_out.weight",
}
_MISSING = object()
_MAX_EXPERT_DEQUANT_BATCH = 8
_IO_WORKERS = 4


class ModelNotFoundError(FileNotFoundError):
    pass


class UnsupportedModelError(ValueError):
    pass


# --------------------------------------------------------------------------------------
# Format detection and configuration
# --------------------------------------------------------------------------------------


def _single_hf_safetensors(model_dir: Path) -> Path | None:
    if (model_dir / "model.safetensors").is_file():
        return model_dir / "model.safetensors"
    cands = [
        p
        for p in sorted(model_dir.glob("*.safetensors"))
        if p.is_file() and "mtp" not in p.name.lower()
    ]
    return cands[0] if len(cands) == 1 else None


def detect_format(model_dir: str | Path) -> str | None:
    """Returns ``"quintessentia"``, ``"hf"``, ``"gguf"`` or ``None`` for an unrecognised folder."""
    d = Path(model_dir)
    if (d / "config.hf.json").is_file() and (d / "model-00000.safetensors").is_file():
        return "quintessentia"
    if (d / "config.json").is_file() and (
        (d / "model.safetensors.index.json").is_file() or _single_hf_safetensors(d) is not None
    ):
        return "hf"
    if any(p.is_file() for p in d.glob("*.gguf")):
        return "gguf"
    return None


def find_gguf_files(model_dir: str | Path) -> list[Path]:
    """Returns the single ``.gguf`` file or ordered split ``.gguf`` shards (ignoring ``mmproj``)."""
    from quintessentia_cli.gguf_arch_registry import find_gguf_files as _find_files

    return _find_files(model_dir, error_cls=UnsupportedModelError)


def find_gguf_file(model_dir: str | Path) -> Path:
    """Returns the primary ``.gguf`` file inside ``model_dir`` or raises ``UnsupportedModelError``."""
    return find_gguf_files(model_dir)[0]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


_GGUF_HEADER_CACHE: "OrderedDict[tuple[str, int, int], tuple[dict[str, Any], list[dict[str, Any]]]]" = OrderedDict()
_GGUF_HEADER_LOCK = threading.Lock()


def _read_gguf_header_cached(gguf_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reads GGUF metadata and tensor descriptors with pure positioned I/O (zero mmap), cached by stat."""
    resolved = gguf_path.resolve()
    try:
        st = os.stat(resolved)
    except OSError as exc:
        raise UnsupportedModelError(f"{gguf_path}: {exc}") from exc
    key = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
    with _GGUF_HEADER_LOCK:
        hit = _GGUF_HEADER_CACHE.get(key)
        if hit is not None:
            _GGUF_HEADER_CACHE.move_to_end(key)
            return hit

    try:
        with GGUFReader(str(resolved)) as reader:
            meta = dict(reader.metadata)
            raw_tensors = []
            shard_str = str(resolved)
            for t in reader.tensors:
                td = dict(t)
                td["shard_path"] = shard_str
                raw_tensors.append(td)
    except (GGUFError, OSError) as exc:
        raise UnsupportedModelError(f"{gguf_path}: {exc}") from exc

    with _GGUF_HEADER_LOCK:
        while len(_GGUF_HEADER_CACHE) >= 8:
            _GGUF_HEADER_CACHE.popitem(last=False)
        _GGUF_HEADER_CACHE[key] = (meta, raw_tensors)
    return meta, raw_tensors


def _read_gguf_shards_cached(gguf_paths: list[Path]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reads and merges metadata + tensor descriptors across 1 or more split GGUF shards."""
    merged_meta: dict[str, Any] = {}
    all_tensors: list[dict[str, Any]] = []
    for idx, p in enumerate(gguf_paths):
        meta, tensors = _read_gguf_header_cached(p)
        if idx == 0:
            merged_meta.update(meta)
        else:
            for k, v in meta.items():
                if k not in merged_meta and not k.startswith("split."):
                    merged_meta[k] = v
        all_tensors.extend(tensors)
    return merged_meta, all_tensors


def _validate_gguf_header(gguf_path: Path) -> str:
    """Validates GGUF binary header with pure positioned I/O (no mmap) and checks arch support."""
    from quintessentia_cli.gguf_arch_registry import is_extended_gguf_arch_supported

    meta, _ = _read_gguf_header_cached(gguf_path)
    arch = str(meta.get("general.architecture") or "")
    if not arch:
        raise UnsupportedModelError(f"{gguf_path}: GGUF metadata misses 'general.architecture'")
    if not is_extended_gguf_arch_supported(arch):
        raise UnsupportedModelError(f"{gguf_path}: GGUF architecture {arch!r} is not supported")
    return arch


def _normalize_decoder_shape_keys(cfg: dict[str, Any]) -> dict[str, Any]:
    """Maps legacy Hugging Face shape keys (``n_layer``, ``n_embd``, ``d_model``) when present."""
    out = dict(cfg)
    if "num_hidden_layers" not in out:
        for alt in ("n_layer", "num_layers"):
            if out.get(alt) is not None:
                out["num_hidden_layers"] = int(out[alt])
                break
    if "hidden_size" not in out:
        for alt in ("n_embd", "n_embed", "d_model"):
            if out.get(alt) is not None:
                out["hidden_size"] = int(out[alt])
                break
    if "num_attention_heads" not in out:
        for alt in ("n_head", "num_heads"):
            if out.get(alt) is not None:
                out["num_attention_heads"] = int(out[alt])
                break
    return out


def raw_text_config_dict(model_dir: str | Path) -> dict[str, Any]:
    """Returns the text-model config dict (``text_config`` for multimodal checkpoints)."""
    d = Path(model_dir)
    if detect_format(d) == "gguf":
        cfg_obj = load_runtime_config(d)
        text_cfg = cfg_obj.get_text_config() if hasattr(cfg_obj, "get_text_config") else cfg_obj
        return _normalize_decoder_shape_keys(text_cfg.to_dict())
    cfg_path = d / "config.hf.json" if (d / "config.hf.json").is_file() else d / "config.json"
    cfg = _read_json(cfg_path)
    if isinstance(cfg.get("text_config"), dict):
        return _normalize_decoder_shape_keys(cfg["text_config"])
    return _normalize_decoder_shape_keys(cfg)


def resolve_decoder_layers(model: Any):
    """Finds the decoder ``ModuleList`` across all ``transformers`` CausalLM architectures."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("transformer", "blocks"),
        ("gpt_neox", "layers"),
        ("backbone", "layers"),
        ("backbone", "blocks"),
        ("rwkv", "blocks"),
        ("biogpt", "layers"),
        ("layers",),
    ):
        cur = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "__len__") and hasattr(cur, "__getitem__"):
            return cur
    return None


def fast_kernel_mismatches(cfg: dict[str, Any]) -> list[str]:
    """Fields the fused Q4 kernels assume. Empty means the fast path is safe."""
    bad: list[str] = []
    for key, expect in FAST_KERNEL_FIELDS.items():
        got = cfg.get(key)
        if got is None or int(got) != int(expect):
            bad.append(f"{key}={got!r}, kernels expect {expect}")
    return bad


def _config_expert_count(cfg: dict[str, Any]) -> int:
    for k in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
        v = cfg.get(k)
        if v is not None and int(v) > 0:
            return int(v)
    return 0


def runtime_profile(model_dir: str | Path) -> dict[str, Any]:
    """What this checkpoint can run, decided from its config rather than its folder name.

    Q4 and MTP turn on only when the model is a dense Qwen3.5 GatedDeltaNet hybrid whose
    shapes match the fused kernels. Everything else that still has a decoder stack —
    including GGUF checkpoints and MoE models — runs BF16 on the same ring, with MTP off.
    """
    fmt = detect_format(model_dir)
    cfg = raw_text_config_dict(model_dir)
    has_deltanet = "linear_attention" in (cfg.get("layer_types") or [])
    hybrid = is_qwen35_hybrid(model_dir)
    mismatches = fast_kernel_mismatches(cfg) if has_deltanet else []
    num_experts = _config_expert_count(cfg)
    fast = bool(hybrid and not mismatches and num_experts == 0 and fmt != "gguf")

    why: list[str] = []
    if not has_deltanet:
        why.append("no Qwen3.5 GatedDeltaNet layers")
    why.extend(mismatches)
    if num_experts > 0:
        why.append(f"num_experts={num_experts}, dense MLP required")
    if fmt == "gguf" and not why:
        why.append("GGUF block weights run on the BF16 ring")

    out: dict[str, Any] = {
        "fast_qwen": fast,
        "backend": "qwen35-q4" if fast else "hf-bf16",
        "weight_format": "q4" if fast else "bf16",
        "model_type": str(cfg.get("model_type", "")),
        "num_hidden_layers": int(cfg.get("num_hidden_layers") or 0),
        "hidden_size": int(cfg.get("hidden_size") or 0),
        "why_not_fast": [] if fast else why,
    }
    if num_experts > 0:
        out["num_experts"] = num_experts
        out["num_experts_per_tok"] = int(cfg.get("num_experts_per_tok") or cfg.get("moe_k") or 0)
    return out


def is_qwen35_hybrid(model_dir: str | Path) -> bool:
    """True for the fast path: dense safetensors/Quintessentia Qwen3.5 text with GatedDeltaNet layers."""
    if detect_format(model_dir) == "gguf":
        return False
    try:
        cfg = raw_text_config_dict(model_dir)
    except (OSError, json.JSONDecodeError, UnsupportedModelError):
        return False
    if _config_expert_count(cfg):
        return False
    model_type = str(cfg.get("model_type", ""))
    if model_type not in SUPPORTED_MODEL_TYPES and model_type != "qwen3_5_text":
        return False
    return "linear_attention" in (cfg.get("layer_types") or [])


def _require_qwen35_hybrid(model_dir: str | Path, cfg: dict[str, Any]) -> None:
    model_type = str(cfg.get("model_type", ""))
    if model_type not in SUPPORTED_MODEL_TYPES and model_type != "qwen3_5_text":
        raise UnsupportedModelError(
            f"{model_dir}: model_type={model_type!r} is not a Qwen3.5 hybrid model"
        )
    if "linear_attention" not in (cfg.get("layer_types") or []):
        raise UnsupportedModelError(f"{model_dir}: config has no GatedDeltaNet (linear_attention) layers")


def check_supported(model_dir: str | Path) -> None:
    """Raises ``UnsupportedModelError`` unless the folder can be run.

    Qwen3.5 hybrid checkpoints use the fast Q4/MTP engine when geometry matches. Supported GGUF
    checkpoints and standard Hugging Face causal LMs (OLMoE, Llama, Mistral, Qwen2/3, Gemma,
    Phi, DeepSeek, GPT-2, Mamba, …) run on the BF16 ring.
    A Colibrì container that is not Qwen3.5 is rejected.
    """
    fmt = detect_format(model_dir)
    if fmt is None:
        raise UnsupportedModelError(
            f"{model_dir}: no Quintessentia container, Hugging Face safetensors checkpoint, or GGUF file found"
        )
    if fmt == "gguf":
        src = GGUFModelSource(model_dir)
        src.close()
        return
    try:
        cfg = raw_text_config_dict(model_dir)
    except (OSError, json.JSONDecodeError) as exc:
        raise UnsupportedModelError(f"{model_dir}: unreadable config ({exc})") from exc
    if fmt == "quintessentia":
        _require_qwen35_hybrid(model_dir, cfg)
        return
    if is_qwen35_hybrid(model_dir):
        _require_qwen35_hybrid(model_dir, cfg)
        HFShardedSource(model_dir).close()
        return
    if "num_hidden_layers" not in cfg or "hidden_size" not in cfg:
        raise UnsupportedModelError(f"{model_dir}: config has no decoder shape (num_hidden_layers, hidden_size)")
    # Reject checkpoints that require unverified custom auto_map code not built into transformers.
    raw_full = _read_json(Path(model_dir) / "config.json") if (Path(model_dir) / "config.json").is_file() else {}
    if isinstance(raw_full, dict) and raw_full.get("auto_map"):
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        mt = str(raw_full.get("model_type") or cfg.get("model_type") or "")
        if mt not in CONFIG_MAPPING:
            raise UnsupportedModelError(
                f"{model_dir}: model_type={mt!r} requires custom remote code (auto_map) and is not natively supported"
            )
    # Validates shard index, decoder layers and the embed/norm/lm_head edges.
    HFShardedSource(model_dir).close()


def is_supported(model_dir: str | Path) -> bool:
    try:
        check_supported(model_dir)
        return True
    except UnsupportedModelError:
        return False


def load_text_config(model_dir: str | Path):
    """Loads a ``qwen3_5_text`` transformers config for either format."""
    from transformers import AutoConfig

    d = Path(model_dir)
    cfg_dict = raw_text_config_dict(d)
    _require_qwen35_hybrid(d, cfg_dict)
    if detect_format(d) == "quintessentia":
        return AutoConfig.from_pretrained(str(d), config_file="config.hf.json")
    if cfg_dict.get("model_type") in ("qwen3_5", "qwen3_5_text"):
        kwargs = {k: v for k, v in cfg_dict.items() if k not in ("model_type", "transformers_version")}
        cfg = AutoConfig.for_model("qwen3_5_text", **kwargs)
    else:
        cfg = AutoConfig.from_pretrained(str(d))
    if getattr(cfg, "model_type", "") != "qwen3_5_text":
        raise UnsupportedModelError(f"{model_dir}: expected qwen3_5_text config, got {cfg.model_type!r}")
    return cfg


def load_runtime_config(model_dir: str | Path):
    """Config for the engine: Qwen3.5 text config, zero-mmap GGUF-derived config, or checkpoint causal config."""
    d = Path(model_dir)
    if detect_format(d) == "gguf":
        gguf_paths = find_gguf_files(d)
        _validate_gguf_header(gguf_paths[0])
        from transformers import AutoConfig
        from quintessentia_cli.gguf_arch_registry import build_gguf_config_dict

        try:
            meta, raw_tensors = _read_gguf_shards_cached(gguf_paths)
            cfg_meta = {
                k: (len(v) if isinstance(v, list) and (not v or isinstance(v[0], str)) else v)
                for k, v in meta.items()
            }
            tensor_names = tuple(t["name"] for t in raw_tensors)
            tensor_shapes = {t["name"]: tuple(int(x) for x in reversed(t["dims"])) for t in raw_tensors}
            cfg_dict = build_gguf_config_dict(cfg_meta, tensor_names, tensor_shapes=tensor_shapes)
            model_type = cfg_dict.pop("model_type")
            return AutoConfig.for_model(model_type, **cfg_dict)
        except Exception as exc:
            raise UnsupportedModelError(f"{d}: invalid GGUF config ({exc})") from exc
    if is_qwen35_hybrid(d):
        return load_text_config(d)
    from transformers import AutoConfig
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    raw_cfg = _read_json(d / "config.json") if (d / "config.json").is_file() else {}
    raw_mt = str(raw_cfg.get("model_type", "")) if isinstance(raw_cfg, dict) else ""
    if raw_mt in ("qwen2_vl", "qwen2_5_vl"):
        # For pure-text 1D input (t == h == w == pos), Qwen2-VL/Qwen2.5-VL mRoPE is mathematically
        # identical to standard 1D RoPE on the Qwen2 text backbone, allowing native text CausalLM execution.
        src_t = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
        q2_fields = (
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "hidden_act",
            "max_position_embeddings", "rms_norm_eps", "rope_theta",
            "tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id",
            "sliding_window", "use_sliding_window", "max_window_layers", "attention_dropout",
        )
        q2_kw = {k: src_t[k] for k in q2_fields if k in src_t and src_t[k] is not None}
        return AutoConfig.for_model("qwen2", **q2_kw)

    try:
        cfg = AutoConfig.from_pretrained(str(d), local_files_only=True, trust_remote_code=False)
    except Exception as exc:
        raise UnsupportedModelError(f"{d}: cannot load native config ({exc})") from exc
    if hasattr(cfg, "get_text_config") and getattr(cfg, "text_config", None) is not None:
        text_cfg = cfg.get_text_config()
        if text_cfg is not cfg and type(text_cfg) in MODEL_FOR_CAUSAL_LM_MAPPING:
            return text_cfg
    if type(cfg) not in MODEL_FOR_CAUSAL_LM_MAPPING:
        raise UnsupportedModelError(
            f"{d}: model_type={getattr(cfg, 'model_type', '?')!r} ({type(cfg).__name__}) has no CausalLM class"
        )
    return cfg


def load_runtime_tokenizer(model_dir: str | Path, config: Any = None):
    """Loads the checkpoint tokenizer without calling ``mmap`` / ``np.memmap`` on GGUF files."""
    d = Path(model_dir)
    if detect_format(d) == "gguf":
        gguf_paths = find_gguf_files(d)
        _validate_gguf_header(gguf_paths[0])
        from quintessentia_cli.gguf_arch_registry import build_extended_gguf_tokenizer

        cfg = config if config is not None else load_runtime_config(d)
        meta, _ = _read_gguf_shards_cached(gguf_paths)
        arch = str(meta["general.architecture"])
        return build_extended_gguf_tokenizer(arch, meta, cfg)

    from transformers import AutoTokenizer

    tok_kwargs: dict[str, Any] = {
        "fix_mistral_regex": False,
        "local_files_only": True,
        "trust_remote_code": False,
    }
    try:
        return AutoTokenizer.from_pretrained(str(d), **tok_kwargs)
    except TypeError:
        tok_kwargs.pop("fix_mistral_regex", None)
        try:
            return AutoTokenizer.from_pretrained(str(d), **tok_kwargs)
        except Exception as exc:
            raise UnsupportedModelError(f"{d}: cannot load native tokenizer ({exc})") from exc
    except Exception as exc:
        raise UnsupportedModelError(f"{d}: cannot load native tokenizer ({exc})") from exc


# --------------------------------------------------------------------------------------
# Model folder resolution
# --------------------------------------------------------------------------------------

_PREFERRED_NAMES = ("Qwen3.5-9B", "qwen3.5-9b", "deepseek-v4-9b-colibri", "deepseek-v4-9b")


def local_model_candidates(root):
    from .runtime_config import model_storage_dir
    directory = model_storage_dir(root)
    folders = list(directory.iterdir()) if directory.is_dir() else []
    registry = Path(root)/"data"/"model-paths.json"
    if registry.is_file():
        paths = _read_json(registry)
        if isinstance(paths, list):
            folders.extend(Path(p) for p in paths if isinstance(p, str))
    result = {}
    for p in folders:
        if p.is_dir() and not p.name.startswith("_") and (detect_format(p) or
                (p/"quintessentia-source.json").is_file() or any(p.glob("*.bin"))):
            result[str(p.resolve()).casefold()] = p.resolve()
    return sorted(result.values(), key=lambda p: (p.name.casefold(), str(p).casefold()))


def runtime_model_dir(folder):
    folder = Path(folder)
    marker = folder/"quintessentia-source.json"
    if marker.is_file():
        relative = _read_json(marker).get("runtime_subdir", ".")
        target = (folder/relative).resolve()
        if not target.is_relative_to(folder.resolve()):
            raise ModelNotFoundError("Downloaded model metadata points outside its directory")
        return target
    return folder


def find_local_models(root: str | Path) -> list[Path]:
    """Lists runnable model folders under ``<root>/models``.

    Qwen3.5 names stay first, so a neighbouring OLMoE or Qwen3.6 GGUF folder is never
    the default while a Qwen3.5-9B checkpoint is present. Broken folders are skipped.
    """
    from .runtime_config import model_storage_dir
    models_dir = model_storage_dir(root)
    found = []
    for folder in local_model_candidates(root):
        try:
            target = runtime_model_dir(folder)
            if is_supported(target):
                found.append(target)
        except (OSError, ValueError):
            continue

    def _rank(p: Path) -> tuple[int, str]:
        name = p.name.lower()
        for i, pref in enumerate(_PREFERRED_NAMES):
            if pref.lower() in name:
                return (i, name)
        return (len(_PREFERRED_NAMES), name)

    return sorted(found, key=_rank)


def _looks_like_repo_id(value: str) -> bool:
    from .model_reference import parse_hf_reference
    try:
        parse_hf_reference(value)
        return not Path(value).exists()
    except ValueError:
        return False


def _hub_member(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or any(c in name for c in "\\:*?[]"):
        raise ModelNotFoundError(f"Invalid Hugging Face filename: {name!r}")
    return name


def _gguf_download_files(filename: str) -> list[str]:
    _hub_member(filename)
    if not filename.lower().endswith(".gguf"):
        raise ModelNotFoundError("The ::filename selector requires a GGUF file")
    match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", filename)
    if match:
        prefix, part, count = match.groups()
        total = int(count)
        if not 1 <= int(part) <= total or total > 10000:
            raise ModelNotFoundError("Invalid GGUF split numbering")
        return [f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total+1)]
    return [filename]


def _complete_hf_snapshot(folder: Path) -> bool:
    """The Hub can return an existing snapshot containing only cached metadata."""
    if not (folder/"config.json").is_file():
        return False
    index = folder/"model.safetensors.index.json"
    if index.is_file():
        names = set(_read_json(index).get("weight_map", {}).values())
        weights = bool(names) and all((folder/_hub_member(name)).is_file() for name in names)
    else:
        weights = _single_hf_safetensors(folder) is not None
    tokenizer = any((folder/name).is_file() for name in ("tokenizer.json", "tokenizer.model", "vocab.json",
                                                       "spiece.model", "sentencepiece.bpe.model"))
    return weights and tokenizer


class GGUFVariantRequired(ModelNotFoundError):
    """A repository holds several GGUF quantizations and none was chosen."""

    def __init__(self, repo_id: str, variants: list[str]):
        self.repo_id, self.variants = repo_id, variants
        shown = ", ".join(variants[:12]) + (" …" if len(variants) > 12 else "")
        super().__init__(f"Select one GGUF variant: {repo_id} has {len(variants)}. Put one file name into the "
                         f"GGUF file field (CLI: --file NAME or --model {repo_id}::NAME). Available: {shown}")


def gguf_variants(files: Iterable[str]) -> list[str]:
    """One entry per downloadable GGUF variant; split parts are named by their first part."""
    firsts = {_gguf_download_files(name)[0] for name in files if name.lower().endswith(".gguf")}
    return sorted(firsts)


def hf_repo_files(repo_id: str, revision=None) -> list[str]:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled
    try:
        return HfApi().list_repo_files(repo_id=repo_id, repo_type="model", revision=revision)
    except (HfHubHTTPError, OfflineModeIsEnabled, OSError) as exc:
        raise ModelNotFoundError(f"Cannot access Hugging Face model {repo_id}; check the repository, revision, access and network ({type(exc).__name__})") from exc


def select_hf_files(repo_id: str, files: list[str], filename=None) -> list[str]:
    """GGUF files to fetch (``[]`` = the safetensors checkpoint); raises before any weight download."""
    selected = _gguf_download_files(filename) if filename else []
    if selected:
        if missing := set(selected)-set(files):
            raise ModelNotFoundError(f"Missing GGUF parts in {repo_id}: {sorted(missing)}")
        return selected
    if any(name.endswith(".safetensors") for name in files):
        return []
    variants = gguf_variants(files)
    if not variants:
        raise UnsupportedModelError(f"{repo_id}: no supported safetensors or GGUF weights")
    if len(variants) != 1:
        raise GGUFVariantRequired(repo_id, variants)
    selected = _gguf_download_files(variants[0])
    if set(selected)-set(files):
        raise ModelNotFoundError(f"Incomplete GGUF split in {repo_id}")
    return selected


def _download_folder(repo_id: str, local_dir=None) -> Path:
    """Where the Hub writes this download, including its ``*.incomplete`` files."""
    if local_dir is not None:
        return Path(local_dir)
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name
    return Path(constants.HF_HUB_CACHE)/repo_folder_name(repo_id=repo_id, repo_type="model")/"blobs"


def _expected_download_bytes(repo_id: str, revision, patterns, ignore_patterns=None) -> int | None:
    """Total size of the files the download will fetch; ``None`` when the Hub cannot say."""
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import filter_repo_objects
        entries = [e for e in HfApi().list_repo_tree(repo_id, revision=revision, recursive=True, repo_type="model")
                   if isinstance(getattr(e, "size", None), int)]
        chosen = filter_repo_objects(entries, allow_patterns=patterns, ignore_patterns=ignore_patterns,
                                     key=lambda e: e.path)
        return sum(e.size for e in chosen) or None
    except Exception:
        return None


def _fmt_bytes(value: float) -> str:
    if value >= 2**30:
        return f"{value/2**30:.2f} GiB"
    return f"{value/2**20:.1f} MiB" if 0 < value < 10*2**20 else f"{value/2**20:.0f} MiB"


class DownloadProgress:
    """Rewrites one line with the bytes on disk while the Hub downloads.

    The Hub shows its byte bars only on a terminal; the desktop app reads a pipe, where only the
    file counter remained and stood still on a multi-GB file. Counting bytes in the download folder
    (finished files plus ``*.incomplete``) works for HTTP and Xet transfers alike. The line ends with
    ``\\r``: a terminal overwrites it and the desktop app shows it as the live progress line.
    """

    def __init__(self, folder: Path, total: int | None, *, interval: float = 1.0, stream=None, verb: str = "download"):
        import sys
        self.folder, self.total, self.interval, self.verb = Path(folder), total, interval, verb
        self.stream = stream if stream is not None else sys.stderr
        self._stop = threading.Event()
        self._thread = None
        self._bars_were_disabled = True
        self._last = None
        self._rate = None
        self._width = 0

    def on_disk(self) -> int:
        size = 0
        if self.folder.is_dir():
            for path in self.folder.rglob("*"):
                try:
                    if path.is_file() and path.name != "quintessentia-source.json":
                        size += path.stat().st_size
                except OSError:
                    pass
        return min(size, self.total) if self.total else size

    def render(self, size: int, now: float) -> str:
        from .i18n import tr
        if self._last is not None and now > self._last[1]:
            rate = max(0.0, (size-self._last[0])/(now-self._last[1]))
            self._rate = rate if self._rate is None else 0.3*rate + 0.7*self._rate
        self._last = (size, now)
        speed = f" · {_fmt_bytes(self._rate)}/s" if self._rate else ""
        en, ru = ("Copied", "Скопировано") if self.verb == "copy" else ("Downloaded", "Скачано")
        if self.total:
            return tr(en+" {done} of {total} ({pct:.1f}%){speed}", ru+" {done} из {total} ({pct:.1f}%){speed}",
                      done=_fmt_bytes(size), total=_fmt_bytes(self.total), pct=100*size/self.total, speed=speed)
        return tr(en+" {done}{speed}", ru+" {done}{speed}", done=_fmt_bytes(size), speed=speed)

    def _emit(self) -> None:
        import time
        line = self.render(self.on_disk(), time.monotonic())
        padding = " "*max(0, self._width-len(line))
        self._width = len(line)
        self.stream.write(line + padding + "\r")
        self.stream.flush()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._emit()

    def __enter__(self):
        try:
            from huggingface_hub.utils import are_progress_bars_disabled, disable_progress_bars
            self._bars_were_disabled = are_progress_bars_disabled()
            disable_progress_bars()  # one progress line instead of two fighting over "\r"
        except ImportError:
            pass
        self._emit()
        self._thread = threading.Thread(target=self._run, name="hf-download-progress", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._emit()
        self.stream.write("\n")  # keeps the final count as an ordinary log line
        self.stream.flush()
        if not self._bars_were_disabled:
            from huggingface_hub.utils import enable_progress_bars
            enable_progress_bars()


def hf_snapshot(repo_id: str, allow_download: bool, *, local_dir=None, filename=None, revision=None) -> Path:
    """Returns a local snapshot of ``repo_id`` (downloads it only when ``allow_download``)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, OfflineModeIsEnabled
    from .model_reference import parse_hf_reference
    try:
        reference = parse_hf_reference(repo_id, filename=filename, revision=revision)
    except ValueError as exc:
        raise ModelNotFoundError(str(exc)) from exc
    repo_id = reference.repo_id
    selected = _gguf_download_files(reference.filename) if reference.filename else []
    options = {}
    if reference.revision:
        options["revision"] = reference.revision
    if local_dir is not None:
        options.update(local_dir=str(local_dir), ignore_patterns=["quintessentia-source.json", "*/quintessentia-source.json"])
    metadata = ["*.json", "*.jinja", "*.txt", "*.model", "tokenizer*"]
    patterns = metadata + (selected or ["*.safetensors"])
    try:
        cached = (Path(local_dir) if local_dir is not None else
                  Path(snapshot_download(repo_id, allow_patterns=patterns, local_files_only=True, **options)))
        if selected:
            if all((cached/name).is_file() for name in selected):
                return cached/PurePosixPath(selected[0]).parent
        elif _complete_hf_snapshot(cached):
            return cached
    except (OSError, ValueError):
        if not allow_download:
            raise
    if not allow_download:
        raise ModelNotFoundError(f"Cached snapshot for {repo_id} is incomplete; allow downloading or provide a complete local folder")
    files = hf_repo_files(repo_id, reference.revision)
    selected = select_hf_files(repo_id, files, reference.filename)
    patterns = metadata + (selected or ["*.safetensors"])
    print(f"[Quintessentia] Downloading {repo_id}; runtime adaptation and packing follow automatically on load...", flush=True)
    progress = DownloadProgress(_download_folder(repo_id, local_dir),
                                _expected_download_bytes(repo_id, reference.revision, patterns, options.get("ignore_patterns")))
    try:
        with progress:
            downloaded = Path(snapshot_download(repo_id, allow_patterns=patterns, **options))
    except (HfHubHTTPError, OfflineModeIsEnabled, OSError) as exc:
        raise ModelNotFoundError(f"Download of {repo_id} failed ({type(exc).__name__}); completed files were retained for retry") from exc
    if selected:
        if not all((downloaded/name).is_file() for name in selected):
            raise ModelNotFoundError(f"Download of {repo_id} did not provide every selected GGUF part")
        return downloaded/PurePosixPath(selected[0]).parent
    if not _complete_hf_snapshot(downloaded):
        raise ModelNotFoundError(f"Download of {repo_id} has no complete HF weights/tokenizer snapshot")
    return downloaded


def resolve_model_dir(model: str | Path | None, root: str | Path, allow_download: bool = False) -> Path:
    """Resolves ``--model`` (folder or Hugging Face repo id) or auto-detects a supported local model.

    Order: explicit value → ``QUINTESSENTIA_MODEL`` → runnable folders in ``<root>/models``
    (Qwen3.5 first) → a cached ``Qwen/Qwen3.5-9B`` snapshot.
    """
    value = str(model) if model else os.environ.get("QUINTESSENTIA_MODEL")
    if value:
        p = Path(value).expanduser()
        if p.exists():
            p = runtime_model_dir(p)
            check_supported(p)
            return p.resolve()
        from .runtime_config import model_storage_dir
        candidate = model_storage_dir(root)/value
        if candidate.is_dir():
            candidate = runtime_model_dir(candidate)
            check_supported(candidate)
            return candidate.resolve()
        if value.isdecimal():
            choices = local_model_candidates(root)
            index = int(value)-1
            if not 0 <= index < len(choices):
                raise ModelNotFoundError("Model number is outside the current `quintessentia models` list")
            selected = runtime_model_dir(choices[index])
            check_supported(selected)
            return selected.resolve()
        named = [p for p in local_model_candidates(root) if p.name == value]
        if len(named) == 1:
            selected = runtime_model_dir(named[0])
            check_supported(selected)
            return selected.resolve()
        if len(named) > 1:
            raise ModelNotFoundError("Several model directories have that name; use a full path or current catalog number")
        if _looks_like_repo_id(value):
            snap = hf_snapshot(value, allow_download=allow_download)
            check_supported(snap)
            return snap
        raise ModelNotFoundError(f"Model folder not found: {value}")

    local = find_local_models(root)
    if local:
        return local[0].resolve()
    try:
        snap = hf_snapshot(DEFAULT_MODEL_ID, allow_download=False)
        check_supported(snap)
        return snap
    except Exception:
        pass
    raise ModelNotFoundError(
        f"No supported model found in the configured model library. Pass `--model <folder>` or "
        f"`--model {DEFAULT_MODEL_ID}` to download the recommended model from Hugging Face."
    )


# --------------------------------------------------------------------------------------
# Positioned-read safetensors access & parallel NVMe pinned slice pool (no mmap)
# --------------------------------------------------------------------------------------

_ST_DTYPES = {
    "BF16": ("bfloat16", 2),
    "F16": ("float16", 2),
    "F32": ("float32", 4),
    "F64": ("float64", 8),
    "F8_E4M3": ("float8_e4m3fn", 1),
    "F8_E5M2": ("float8_e5m2", 1),
    "I64": ("int64", 8),
    "I32": ("int32", 4),
    "I16": ("int16", 2),
    "I8": ("int8", 1),
    "U8": ("uint8", 1),
    "BOOL": ("bool", 1),
}


def read_safetensors_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Returns ``(header, data_offset)`` of a safetensors file."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        (n,) = struct.unpack("<Q", head)
        if n <= 0 or n > 256 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {n}")
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


_PREAD_FADVISE_MIN_BYTES = 262144  # 256 KiB — skip tiny header/metadata reads
_PREAD_FADVISE_STATS: dict[str, int] = {"calls": 0, "bytes": 0}
_DIRECT_IO_STATS: dict[str, int] = {"calls": 0, "bytes": 0, "fallbacks": 0}
_LIBC_PREAD = None
_LIBC_PREAD_INIT = False


def pread_fadvise_stats() -> dict[str, int]:
    """Return telemetry of POSIX_FADV_DONTNEED page-cache evictions after positioned reads."""
    return dict(_PREAD_FADVISE_STATS)


def direct_io_stats() -> dict[str, int]:
    """Return telemetry of Linux O_DIRECT aligned positioned reads (0 page-cache footprint)."""
    return dict(_DIRECT_IO_STATS)


def _get_libc_pread():
    global _LIBC_PREAD, _LIBC_PREAD_INIT
    if _LIBC_PREAD_INIT:
        return _LIBC_PREAD
    _LIBC_PREAD_INIT = True
    if os.name != "posix" or not hasattr(os, "O_DIRECT"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        fn = libc.pread
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        fn.restype = ctypes.c_ssize_t
        _LIBC_PREAD = fn
    except Exception:
        _LIBC_PREAD = None
    return _LIBC_PREAD


def _pread_or_seek_into(f: Any, abs_offset: int, view: memoryview, path: str) -> None:
    total = len(view)
    if total == 0:
        return
    if hasattr(os, "pread"):
        done = 0
        fd = f.fileno()
        has_fadv = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
        # Read in bounded 16 MiB chunks and evict each chunk from Linux page cache immediately so
        # reading a 2 GiB BF16 lm_head never spikes vmmemWSL by +4 GiB (2 GiB bytes + 2 GiB page cache)!
        chunk_cap = 16 * 1024 * 1024
        while done < total:
            req = min(total - done, chunk_cap)
            c_off = abs_offset + done
            chunk = os.pread(fd, req, c_off)
            if not chunk:
                raise OSError(f"{path}: unexpected EOF at offset {c_off}")
            clen = len(chunk)
            view[done : done + clen] = chunk
            del chunk
            done += clen
            if has_fadv and clen >= _PREAD_FADVISE_MIN_BYTES:
                try:
                    os.posix_fadvise(fd, c_off, clen, os.POSIX_FADV_DONTNEED)
                    _PREAD_FADVISE_STATS["calls"] += 1
                    _PREAD_FADVISE_STATS["bytes"] += clen
                except OSError:
                    pass
    else:
        f.seek(abs_offset)
        done = 0
        while done < total:
            got = f.readinto(view[done:])
            if not got:
                raise OSError(f"{path}: unexpected EOF at offset {abs_offset + done}")
            done += got


class PreadSafetensorsReader:
    """Reads named tensors with positioned file reads; keeps a small LRU of open file handles."""

    def __init__(self, max_handles: int = 8, max_read_bytes: int = 1024 * 1024):
        self.max_handles = max(1, int(max_handles))
        self.max_read_bytes = int(max_read_bytes)
        if self.max_read_bytes <= 0:
            raise ValueError("max_read_bytes must be positive")
        self._handles: "OrderedDict[str, Any]" = OrderedDict()
        self._headers: dict[str, tuple[dict[str, Any], int]] = {}
        self._lock = threading.Lock()
        self._slice_stats = dict(slices=0, requested_bytes=0, read_bytes=0, read_calls=0,
                                 max_read_bytes=0, max_slice_bytes=0, max_scratch_bytes=0)

    def _header(self, path: str) -> tuple[dict[str, Any], int]:
        hdr = self._headers.get(path)
        if hdr is None:
            hdr = read_safetensors_header(path)
            self._headers[path] = hdr
        return hdr

    def _file(self, path: str):
        f = self._handles.get(path)
        if f is None:
            f = open(path, "rb", buffering=0)
            self._handles[path] = f
            while len(self._handles) > self.max_handles:
                _, old = self._handles.popitem(last=False)
                old.close()
        else:
            self._handles.move_to_end(path)
        return f

    def tensor_span(self, path: str | Path, key: str) -> tuple[str, int, int, str, tuple[int, ...]]:
        """Returns ``(path_str, abs_offset, nbytes, torch_dtype_name, shape)``."""
        p = str(path)
        with self._lock:
            header, base = self._header(p)
        meta = header.get(key)
        if meta is None:
            raise KeyError(f"{key} not in {p}")
        dtype_name, _ = _ST_DTYPES[meta["dtype"]]
        start, end = meta["data_offsets"]
        return p, int(base + start), int(end - start), dtype_name, tuple(int(x) for x in meta["shape"])

    def read_tensor(self, path: str | Path, key: str):
        import torch

        path = str(path)
        with self._lock:
            header, base = self._header(path)
            meta = header.get(key)
            if meta is None:
                raise KeyError(f"{key} not in {path}")
            dtype_name, _ = _ST_DTYPES[meta["dtype"]]
            start, end = meta["data_offsets"]
            buf = pooled_bytes(end - start)
            f = self._file(path)
            self._read_slice_range(f, base + start, memoryview(buf).cast('B'), path)
        t = torch.frombuffer(buf, dtype=getattr(torch, dtype_name)) if buf else pooled_empty(0, dtype=getattr(torch, dtype_name))
        return t.reshape(meta["shape"])

    def read_entries(self, entries: dict[str, tuple[str, str]]) -> dict[str, Any]:
        """Reads ``{name: (file, stored_key)}`` into ``{name: tensor}``."""
        return {name: self.read_tensor(path, key) for name, (path, key) in entries.items()}

    def matrix_io_stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._slice_stats)

    def _read_slice_range(self, f, offset, target, path):
        """Called under the reader lock; each physical read has a fixed cap."""
        for start in range(0, len(target), self.max_read_bytes):
            end = min(len(target), start + self.max_read_bytes)
            _pread_or_seek_into(f, offset + start, target[start:end], path)
            count = end - start
            self._slice_stats["read_calls"] += 1
            self._slice_stats["read_bytes"] += count
            self._slice_stats["max_read_bytes"] = max(self._slice_stats["max_read_bytes"], count)

    def read_matrix_slice(self, path: str | Path, key: str, r0: int, r1: int,
                          c0: int = 0, c1: int | None = None):
        """Read a rectangle of a stored matrix without mapping/loading the matrix.

        Dense column selections coalesce into bounded row stripes to avoid a
        syscall per row. Sparse selections read only their requested columns.
        The result is caller-sized; optional I/O scratch is <= max_read_bytes.
        """
        import torch

        path = str(path)
        with self._lock:
            header, base = self._header(path)
            meta = header[key]
            shape = meta["shape"]
            if len(shape) != 2:
                raise ValueError(f"{key}: matrix slicing requires two dimensions")
            n, k = shape
            c1 = k if c1 is None else c1
            if not (0 <= r0 <= r1 <= n and 0 <= c0 <= c1 <= k):
                raise ValueError(f"{key}: matrix slice is outside its shape {shape}")
            dtype_name, item_bytes = _ST_DTYPES[meta["dtype"]]
            start, end = meta["data_offsets"]
            if end - start != n * k * item_bytes:
                raise ValueError(f"{key}: stored byte extent does not match matrix shape")
            rows, cols = r1 - r0, c1 - c0
            width, stride = cols * item_bytes, k * item_bytes
            buf = pooled_bytes(rows * width)
            target = memoryview(buf).cast('B')
            self._slice_stats["slices"] += 1
            self._slice_stats["requested_bytes"] += len(buf)
            self._slice_stats["max_slice_bytes"] = max(self._slice_stats["max_slice_bytes"], len(buf))
            if rows and cols:
                f = self._file(path)
                offset = base + start
                if cols == k:
                    self._read_slice_range(f, offset + r0 * stride, target, path)
                elif cols * 8 >= k and stride <= self.max_read_bytes:
                    stripe_rows = max(1, self.max_read_bytes // stride)
                    for row in range(r0, r1, stripe_rows):
                        count = min(stripe_rows, r1-row)
                        scratch = pooled_bytes(count * stride)
                        view = memoryview(scratch).cast('B')
                        self._slice_stats["max_scratch_bytes"] = max(self._slice_stats["max_scratch_bytes"], len(scratch))
                        self._read_slice_range(f, offset + row*stride, view, path)
                        for j in range(count):
                            dst = (row-r0+j)*width
                            src = j*stride + c0*item_bytes
                            target[dst:dst+width] = view[src:src+width]
                        del view, scratch
                else:
                    for row in range(r0, r1):
                        dst = (row-r0)*width
                        self._read_slice_range(f, offset + row*stride + c0*item_bytes,
                                               target[dst:dst+width], path)
        dtype = getattr(torch, dtype_name)
        return (torch.frombuffer(buf, dtype=dtype).reshape(rows, cols) if buf
                else pooled_empty((rows, cols), dtype=dtype))

    def __call__(self, model_dir: str, stem: str, names: Iterable[str]) -> dict[str, Any]:
        """``weight_reader`` protocol used by the engine: reads ``<model_dir>/<stem>.safetensors``."""
        path = str(Path(model_dir) / f"{stem}.safetensors")
        return {k: self.read_tensor(path, k) for k in names}

    def close(self) -> None:
        with self._lock:
            for f in self._handles.values():
                try:
                    f.close()
                except OSError:
                    pass
            self._handles.clear()
            self._headers.clear()


def _canonical_device(device: Any):
    import torch

    d = torch.device(device) if device is not None else torch.device("cpu")
    if d.type == "cuda" and d.index is None:
        return torch.device("cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0)
    return d


class _ParallelSliceStagingPool:
    """Double-buffered pinned host staging + 4-worker NVMe positioned-read pool (zero mmap, zero races)."""

    def __init__(self, slot_bytes: int, device: Any, workers: int = _IO_WORKERS):
        import torch

        self.device = _canonical_device(device)
        self.use_cuda = self.device.type == "cuda"
        self.workers = max(1, int(workers))
        self.slot_bytes = max(4096, int(slot_bytes))
        self._slots = [
            pooled_empty(self.slot_bytes, dtype=torch.uint8, pin_memory=self.use_cuda, pool_tag='io_staging')
            for _ in range(2 if self.use_cuda else 1)
        ]
        self._views = [memoryview(s.numpy()) for s in self._slots]
        self._events = [torch.cuda.Event() if self.use_cuda else None for _ in self._slots]
        self._in_flight = [False] * len(self._slots)
        self._slot_locks = [threading.Lock() for _ in self._slots]
        self._cursor_lock = threading.Lock()
        self._cursor = 0

        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._handle_queues: dict[str, queue.SimpleQueue] = {}
        self._all_handles: list[Any] = []
        # Native Linux O_DIRECT aligned read pools (0 page cache, 0 fadvise lock contention)
        self._direct_supported: dict[str, bool] = {}
        self._direct_queues: dict[str, queue.SimpleQueue] = {}
        self._all_direct_resources: list[tuple[int, mmap.mmap]] = []

    def _borrow_handle(self, path: str):
        with self._lock:
            q = self._handle_queues.get(path)
            if q is None:
                q = queue.SimpleQueue()
                self._handle_queues[path] = q
        try:
            return q.get_nowait(), q
        except queue.Empty:
            f = open(path, "rb", buffering=0)
            with self._lock:
                self._all_handles.append(f)
            return f, q

    @staticmethod
    def _alloc_page_aligned(size: int) -> tuple[bytearray, int, int]:
        """Allocates a 4096-byte page-aligned buffer without calling `mmap.mmap`."""
        cap = max(4096, (int(size) + 4095) & ~4095)
        raw = pooled_bytes(cap + 4096, tag='direct_io')
        base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(raw))
        pad = (-base_ptr) & 4095
        return raw, pad, base_ptr + pad

    def _probe_direct_path(self, path: str) -> bool:
        with self._lock:
            cached = self._direct_supported.get(path)
            if cached is not None:
                return cached
        pread_fn = _get_libc_pread()
        ok = False
        if pread_fn is not None and os.environ.get("QUINTESSENTIA_DISABLE_O_DIRECT", "0") != "1":
            fd = -1
            try:
                if os.path.getsize(path) >= 4096:
                    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                    _raw, _pad, ptr = self._alloc_page_aligned(4096)
                    n = pread_fn(fd, ptr, 4096, 0)
                    ok = (n == 4096)
            except OSError:
                ok = False
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        with self._lock:
            self._direct_supported[path] = ok
            if ok and path not in self._direct_queues:
                self._direct_queues[path] = queue.SimpleQueue()
        return ok

    def _borrow_direct(self, path: str, min_aligned_bytes: int):
        with self._lock:
            q = self._direct_queues[path]
        try:
            fd, buf, pad, ptr, cap = q.get_nowait()
        except queue.Empty:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            cap = max(1024 * 1024, (min_aligned_bytes + 4095) & ~4095)
            try:
                buf, pad, ptr = self._alloc_page_aligned(cap)
            except BaseException:
                os.close(fd)
                raise
            with self._lock:
                self._all_direct_resources.append((fd, None))
        if min_aligned_bytes > cap:
            new_cap = max((min_aligned_bytes + 4095) & ~4095, cap * 2)
            try:
                new_buf, new_pad, new_ptr = self._alloc_page_aligned(new_cap)
            except BaseException:
                q.put((fd, buf, pad, ptr, cap))
                raise
            buf, pad, ptr = new_buf, new_pad, new_ptr
            cap = new_cap
        return fd, buf, pad, ptr, cap, q

    def _read_one_direct(self, path: str, abs_offset: int, dst_view: memoryview) -> bool:
        length = len(dst_view)
        if length == 0:
            return True
        pread_fn = _get_libc_pread()
        if pread_fn is None:
            return False
        a_off = abs_offset & ~4095
        head = abs_offset - a_off
        a_len = ((head + length + 4095) & ~4095)
        try:
            fd, buf, pad, ptr, cap, q = self._borrow_direct(path, a_len)
        except PoolExhausted:
            # Aligned O_DIRECT scratch is optional. The caller can positioned-
            # read into its existing staging slot without another arena copy.
            _DIRECT_IO_STATS['fallbacks'] += 1
            return False
        try:
            done = 0
            while done < a_len:
                n = pread_fn(fd, ptr + done, a_len - done, a_off + done)
                if n < 0:
                    _DIRECT_IO_STATS["fallbacks"] += 1
                    return False
                if n == 0:
                    break
                done += int(n)
            if done < head + length:
                _DIRECT_IO_STATS["fallbacks"] += 1
                return False
            with memoryview(buf).cast('B') as mv:
                dst_view[:] = mv[pad + head : pad + head + length]
            _DIRECT_IO_STATS["calls"] += 1
            _DIRECT_IO_STATS["bytes"] += length
            return True
        finally:
            q.put((fd, buf, pad, ptr, cap))

    def _read_one(self, task: tuple[str, int, int, int], view: memoryview) -> None:
        path, abs_offset, dst_offset, length = task
        dst = view[dst_offset : dst_offset + length]
        if length >= 4096 and self._probe_direct_path(path):
            if self._read_one_direct(path, abs_offset, dst):
                return
        f, q = self._borrow_handle(path)
        try:
            _pread_or_seek_into(f, abs_offset, dst, path)
        finally:
            q.put(f)

    def _ensure_capacity(self, needed_bytes: int) -> None:
        import torch

        if needed_bytes <= self.slot_bytes:
            return
        if self.use_cuda:
            for i, in_f in enumerate(self._in_flight):
                if in_f and self._events[i] is not None:
                    self._events[i].synchronize()
                    self._in_flight[i] = False
        self.slot_bytes = max(needed_bytes, self.slot_bytes * 2)
        self._slots = [
            pooled_empty(self.slot_bytes, dtype=torch.uint8, pin_memory=self.use_cuda)
            for _ in range(len(self._slots))
        ]
        self._views = [memoryview(s.numpy()) for s in self._slots]

    @staticmethod
    def _coalesce_tasks(
        tasks: list[tuple[str, int, int, int]], max_chunk_bytes: int = 8 * 1024 * 1024
    ) -> list[tuple[str, int, int, int]]:
        if len(tasks) <= 1:
            return tasks
        # Elevator sort by (file, offset) turns scattered expert reads into sequential sweeps.
        tasks = sorted(tasks, key=lambda t: (t[0], t[1]))
        merged: list[tuple[str, int, int, int]] = []
        cur_p, cur_off, cur_dst, cur_n = tasks[0]
        for p, off, dst, n in tasks[1:]:
            if (
                p == cur_p
                and off == cur_off + cur_n
                and dst == cur_dst + cur_n
                and cur_n + n <= max_chunk_bytes
            ):
                cur_n += n
            else:
                merged.append((cur_p, cur_off, cur_dst, cur_n))
                cur_p, cur_off, cur_dst, cur_n = p, off, dst, n
        merged.append((cur_p, cur_off, cur_dst, cur_n))
        return merged

    def fetch_to_device(
        self,
        tasks: list[tuple[str, int, int, int]],
        total_bytes: int,
        on_cpu_ready: Any = None,
    ):
        """Executes ``[(path, abs_offset, dst_offset, nbytes), ...]`` into a pinned slot and copies to device."""
        import torch

        if total_bytes <= 0 or not tasks:
            return torch.empty(0, dtype=torch.uint8, device=self.device)
        tasks = self._coalesce_tasks(tasks)
        with self._cursor_lock:
            if total_bytes > self.slot_bytes:
                for sl in self._slot_locks:
                    sl.acquire()
                try:
                    self._ensure_capacity(total_bytes)
                finally:
                    for sl in self._slot_locks:
                        sl.release()
            idx = self._cursor
            self._cursor = (self._cursor + 1) % len(self._slots)
            slot_lock = self._slot_locks[idx]

        with slot_lock:
            if self.use_cuda and self._in_flight[idx] and self._events[idx] is not None:
                self._events[idx].synchronize()
                self._in_flight[idx] = False

            view = self._views[idx]
            if len(tasks) == 1 or self.workers == 1:
                for t in tasks:
                    self._read_one(t, view)
            else:
                with self._lock:
                    if self._pool is None:
                        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="quintessentia-moe-io")
                    pool = self._pool
                list(pool.map(lambda t: self._read_one(t, view), tasks))

            src_u8 = self._slots[idx][:total_bytes]
            if self.use_cuda:
                dst_u8 = src_u8.to(device=self.device, non_blocking=True)
                self._events[idx].record(torch.cuda.current_stream(self.device))
                self._in_flight[idx] = True
                if on_cpu_ready is not None:
                    on_cpu_ready(src_u8)
                return dst_u8
            if on_cpu_ready is not None:
                on_cpu_ready(src_u8)
            return src_u8.clone()

    def close(self) -> None:
        if self.use_cuda:
            for i, in_f in enumerate(self._in_flight):
                if in_f and self._events[i] is not None:
                    try:
                        self._events[i].synchronize()
                    except Exception:
                        pass
                    self._in_flight[i] = False
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        with self._lock:
            for f in self._all_handles:
                try:
                    f.close()
                except OSError:
                    pass
            self._all_handles.clear()
            self._handle_queues.clear()
            for fd, buf in self._all_direct_resources:
                try:
                    buf.close()
                except Exception:
                    pass
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self._all_direct_resources.clear()
            self._direct_queues.clear()
            self._direct_supported.clear()
        self._views.clear()
        self._slots.clear()


# --------------------------------------------------------------------------------------
# GGUF block dequantization (extended ggml types + NVRTC BF16 CUDA fast path)
# --------------------------------------------------------------------------------------

_EXTRA_GGML_BLOCKS = {
    GGML_TYPE_Q5_0: ("Q5_0", 32, 22),
    GGML_TYPE_Q5_1: ("Q5_1", 32, 24),
    GGML_TYPE_Q8_1: ("Q8_1", 32, 36),
    GGML_TYPE_Q8_K: ("Q8_K", 256, 292),
    GGML_TYPE_TQ1_0: ("TQ1_0", 256, 54),
    GGML_TYPE_TQ2_0: ("TQ2_0", 256, 66),
    GGML_TYPE_MXFP4: ("MXFP4", 32, 17),
}
_MXFP4_DOUBLED_LEVELS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0)

_NVRTC_GGUF_CU = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16_rne(float val) {
    unsigned int bits = __float_as_uint(val);
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) return 0x7fc0u;
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (unsigned short)(bits >> 16);
}
__device__ __forceinline__ float bf16_round(float val) {
    return bf16_to_f32(f32_to_bf16_rne(val));
}
__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    unsigned int sign = (unsigned int)(h & 0x8000u) << 16;
    unsigned int exp  = (h >> 10) & 0x1fu;
    unsigned int mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        while ((mant & 0x0400u) == 0u) { mant <<= 1; exp -= 1u; }
        exp += 1u; mant &= ~0x0400u;
    } else if (exp == 31u) {
        return __uint_as_float(sign | 0x7f800000u | (mant << 13));
    }
    exp = exp + (127u - 15u);
    return __uint_as_float(sign | (exp << 23) | (mant << 13));
}
__device__ __forceinline__ unsigned short rd_u16(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

extern "C" __global__ void deq_q8_0_bf16(const unsigned char* __restrict__ src, unsigned short* __restrict__ dst, int nb) {
    int b = blockIdx.x;
    if (b >= nb) return;
    int t = threadIdx.x;
    const unsigned char* p = src + (long long)b * 34;
    float d = bf16_round(fp16_to_f32(rd_u16(p)));
    int q = (int)((signed char)p[2 + t]);
    dst[(long long)b * 32 + t] = f32_to_bf16_rne(d * (float)q);
}

extern "C" __global__ void deq_q4_0_bf16(const unsigned char* __restrict__ src, unsigned short* __restrict__ dst, int nb) {
    int b = blockIdx.x;
    if (b >= nb) return;
    int t = threadIdx.x;
    const unsigned char* p = src + (long long)b * 18;
    float d = bf16_round(fp16_to_f32(rd_u16(p)));
    unsigned char byte = p[2 + (t & 15)];
    int nib = (t < 16) ? (byte & 0xF) : (byte >> 4);
    dst[(long long)b * 32 + t] = f32_to_bf16_rne(d * (float)(nib - 8));
}

extern "C" __global__ void deq_q4_k_bf16(const unsigned char* __restrict__ src, unsigned short* __restrict__ dst, int nb) {
    int b = blockIdx.x;
    if (b >= nb) return;
    int t = threadIdx.x;
    const unsigned char* p = src + (long long)b * 144;
    float d = fp16_to_f32(rd_u16(p));
    float dmin = fp16_to_f32(rd_u16(p + 2));
    const unsigned char* sc = p + 4;
    int sub = t >> 5;
    int in_sub = t & 31;
    unsigned int s_val, m_val;
    if (sub < 4) {
        s_val = sc[sub] & 63u;
        m_val = sc[sub + 4] & 63u;
    } else {
        s_val = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4);
        m_val = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4);
    }
    int chunk = sub >> 1;
    int shift = (sub & 1) * 4;
    int q = (p[16 + chunk * 32 + in_sub] >> shift) & 0xF;
    float dl = bf16_round(d * (float)s_val);
    float ml = bf16_round(dmin * (float)m_val);
    dst[(long long)b * 256 + t] = f32_to_bf16_rne(bf16_round(dl * (float)q) - ml);
}

extern "C" __global__ void deq_q5_k_bf16(const unsigned char* __restrict__ src, unsigned short* __restrict__ dst, int nb) {
    int b = blockIdx.x;
    if (b >= nb) return;
    int t = threadIdx.x;
    const unsigned char* p = src + (long long)b * 176;
    float d = fp16_to_f32(rd_u16(p));
    float dmin = fp16_to_f32(rd_u16(p + 2));
    const unsigned char* sc = p + 4;
    int sub = t >> 5;
    int in_sub = t & 31;
    unsigned int s_val, m_val;
    if (sub < 4) {
        s_val = sc[sub] & 63u;
        m_val = sc[sub + 4] & 63u;
    } else {
        s_val = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4);
        m_val = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4);
    }
    int chunk = sub >> 1;
    int shift = (sub & 1) * 4;
    int low = (p[48 + chunk * 32 + in_sub] >> shift) & 0xF;
    int high = (p[16 + in_sub] >> sub) & 1;
    int q = low | (high << 4);
    float dl = bf16_round(d * (float)s_val);
    float ml = bf16_round(dmin * (float)m_val);
    dst[(long long)b * 256 + t] = f32_to_bf16_rne(bf16_round(dl * (float)q) - ml);
}

extern "C" __global__ void deq_q6_k_bf16(const unsigned char* __restrict__ src, unsigned short* __restrict__ dst, int nb) {
    int b = blockIdx.x;
    if (b >= nb) return;
    int t = threadIdx.x;
    const unsigned char* p = src + (long long)b * 210;
    float d = fp16_to_f32(rd_u16(p + 208));
    int scale_idx = t >> 4;
    int half_blk = t >> 7;
    int quad = (t & 127) >> 5;
    int in32 = t & 31;
    unsigned char ql_b = p[half_blk * 64 + (quad & 1) * 32 + in32];
    int low = (ql_b >> ((quad >> 1) * 4)) & 0xF;
    unsigned char qh_b = p[128 + half_blk * 32 + in32];
    int high = (qh_b >> (quad * 2)) & 3;
    int q = (low | (high << 4)) - 32;
    float sc = bf16_round(d * (float)((signed char)p[192 + scale_idx]));
    dst[(long long)b * 256 + t] = f32_to_bf16_rne(sc * (float)q);
}
"""

_NVRTC_GGUF_SPECS = {
    GGML_TYPE_Q8_0: (b"deq_q8_0_bf16", 34, 32),
    GGML_TYPE_Q4_0: (b"deq_q4_0_bf16", 18, 32),
    GGML_TYPE_Q4_K: (b"deq_q4_k_bf16", 144, 256),
    GGML_TYPE_Q5_K: (b"deq_q5_k_bf16", 176, 256),
    GGML_TYPE_Q6_K: (b"deq_q6_k_bf16", 210, 256),
}
_NVRTC_GGUF_LOCK = threading.Lock()
_NVRTC_GGUF_MODS: dict[int, tuple[Any, dict[int, tuple[ctypes.c_void_p, int, int]]] | None] = {}


def _get_nvrtc_gguf_kernels(device: Any):
    import torch

    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    dev_idx = 0 if dev.index is None else int(dev.index)
    if dev_idx in _NVRTC_GGUF_MODS:
        return _NVRTC_GGUF_MODS[dev_idx]
    with _NVRTC_GGUF_LOCK:
        if dev_idx in _NVRTC_GGUF_MODS:
            return _NVRTC_GGUF_MODS[dev_idx]
        try:
            from src.quintessentia_nvrtc import PTX_CACHE_DIR, _load_driver_and_nvrtc

            nvcuda, nvrtc = _load_driver_and_nvrtc()
            with torch.cuda.device(dev_idx):
                _ = torch.empty(1, device=f"cuda:{dev_idx}")
                major, minor = torch.cuda.get_device_capability(dev_idx)
                src_bytes = _NVRTC_GGUF_CU.encode("utf-8")
                digest = hashlib.sha256(src_bytes).hexdigest()[:16]
                PTX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file = PTX_CACHE_DIR / f"gguf_dequant_sm{major}{minor}_{digest}.ptx"
                if cache_file.is_file():
                    raw_ptx = cache_file.read_bytes()
                    if not raw_ptx.endswith(b"\x00"):
                        raw_ptx += b"\x00"
                else:
                    prog = ctypes.c_void_p()
                    if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"gguf_deq.cu", 0, None, None) != 0:
                        raise RuntimeError("nvrtcCreateProgram failed")
                    try:
                        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{major}{minor}".encode("utf-8"))
                        if nvrtc.nvrtcCompileProgram(prog, 1, opts) != 0:
                            raise RuntimeError("nvrtcCompileProgram failed")
                        sz = ctypes.c_size_t()
                        nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
                        ptx_buf = ctypes.create_string_buffer(sz.value)
                        nvrtc.nvrtcGetPTX(prog, ptx_buf)
                        raw_ptx = ptx_buf.raw
                    finally:
                        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_bytes(raw_ptx)
                    os.replace(tmp, cache_file)

                mod = ctypes.c_void_p()
                ptx_c = ctypes.create_string_buffer(raw_ptx)
                if nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(ptx_c, ctypes.c_void_p)) != 0:
                    raise RuntimeError("cuModuleLoadData failed")
                fns: dict[int, tuple[ctypes.c_void_p, int, int]] = {}
                for gt, (kname, bb, be) in _NVRTC_GGUF_SPECS.items():
                    fn = ctypes.c_void_p()
                    if nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, kname) != 0:
                        raise RuntimeError(f"cuModuleGetFunction({kname!r}) failed")
                    fns[gt] = (fn, bb, be)
                _NVRTC_GGUF_MODS[dev_idx] = (nvcuda, fns)
        except Exception:
            _NVRTC_GGUF_MODS[dev_idx] = None
        return _NVRTC_GGUF_MODS[dev_idx]


def dequantize_gguf_tensor(u8: Any, ggml_type: int, dtype: Any = None):
    """Dequantizes flat ``uint8`` GGUF block bytes into flat values of ``dtype``."""
    import torch
    from transformers.integrations.gguf.dequant import GGML_BLOCK, dequantize

    if dtype is None:
        dtype = torch.float32
    if u8.numel() == 0:
        return torch.empty(0, dtype=dtype, device=u8.device)

    if u8.is_cuda and dtype == torch.bfloat16 and ggml_type in _NVRTC_GGUF_SPECS:
        kern_pack = _get_nvrtc_gguf_kernels(u8.device)
        if kern_pack is not None:
            nvcuda, fns = kern_pack
            fn, block_bytes, block_elems = fns[ggml_type]
            if not u8.is_contiguous():
                u8 = u8.contiguous()
            nb = u8.numel() // block_bytes
            out = torch.empty(nb * block_elems, dtype=torch.bfloat16, device=u8.device)
            stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(u8.device).cuda_stream)
            c_src = ctypes.c_uint64(u8.data_ptr())
            c_dst = ctypes.c_uint64(out.data_ptr())
            c_nb = ctypes.c_int(nb)
            params = (ctypes.c_void_p * 3)(
                ctypes.cast(ctypes.byref(c_src), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_dst), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(c_nb), ctypes.c_void_p),
            )
            rc = nvcuda.cuLaunchKernel(fn, nb, 1, 1, block_elems, 1, 1, 0, stream_ptr, params, None)
            if rc == 0:
                return out

    if ggml_type in GGML_BLOCK:
        return dequantize(u8, ggml_type, dtype=dtype)

    if ggml_type == GGML_TYPE_Q5_0:
        blocks = u8.reshape(-1, 22)
        d = blocks[:, 0:2].contiguous().view(torch.float16).to(dtype)
        qh = blocks[:, 2:6].unsqueeze(-1) >> torch.arange(8, device=u8.device, dtype=torch.uint8)
        high = (qh.reshape(-1, 32) & 1) << 4
        qs = blocks[:, 6:22]
        low = torch.cat([qs & 0xF, qs >> 4], dim=1)
        q = (low | high).to(torch.int8) - 16
        return (d * q).reshape(-1)

    if ggml_type == GGML_TYPE_Q5_1:
        blocks = u8.reshape(-1, 24)
        d = blocks[:, 0:2].contiguous().view(torch.float16).to(dtype)
        m = blocks[:, 2:4].contiguous().view(torch.float16).to(dtype)
        qh = blocks[:, 4:8].unsqueeze(-1) >> torch.arange(8, device=u8.device, dtype=torch.uint8)
        high = (qh.reshape(-1, 32) & 1) << 4
        qs = blocks[:, 8:24]
        low = torch.cat([qs & 0xF, qs >> 4], dim=1)
        q = low | high
        return (d * q + m).reshape(-1)

    if ggml_type == GGML_TYPE_Q8_1:
        blocks = u8.reshape(-1, 36)
        d = blocks[:, 0:2].contiguous().view(torch.float16).to(dtype)
        qs = blocks[:, 4:36].view(torch.int8)
        return (d * qs).reshape(-1)

    if ggml_type == GGML_TYPE_Q8_K:
        blocks = u8.reshape(-1, 292)
        d = blocks[:, 0:4].contiguous().view(torch.float32)
        qs = blocks[:, 4:260].view(torch.int8)
        return (d * qs.float()).to(dtype).reshape(-1)

    if ggml_type == GGML_TYPE_TQ1_0:
        blocks = u8.reshape(-1, 54)
        nb = blocks.shape[0]
        pow5 = torch.tensor([1, 3, 9, 27, 81], device=u8.device, dtype=torch.int32).view(1, 5, 1)
        pow4 = torch.tensor([1, 3, 9, 27], device=u8.device, dtype=torch.int32).view(1, 4, 1)
        qs32 = blocks[:, 0:32].to(torch.int32).unsqueeze(1)
        p1 = ((((qs32 * pow5) & 0xFF) * 3) >> 8).sub_(1).reshape(nb, 160)
        qs16 = blocks[:, 32:48].to(torch.int32).unsqueeze(1)
        p2 = ((((qs16 * pow5) & 0xFF) * 3) >> 8).sub_(1).reshape(nb, 80)
        qh4 = blocks[:, 48:52].to(torch.int32).unsqueeze(1)
        p3 = ((((qh4 * pow4) & 0xFF) * 3) >> 8).sub_(1).reshape(nb, 16)
        trits = torch.cat([p1, p2, p3], dim=1).to(torch.float32)
        d = blocks[:, 52:54].contiguous().view(torch.float16).to(torch.float32)
        return (d * trits).to(dtype).reshape(-1)

    if ggml_type == GGML_TYPE_TQ2_0:
        blocks = u8.reshape(-1, 66)
        nb = blocks.shape[0]
        chunks = blocks[:, 0:64].reshape(nb, 2, 32).unsqueeze(2)
        shifts = torch.tensor([0, 2, 4, 6], device=u8.device, dtype=torch.uint8).view(1, 1, 4, 1)
        trits = (((chunks >> shifts) & 3).to(torch.int8) - 1).reshape(nb, 256).to(torch.float32)
        d = blocks[:, 64:66].contiguous().view(torch.float16).to(torch.float32)
        return (d * trits).to(dtype).reshape(-1)

    if ggml_type == GGML_TYPE_I2_S:
        # Microsoft BitNet.cpp I2_S: 128-element interleaved 32-byte blocks (shifts 6,4,2,0; val - 1)
        # followed by a 32-byte trailer whose first 4 bytes store the per-tensor float32 scale.
        if u8.numel() < 32:
            return torch.empty(0, dtype=dtype, device=u8.device)
        data_bytes = int(u8.numel()) - 32
        scale = u8[data_bytes : data_bytes + 4].contiguous().view(torch.float32)
        blocks = u8[:data_bytes].reshape(-1, 32)
        trits = torch.cat(
            [
                ((blocks >> 6) & 3).to(torch.int8) - 1,
                ((blocks >> 4) & 3).to(torch.int8) - 1,
                ((blocks >> 2) & 3).to(torch.int8) - 1,
                (blocks & 3).to(torch.int8) - 1,
            ],
            dim=1,
        ).reshape(-1).to(torch.float32)
        return (trits * scale).to(dtype)

    if ggml_type == GGML_TYPE_MXFP4:
        nbytes = int(u8.numel())
        if u8.is_cuda and dtype == torch.bfloat16 and nbytes > 0 and (nbytes % 17) == 0:
            try:
                from src.quintessentia_mxfp4_nvrtc import launch_mxfp4_dequant_bf16
                return launch_mxfp4_dequant_bf16(u8, (nbytes // 17) * 32)
            except Exception:
                pass
        blocks = u8.reshape(-1, 17)
        exp_u8 = blocks[:, 0:1].to(torch.int32)
        bits = torch.where(exp_u8 < 2, 0x00200000 << exp_u8, (exp_u8 - 1) << 23)
        d = bits.view(torch.float32)
        qs = blocks[:, 1:17]
        nibs = torch.cat([qs & 0xF, qs >> 4], dim=1).long()
        levels = torch.tensor(_MXFP4_DOUBLED_LEVELS, device=u8.device, dtype=torch.float32)
        return (d * levels[nibs]).to(dtype).reshape(-1)

    raise UnsupportedModelError(f"Unsupported ggml block type {ggml_type}")


def _expert_act(self_exp: Any, gate: Any, up: Any):
    """Applies 2-proj act, GPT-OSS clamped GLU, custom ``_apply_gate``, or standard SwiGLU/GeGLU."""
    import torch

    if gate is None:
        out = self_exp.act_fn(up)
    elif hasattr(self_exp, "alpha") and hasattr(self_exp, "limit"):
        limit = float(self_exp.limit)
        alpha = float(self_exp.alpha)
        g_c = gate.clamp(max=limit)
        u_c = up.clamp(min=-limit, max=limit)
        out = (u_c + 1.0) * (g_c * torch.sigmoid(g_c * alpha))
    else:
        custom_gate = getattr(type(self_exp), "_apply_gate", None)
        if custom_gate is not None and getattr(custom_gate, "__name__", "") != "_default_apply_gate":
            if getattr(self_exp, "is_concatenated", True):
                out = self_exp._apply_gate(torch.cat([gate, up], dim=-1))
            else:
                out = self_exp._apply_gate(torch.stack([gate, up], dim=-1).flatten(-2))
        else:
            out = self_exp.act_fn(gate) * up
    if getattr(self_exp, "has_post_expert_norm", False) and hasattr(self_exp, "norm"):
        out = self_exp.norm(out)
    return out


def _fast_moe_dispatch(
    self_exp: Any,
    hidden_states: Any,
    top_k_index: Any,
    top_k_weights: Any,
    num_exp: int,
    load_batch_fn: Any,
    *,
    bias_lookup_fn: Any = None,
    input_weighted: bool = False,
    packed_loader=None,
    layer_idx=None,
    fused_mxfp4_fn: Any = None,
    gpu_l1_fast_fn: Any = None,
    prefill_observer: Any = None,
    prefill_batch_size: int = _MAX_EXPERT_DEQUANT_BATCH,
):
    """Sync-free MoE router dispatch: batched GEMV/BMM for decode (T=1) and grouped batches for prefill."""
    import torch
    import torch.nn.functional as F

    if packed_loader is not None:
        fused = packed_loader.try_fused(layer_idx, hidden_states, top_k_index, top_k_weights, num_exp)
        if fused is not None:
            return fused
    T, D = hidden_states.shape
    if T == 0:
        return torch.zeros_like(hidden_states)

    if T == 1:
        if gpu_l1_fast_fn is not None and not input_weighted:
            out_l1 = gpu_l1_fast_fn(self_exp, hidden_states[0], top_k_index, top_k_weights)
            if out_l1 is not None:
                return out_l1.to(dtype=hidden_states.dtype)
        # Single-token decode: one D2H read of K integers, zero one_hot/torch.where syncs, batched cuBLAS calls.
        observe = getattr(packed_loader, "observed_route_rows", None)
        observed = observe(layer_idx, top_k_index) if observe is not None else None
        raw_k = observed[0] if observed is not None else top_k_index[0].tolist()
        valid_pos: list[int] = []
        exp_ids: list[int] = []
        for pos, eid in enumerate(raw_k):
            e_int = int(eid)
            if 0 <= e_int < num_exp:
                valid_pos.append(pos)
                exp_ids.append(e_int)
        if not exp_ids:
            return torch.zeros_like(hidden_states)

        comp_dtype = hidden_states.dtype
        w = top_k_weights[0, valid_pos]
        x = hidden_states[0]

        if fused_mxfp4_fn is not None and not input_weighted and hidden_states.device.type == "cuda":
            fused_out = fused_mxfp4_fn(self_exp, x, exp_ids, w)
            if fused_out is not None:
                return fused_out.to(dtype=hidden_states.dtype)

        def _run_t1_sub(sub_ids: list[int], sub_w: Any):
            gate_w, up_w, down_w = load_batch_fn(sub_ids, hidden_states.device, comp_dtype, True)
            biases = bias_lookup_fn(sub_ids, hidden_states.device, comp_dtype) if bias_lookup_fn is not None else None
            if input_weighted:
                x_k = (sub_w.unsqueeze(-1) * x.unsqueeze(0)).to(dtype=comp_dtype)  # (K, D)
                up_out = torch.bmm(up_w, x_k.unsqueeze(-1)).squeeze(-1)
                gate_out = torch.bmm(gate_w, x_k.unsqueeze(-1)).squeeze(-1) if gate_w is not None else None
            elif up_w.device.type == "cpu":
                x_k = x.unsqueeze(0).expand(up_w.shape[0], -1).unsqueeze(-1)
                up_out = torch.bmm(up_w, x_k).squeeze(-1)
                gate_out = torch.bmm(gate_w, x_k).squeeze(-1) if gate_w is not None else None
            else:
                up_out = torch.matmul(up_w, x)
                gate_out = torch.matmul(gate_w, x) if gate_w is not None else None
            if biases is not None:
                gb, ub, db = biases
                if gate_out is not None and gb is not None:
                    gate_out = gate_out + gb
                if ub is not None:
                    up_out = up_out + ub
            act = _expert_act(self_exp, gate_out, up_out)
            del gate_w, up_w
            out_k = torch.bmm(down_w, act.unsqueeze(-1)).squeeze(-1)
            del down_w
            if biases is not None and biases[2] is not None:
                out_k = out_k + biases[2]
            if input_weighted:
                return out_k.sum(dim=0, keepdim=True)
            return (sub_w.unsqueeze(-1) * out_k).sum(dim=0, keepdim=True).to(dtype=comp_dtype)

        if len(exp_ids) <= _MAX_EXPERT_DEQUANT_BATCH:
            return _run_t1_sub(exp_ids, w).to(dtype=hidden_states.dtype)

        acc = torch.zeros((1, D), dtype=torch.float32, device=hidden_states.device)
        for b0 in range(0, len(exp_ids), _MAX_EXPERT_DEQUANT_BATCH):
            sub_ids = exp_ids[b0 : b0 + _MAX_EXPERT_DEQUANT_BATCH]
            sub_w = w[b0 : b0 + _MAX_EXPERT_DEQUANT_BATCH]
            acc = acc + _run_t1_sub(sub_ids, sub_w).float()
        return acc.to(dtype=hidden_states.dtype)

    # Multi-token prefill: group token/slot indices on CPU in one transfer (zero per-expert GPU syncs).
    observed = getattr(packed_loader, 'observed_route_rows', None)
    idx_rows = observed(layer_idx, top_k_index) if observed is not None else None
    if idx_rows is None:
        idx_rows = top_k_index.detach().to(device="cpu").tolist()
    by_expert: dict[int, tuple[list[int], list[int]]] = {}
    for tok_i, row in enumerate(idx_rows):
        for k_pos, eid in enumerate(row):
            e_int = int(eid)
            if 0 <= e_int < num_exp:
                bucket = by_expert.get(e_int)
                if bucket is None:
                    bucket = ([], [])
                    by_expert[e_int] = bucket
                bucket[0].append(tok_i)
                bucket[1].append(k_pos)

    if not by_expert:
        return torch.zeros_like(hidden_states)

    if prefill_observer is not None:
        prefill_observer({eid: len(bucket[0]) for eid, bucket in by_expert.items()})

    hit_list = sorted(by_expert)
    dev = hidden_states.device
    comp_dtype = hidden_states.dtype
    is_short_step = T <= 4
    final_hidden_states = torch.zeros_like(hidden_states)

    flat_tok: list[int] = []
    flat_pos: list[int] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for exp_id in hit_list:
        tok_list, pos_list = by_expert[exp_id]
        nxt = cursor + len(tok_list)
        spans.append((cursor, nxt))
        flat_tok.extend(tok_list)
        flat_pos.extend(pos_list)
        cursor = nxt

    all_tok_gpu = torch.tensor(flat_tok, dtype=torch.long, device=dev)
    all_pos_gpu = torch.tensor(flat_pos, dtype=torch.long, device=dev)
    all_w_gpu = top_k_weights[all_tok_gpu, all_pos_gpu, None]

    eff_prefill_bs = (
        _MAX_EXPERT_DEQUANT_BATCH
        if is_short_step
        else max(_MAX_EXPERT_DEQUANT_BATCH, int(prefill_batch_size or _MAX_EXPERT_DEQUANT_BATCH))
    )
    for b0 in range(0, len(hit_list), eff_prefill_bs):
        batch_ids = hit_list[b0 : b0 + eff_prefill_bs]
        gate_w, up_w, down_w = load_batch_fn(batch_ids, dev, comp_dtype, is_short_step)
        biases = bias_lookup_fn(batch_ids, dev, comp_dtype) if bias_lookup_fn is not None else None
        for local_i in range(len(batch_ids)):
            s0, s1 = spans[b0 + local_i]
            token_idx = all_tok_gpu[s0:s1]
            w_slice = all_w_gpu[s0:s1]
            current_state = hidden_states.index_select(0, token_idx)
            if input_weighted:
                current_state = (current_state * w_slice).to(dtype=comp_dtype)
            gb = biases[0][local_i] if (biases is not None and biases[0] is not None) else None
            ub = biases[1][local_i] if (biases is not None and biases[1] is not None) else None
            db = biases[2][local_i] if (biases is not None and biases[2] is not None) else None
            up_out = F.linear(current_state, up_w[local_i], ub)
            gate_out = F.linear(current_state, gate_w[local_i], gb) if gate_w is not None else None
            act = _expert_act(self_exp, gate_out, up_out)
            current_hidden = F.linear(act, down_w[local_i], db)
            if not input_weighted:
                current_hidden = current_hidden * w_slice
            final_hidden_states.index_add_(0, token_idx, current_hidden.to(dtype=final_hidden_states.dtype))
        del gate_w, up_w, down_w

    return final_hidden_states


# --------------------------------------------------------------------------------------
# Hugging Face sharded checkpoints
# --------------------------------------------------------------------------------------

_HF_EXPERT_LEAF_RE = re.compile(
    r"^(mlp\.experts|feed_forward\.experts|block_sparse_moe\.experts|mixer\.experts)"
    r"\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w3|w2)\.weight$"
)
_HF_PACKED_EXPERT_LEAF_RE = re.compile(
    r"^(mlp\.experts|feed_forward\.experts|block_sparse_moe\.experts|mixer\.experts)"
    r"\.(gate_up_proj|up_proj|down_proj|gate_up_proj_bias|down_proj_bias"
    r"|gate_up_proj_blocks|gate_up_proj_scales|down_proj_blocks|down_proj_scales)(?:\.weight)?$"
)
_HF_EXPERT_ROLE = {
    "gate_proj": "gate",
    "w1": "gate",
    "up_proj": "up",
    "w3": "up",
    "down_proj": "down",
    "w2": "down",
}


class _HFExpertCacheAndLoader:
    """Contiguous single-arena VRAM LRU cache + 4-worker pinned loader for per-expert & 3D HF MoE shards."""

    def __init__(
        self,
        reader: PreadSafetensorsReader,
        routed_experts: dict[int, dict[int, dict[str, tuple[str, str]]]],
        packed_experts: dict[int, dict[str, tuple[str, str]]],
        device: Any,
        dtype: Any,
        budget_bytes: int,
    ):
        import torch

        self.device = _canonical_device(device)
        self.dtype = dtype
        self.elem_size = torch.empty((), dtype=dtype).element_size()
        self.hits = 0
        self.misses = 0
        self.has_gate = True
        self._biases: dict[int, tuple[Any, Any, Any]] = {}

        # Per-(layer_idx, exp_id) record: (mode, spans_tuple, raw_torch_dtype)
        # mode == "std3": (g_span, u_span, d_span) each (I, H) / (H, I)
        # mode == "std2": (u_span, d_span) for 2-proj NemotronH
        # mode == "tr_chunk": (gu_span (H, 2*I), d_span (I, H)) for Llama4
        # mode == "tr_inter": (gu_span (H, 2*I), d_span (I, H)) for GptOss
        self._spans: dict[tuple[int, int], tuple[str, tuple[tuple[str, int, int], ...], Any]] = {}
        self.num_experts_by_layer: dict[int, int] = {}
        inter_dim = 0
        hidden_dim = 0
        uniform_shapes = True
        max_expert_raw_bytes = 0

        for l_idx, by_id in routed_experts.items():
            self.num_experts_by_layer[l_idx] = len(by_id)
            for exp_id, parts in by_id.items():
                up, uoff, un, udt, ush = reader.tensor_span(*parts["up"])
                dp, doff, dn, ddt, dsh = reader.tensor_span(*parts["down"])
                if inter_dim == 0 and hidden_dim == 0:
                    inter_dim, hidden_dim = int(ush[0]), int(ush[1])
                if ush != (inter_dim, hidden_dim) or dsh != (hidden_dim, inter_dim) or udt != ddt:
                    uniform_shapes = False
                raw_dt = getattr(torch, udt)
                if "gate" in parts:
                    gp, goff, gn, gdt, gsh = reader.tensor_span(*parts["gate"])
                    if gsh != (inter_dim, hidden_dim) or gdt != udt:
                        uniform_shapes = False
                    self._spans[(l_idx, exp_id)] = ("std3", ((gp, goff, gn), (up, uoff, un), (dp, doff, dn)), raw_dt)
                    max_expert_raw_bytes = max(max_expert_raw_bytes, gn + un + dn)
                else:
                    self.has_gate = False
                    self._spans[(l_idx, exp_id)] = ("std2", ((up, uoff, un), (dp, doff, dn)), raw_dt)
                    max_expert_raw_bytes = max(max_expert_raw_bytes, un + dn)

        for l_idx, pmap in packed_experts.items():
            if {"gate_up_proj_blocks", "gate_up_proj_scales", "down_proj_blocks", "down_proj_scales"}.issubset(pmap):
                # Native HuggingFace MXFP4 packed experts (e.g. GptOss-20B-MXFP4):
                #   gate_up_proj_blocks [E, 2*I, H//32, 16] u8 + gate_up_proj_scales [E, 2*I, H//32] u8
                #   down_proj_blocks    [E, H,   I//32, 16] u8 + down_proj_scales    [E, H,   I//32] u8
                gub_p, gub_off, gub_n, _, gub_sh = reader.tensor_span(*pmap["gate_up_proj_blocks"])
                gus_p, gus_off, gus_n, _, gus_sh = reader.tensor_span(*pmap["gate_up_proj_scales"])
                dnb_p, dnb_off, dnb_n, _, dnb_sh = reader.tensor_span(*pmap["down_proj_blocks"])
                dns_p, dns_off, dns_n, _, dns_sh = reader.tensor_span(*pmap["down_proj_scales"])
                n_exp = int(dnb_sh[0])
                self.num_experts_by_layer[l_idx] = n_exp
                H_cur = int(dnb_sh[1])
                I_cur = int(dnb_sh[2]) * int(dnb_sh[3]) * 2
                if int(gub_sh[0]) != n_exp or int(gub_sh[1]) != 2 * I_cur or int(gub_sh[2]) * int(gub_sh[3]) * 2 != H_cur:
                    raise UnsupportedModelError(
                        f"Unrecognised MXFP4 MoE shapes gate_up_blocks={gub_sh}, down_blocks={dnb_sh}"
                    )
                if inter_dim == 0 and hidden_dim == 0:
                    inter_dim, hidden_dim = I_cur, H_cur
                if (I_cur, H_cur) != (inter_dim, hidden_dim):
                    uniform_shapes = False
                bgub, bgus, bdnb, bdns = gub_n // n_exp, gus_n // n_exp, dnb_n // n_exp, dns_n // n_exp
                for eid in range(n_exp):
                    self._spans[(l_idx, eid)] = (
                        "mxfp4_inter",
                        (
                            (gub_p, gub_off + eid * bgub, bgub),
                            (gus_p, gus_off + eid * bgus, bgus),
                            (dnb_p, dnb_off + eid * bdnb, bdnb),
                            (dns_p, dns_off + eid * bdns, bdns),
                        ),
                        torch.uint8,
                    )
                max_expert_raw_bytes = max(max_expert_raw_bytes, bgub + bgus + bdnb + bdns)
                if "gate_up_proj_bias" in pmap or "down_proj_bias" in pmap:
                    gub_t = (
                        reader.read_tensor(*pmap["gate_up_proj_bias"]).to(device=self.device, dtype=dtype)
                        if "gate_up_proj_bias" in pmap
                        else None
                    )
                    db_t = (
                        reader.read_tensor(*pmap["down_proj_bias"]).to(device=self.device, dtype=dtype)
                        if "down_proj_bias" in pmap
                        else None
                    )
                    gb_t = gub_t[:, 0::2].contiguous() if gub_t is not None else None
                    ub_t = gub_t[:, 1::2].contiguous() if gub_t is not None else None
                    self._biases[l_idx] = (gb_t, ub_t, db_t)
                continue
            dp, doff, dn, ddt, dsh = reader.tensor_span(*pmap["down_proj"])
            raw_dt = getattr(torch, ddt)
            n_exp = int(dsh[0])
            self.num_experts_by_layer[l_idx] = n_exp
            if "gate_up_proj" in pmap:
                gp, goff, gn, gdt, gsh = reader.tensor_span(*pmap["gate_up_proj"])
                if gdt != ddt or int(gsh[0]) != n_exp:
                    uniform_shapes = False
                # Disambiguate standard [E, 2*I, H] + [E, H, I] vs transposed [E, H, 2*I] + [E, I, H]
                if int(gsh[1]) == 2 * int(dsh[2]) and int(gsh[2]) == int(dsh[1]):
                    I_cur, H_cur = int(dsh[2]), int(dsh[1])
                    b_gu_exp = gn // n_exp
                    b_ih = b_gu_exp // 2
                    b_d = dn // n_exp
                    if inter_dim == 0 and hidden_dim == 0:
                        inter_dim, hidden_dim = I_cur, H_cur
                    if (I_cur, H_cur) != (inter_dim, hidden_dim):
                        uniform_shapes = False
                    for eid in range(n_exp):
                        g_sp = (gp, goff + eid * b_gu_exp, b_ih)
                        u_sp = (gp, goff + eid * b_gu_exp + b_ih, b_ih)
                        d_sp = (dp, doff + eid * b_d, b_d)
                        self._spans[(l_idx, eid)] = ("std3", (g_sp, u_sp, d_sp), raw_dt)
                    max_expert_raw_bytes = max(max_expert_raw_bytes, b_gu_exp + b_d)
                elif int(gsh[1]) == int(dsh[2]) and int(gsh[2]) == 2 * int(dsh[1]):
                    H_cur, I_cur = int(gsh[1]), int(dsh[1])
                    b_gu_exp = gn // n_exp
                    b_d = dn // n_exp
                    if inter_dim == 0 and hidden_dim == 0:
                        inter_dim, hidden_dim = I_cur, H_cur
                    if (I_cur, H_cur) != (inter_dim, hidden_dim):
                        uniform_shapes = False
                    mode = "tr_inter" if "gate_up_proj_bias" in pmap else "tr_chunk"
                    for eid in range(n_exp):
                        gu_sp = (gp, goff + eid * b_gu_exp, b_gu_exp)
                        d_sp = (dp, doff + eid * b_d, b_d)
                        self._spans[(l_idx, eid)] = (mode, (gu_sp, d_sp), raw_dt)
                    max_expert_raw_bytes = max(max_expert_raw_bytes, b_gu_exp + b_d)
                    if "gate_up_proj_bias" in pmap or "down_proj_bias" in pmap:
                        gub = (
                            reader.read_tensor(*pmap["gate_up_proj_bias"]).to(device=self.device, dtype=dtype)
                            if "gate_up_proj_bias" in pmap
                            else None
                        )
                        db = (
                            reader.read_tensor(*pmap["down_proj_bias"]).to(device=self.device, dtype=dtype)
                            if "down_proj_bias" in pmap
                            else None
                        )
                        gb = gub[:, 0::2].contiguous() if gub is not None else None
                        ub = gub[:, 1::2].contiguous() if gub is not None else None
                        self._biases[l_idx] = (gb, ub, db)
                else:
                    raise UnsupportedModelError(
                        f"Unrecognised 3D MoE tensor shapes gate_up_proj={gsh}, down_proj={dsh}"
                    )
            else:
                self.has_gate = False
                up, uoff, un, udt, ush = reader.tensor_span(*pmap["up_proj"])
                I_cur, H_cur = int(ush[1]), int(ush[2])
                if inter_dim == 0 and hidden_dim == 0:
                    inter_dim, hidden_dim = I_cur, H_cur
                if (I_cur, H_cur) != (inter_dim, hidden_dim) or dsh != (n_exp, H_cur, I_cur) or udt != ddt:
                    uniform_shapes = False
                b_u = un // n_exp
                b_d = dn // n_exp
                for eid in range(n_exp):
                    self._spans[(l_idx, eid)] = ("std2", ((up, uoff + eid * b_u, b_u), (dp, doff + eid * b_d, b_d)), raw_dt)
                max_expert_raw_bytes = max(max_expert_raw_bytes, b_u + b_d)

        self.uniform_shapes = uniform_shapes
        self.n_proj = 3 if self.has_gate else 2
        self.inter_dim = inter_dim
        self.hidden_dim = hidden_dim
        self._staging = _ParallelSliceStagingPool(
            slot_bytes=max(4096, _MAX_EXPERT_DEQUANT_BATCH * max_expert_raw_bytes),
            device=self.device,
        )

        expert_vram_bytes = self.n_proj * inter_dim * hidden_dim * self.elem_size
        total_experts = len(self._spans)
        if self.device.type == "cuda" and uniform_shapes and expert_vram_bytes > 0 and budget_bytes >= expert_vram_bytes * _MAX_EXPERT_DEQUANT_BATCH:
            num_slots = min(total_experts, int(budget_bytes) // expert_vram_bytes)
        else:
            num_slots = 0

        self.num_slots = num_slots
        from .slot_arena import allocate_slot_arena
        self.arena = (
            allocate_slot_arena((num_slots, self.n_proj, inter_dim, hidden_dim), dtype=dtype, device=self.device)
            if num_slots > 0
            else None
        )
        self.num_slots = int(self.arena.shape[0]) if self.arena is not None else 0
        self._lru: "OrderedDict[tuple[int, int], int]" = OrderedDict()

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        arena_bytes = int(self.arena.numel() * self.arena.element_size()) if self.arena is not None else 0
        return {
            "slots": self.num_slots,
            "used_slots": len(self._lru),
            "arena_mib": round(arena_bytes / (1024 ** 2), 1),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(100.0 * self.hits / max(1, total), 1) if total > 0 else 0.0,
        }

    def lookup_biases(self, layer_idx: int, exp_ids: list[int], dev: Any, comp_dtype: Any):
        import torch

        biases_map = getattr(self, "_biases", None)
        if not isinstance(biases_map, dict):
            return None
        entry = biases_map.get(layer_idx)
        if entry is None or len(entry) < 3:
            return None
        gb, ub, db = entry[0], entry[1], entry[2]
        if gb is None and ub is None and db is None:
            return None
        idx_cpu = torch.tensor(exp_ids, dtype=torch.long, device="cpu")
        g_sel = gb.index_select(0, idx_cpu.to(gb.device)).to(device=dev, dtype=comp_dtype) if gb is not None else None
        u_sel = ub.index_select(0, idx_cpu.to(ub.device)).to(device=dev, dtype=comp_dtype) if ub is not None else None
        d_sel = db.index_select(0, idx_cpu.to(db.device)).to(device=dev, dtype=comp_dtype) if db is not None else None
        return g_sel, u_sel, d_sel

    def _fetch_raw_experts(self, layer_idx: int, exp_ids: list[int], dtype: Any):
        """Fetches ``exp_ids`` in parallel into ``(K, n_proj, I, D)`` on ``self.device``."""
        import torch

        k = len(exp_ids)
        I, D = self.inter_dim, self.hidden_dim
        tasks: list[tuple[str, int, int, int]] = []
        cursor = 0
        mode = "std3"
        raw_dt = self.dtype
        for eid in exp_ids:
            mode, span_list, raw_dt = self._spans[(layer_idx, eid)]
            for path, off, nbytes in span_list:
                tasks.append((path, off, cursor, nbytes))
                cursor += nbytes
        u8 = self._staging.fetch_to_device(tasks, cursor)
        if mode == "mxfp4_inter":
            # Exact HuggingFace MXFP4 dequant matching `transformers.integrations.mxfp4._convert_moe_packed_tensors`
            n_bh = D // 32
            n_bi = I // 32
            bgub = 2 * I * n_bh * 16
            bgus = 2 * I * n_bh
            bdnb = D * n_bi * 16
            bdns = D * n_bi
            stride = bgub + bgus + bdnb + bdns
            rows_u8 = u8.reshape(k, stride)
            lut = torch.tensor(_MXFP4_DOUBLED_LEVELS, device=u8.device, dtype=torch.float32) * 0.5

            def _dec_mxfp4(blk_u8: Any, sc_u8: Any, out_r: int, n_blk: int) -> Any:
                blk = blk_u8.reshape(k, out_r, n_blk, 16)
                exp = sc_u8.reshape(k, out_r, n_blk, 1).to(torch.int32) - 127
                lo = lut[(blk & 0x0F).to(torch.int64)]
                hi = lut[(blk >> 4).to(torch.int64)]
                w = torch.stack((lo, hi), dim=-1).reshape(k, out_r, n_blk, 32)
                torch.ldexp(w, exp, out=w)
                return w.reshape(k, out_r, n_blk * 32).to(dtype=dtype)

            gu = _dec_mxfp4(rows_u8[:, :bgub], rows_u8[:, bgub : bgub + bgus], 2 * I, n_bh)
            dn = _dec_mxfp4(
                rows_u8[:, bgub + bgus : bgub + bgus + bdnb],
                rows_u8[:, bgub + bgus + bdnb :],
                D,
                n_bi,
            )
            gate = gu[:, 0::2, :].unsqueeze(1)
            up = gu[:, 1::2, :].unsqueeze(1)
            dn_r = dn.reshape(k, 1, I, D)
            return torch.cat([gate, up, dn_r], dim=1)
        vals = u8.view(raw_dt).to(dtype=dtype)
        if mode in ("std3", "std2"):
            return vals.reshape(k, self.n_proj, I, D)
        # Transposed 3D per-expert blocks: each expert has [gu (D, 2*I), down (I, D)] -> 3 * I * D elements
        per_exp = vals.reshape(k, 3 * I * D)
        gu_t = per_exp[:, : 2 * I * D].reshape(k, D, 2 * I).transpose(1, 2).contiguous()
        dn_t = per_exp[:, 2 * I * D :].reshape(k, I, D).transpose(1, 2).contiguous().reshape(k, 1, I, D)
        if mode == "tr_inter":
            gate = gu_t[:, 0::2, :].unsqueeze(1)
            up = gu_t[:, 1::2, :].unsqueeze(1)
        else:
            gate = gu_t[:, :I, :].unsqueeze(1)
            up = gu_t[:, I:, :].unsqueeze(1)
        return torch.cat([gate, up, dn_t], dim=1)

    def _unpack_batch(self, packed: Any, k: int):
        I, D = self.inter_dim, self.hidden_dim
        if self.n_proj == 2:
            return None, packed[:, 0], packed[:, 1].reshape(k, D, I)
        return packed[:, 0], packed[:, 1], packed[:, 2].reshape(k, D, I)

    def load_batch(self, layer_idx: int, batch_ids: list[int], dev: Any, comp_dtype: Any, allow_evict: bool):
        import torch

        dev = _canonical_device(dev)
        I, D = self.inter_dim, self.hidden_dim
        k = len(batch_ids)
        if self.arena is None or dev != self.device:
            self.misses += k
            packed = self._fetch_raw_experts(layer_idx, batch_ids, comp_dtype).to(device=dev)
            return self._unpack_batch(packed, k)

        # Touch hits first so none of this batch's experts can be chosen as LRU victims.
        miss_ids: list[int] = []
        seen_miss: set[int] = set()
        for eid in batch_ids:
            key = (layer_idx, eid)
            if key in self._lru:
                self.hits += 1
                if allow_evict:
                    self._lru.move_to_end(key)
            else:
                self.misses += 1
                if eid not in seen_miss:
                    seen_miss.add(eid)
                    miss_ids.append(eid)

        if not miss_ids:
            slots = torch.tensor([self._lru[(layer_idx, eid)] for eid in batch_ids], dtype=torch.long, device=dev)
            packed = self.arena.index_select(0, slots).to(dtype=comp_dtype)
            return self._unpack_batch(packed, k)

        can_admit = (allow_evict and self.num_slots >= len(batch_ids)) or (
            len(self._lru) + len(miss_ids) <= self.num_slots
        )
        miss_packed = self._fetch_raw_experts(layer_idx, miss_ids, self.dtype)

        if can_admit:
            target_slots: list[int] = []
            for eid in miss_ids:
                if len(self._lru) < self.num_slots:
                    s_idx = len(self._lru)
                else:
                    _, s_idx = self._lru.popitem(last=False)
                self._lru[(layer_idx, eid)] = s_idx
                target_slots.append(s_idx)
            slot_t = torch.tensor(target_slots, dtype=torch.long, device=dev)
            self.arena.index_copy_(0, slot_t, miss_packed)
            all_slots = torch.tensor([self._lru[(layer_idx, eid)] for eid in batch_ids], dtype=torch.long, device=dev)
            packed = self.arena.index_select(0, all_slots).to(dtype=comp_dtype)
            return self._unpack_batch(packed, k)

        # Prefill anti-thrashing path when arena is full: combine arena hits + transient misses.
        miss_pos = {eid: idx for idx, eid in enumerate(miss_ids)}
        out = torch.empty((k, self.n_proj, I, D), dtype=comp_dtype, device=dev)
        for i, eid in enumerate(batch_ids):
            key = (layer_idx, eid)
            if key in self._lru:
                out[i].copy_(self.arena[self._lru[key]])
            else:
                out[i].copy_(miss_packed[miss_pos[eid]])
        return self._unpack_batch(out, k)

    def close(self) -> None:
        self._staging.close()
        self._lru.clear()
        self._biases.clear()
        self.arena = None


class HFShardedSource:
    """Maps a standard Hugging Face checkpoint onto the engine's canonical tensor names.

    Canonical names: ``model.layers.{i}.<param>``, ``model.embed_tokens.weight``,
    ``model.norm.weight``, ``lm_head.weight`` (+ optional biases/positional embeddings)
    and ``mtp.*``. Per-expert and 3D-packed MoE weights stay on disk and are fetched with
    positioned reads (and cached in a budgeted VRAM slot arena) for only the routed experts.
    """

    kind = "hf"

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).resolve()
        if detect_format(self.model_dir) != "hf":
            raise UnsupportedModelError(f"{self.model_dir}: not a Hugging Face safetensors checkpoint")
        cfg = raw_text_config_dict(self.model_dir)
        model_type = str(cfg.get("model_type") or "")

        index = self.model_dir / "model.safetensors.index.json"
        if index.is_file():
            weight_map = dict(_read_json(index)["weight_map"])
        else:
            single_st = _single_hf_safetensors(self.model_dir)
            if single_st is None:
                raise UnsupportedModelError(f"{self.model_dir}: no safetensors file found")
            header, _ = read_safetensors_header(single_st)
            weight_map = {k: single_st.name for k in header if k != "__metadata__"}
        # Separate MTP files shipped next to the shards (e.g. ``model-mtp.safetensors``).
        for extra in sorted(self.model_dir.glob("*mtp*.safetensors")):
            header, _ = read_safetensors_header(extra)
            for k in header:
                if k != "__metadata__" and k not in weight_map:
                    weight_map[k] = extra.name

        self._stored: dict[str, tuple[str, str]] = {}
        self._layers: dict[int, dict[str, tuple[str, str]]] = {}
        self._routed_experts: dict[int, dict[int, dict[str, tuple[str, str]]]] = {}
        self._packed_experts: dict[int, dict[str, tuple[str, str]]] = {}
        self._routed_expert_container: dict[int, str] = {}
        self._mtp: dict[str, tuple[str, str]] = {}
        for stored_key, filename in weight_map.items():
            entry = (str(self.model_dir / filename), stored_key)
            if stored_key.startswith("mtp."):
                self._mtp[stored_key] = entry
                continue
            if stored_key.startswith(_VISION_OR_AUDIO_PREFIXES) or stored_key.endswith(_IGNORED_BUFFER_SUFFIXES):
                continue

            norm_key = stored_key
            if norm_key.startswith("model.text_model."):
                norm_key = "model." + norm_key[len("model.text_model.") :]
            if model_type == "nemotron_h" and norm_key.startswith("backbone."):
                norm_key = "model." + norm_key[len("backbone.") :]

            m = _LAYER_RE.match(norm_key)
            if m:
                idx = int(m.group(1))
                leaf = m.group(2)
                if model_type.startswith("granitemoe"):
                    # Hub checkpoints before the Transformers experts unification.
                    leaf = {
                        "block_sparse_moe.input_linear.weight": "block_sparse_moe.experts.gate_up_proj",
                        "block_sparse_moe.output_linear.weight": "block_sparse_moe.experts.down_proj",
                        "block_sparse_moe.router.layer.weight": "block_sparse_moe.router.weight",
                    }.get(leaf, leaf)
                if leaf.startswith("block_sparse_moe.") and not model_type.startswith("granitemoe"):
                    leaf = "mlp." + leaf[len("block_sparse_moe.") :]
                    if model_type == "phimoe" and leaf == "mlp.gate.weight":
                        leaf = "mlp.router.weight"
                elif model_type == "ernie4_5_moe" and leaf == "mlp.moe_statics.e_score_correction_bias":
                    leaf = "mlp.gate.moe_statics.e_score_correction_bias"
                elif model_type in ("exaone_moe", "exaone4") and leaf == "mlp.e_score_correction_bias":
                    leaf = "mlp.gate.e_score_correction_bias"

                em = _HF_EXPERT_LEAF_RE.match(leaf)
                if em:
                    exp_path, exp_id_s, proj_name = em.groups()
                    self._routed_expert_container[idx] = exp_path
                    self._routed_experts.setdefault(idx, {}).setdefault(int(exp_id_s), {})[
                        _HF_EXPERT_ROLE[proj_name]
                    ] = entry
                    continue
                pm = _HF_PACKED_EXPERT_LEAF_RE.match(leaf)
                if pm:
                    exp_path, packed_name = pm.groups()
                    self._routed_expert_container[idx] = exp_path
                    self._packed_experts.setdefault(idx, {})[packed_name] = entry
                    continue
                self._layers.setdefault(idx, {})[f"model.layers.{idx}.{leaf}"] = entry
                continue

            self._stored[norm_key] = entry

        for idx, exp_by_id in self._routed_experts.items():
            for exp_id, parts in exp_by_id.items():
                if set(parts) not in ({"gate", "up", "down"}, {"up", "down"}):
                    raise UnsupportedModelError(
                        f"{self.model_dir}: layer {idx} expert {exp_id} misses projections ({sorted(parts)})"
                    )
        for idx, pmap in self._packed_experts.items():
            has_3 = {"gate_up_proj", "down_proj"}.issubset(pmap)
            has_2 = {"up_proj", "down_proj"}.issubset(pmap)
            has_mxfp4 = {"gate_up_proj_blocks", "gate_up_proj_scales", "down_proj_blocks", "down_proj_scales"}.issubset(pmap)
            if not (has_3 or has_2 or has_mxfp4):
                raise UnsupportedModelError(
                    f"{self.model_dir}: layer {idx} packed experts miss projections ({sorted(pmap)})"
                )

        self._globals: dict[str, tuple[str, str]] = {}
        consumed_stored: set[str] = set()
        for canonical, aliases in _GLOBAL_ALIASES.items():
            for alias in aliases:
                if alias in self._stored:
                    self._globals[canonical] = self._stored[alias]
                    consumed_stored.add(alias)
                    break
        for canonical, aliases in _OPTIONAL_GLOBAL_ALIASES.items():
            for alias in aliases:
                if alias in self._stored:
                    self._globals[canonical] = self._stored[alias]
                    consumed_stored.add(alias)
                    break
        if "lm_head.weight" not in self._globals and "model.embed_tokens.weight" in self._globals:
            if cfg.get("tie_word_embeddings", True):
                self._globals["lm_head.weight"] = self._globals["model.embed_tokens.weight"]
        for raw_k, entry in self._stored.items():
            if raw_k in consumed_stored:
                continue
            target_k = _EXTRA_GLOBAL_RENAMES.get(raw_k, raw_k)
            if target_k.startswith("model.language_model."):
                target_k = "model." + target_k[len("model.language_model.") :]
            elif target_k.startswith("language_model.model."):
                target_k = "model." + target_k[len("language_model.model.") :]
            if target_k not in self._globals:
                self._globals[target_k] = entry

        missing = [k for k in _GLOBAL_ALIASES if k not in self._globals]
        if missing:
            raise UnsupportedModelError(f"{self.model_dir}: checkpoint misses global tensors {missing}")
        self.num_layers = int(cfg.get("num_hidden_layers", len(self._layers)))
        absent = [i for i in range(self.num_layers) if i not in self._layers]
        if absent:
            raise UnsupportedModelError(f"{self.model_dir}: checkpoint misses decoder layers {absent[:8]}")
        self._header_cache: dict[str, dict[str, Any]] = {}
        self._pread_reader = PreadSafetensorsReader(max_handles=8)
        self._expert_loader: _HFExpertCacheAndLoader | None = None

    # -- tensor lookup ------------------------------------------------------------------

    def layer_entries(self, layer_idx: int) -> dict[str, tuple[str, str]]:
        return dict(self._layers[int(layer_idx)])

    def globals_entries(self) -> dict[str, tuple[str, str]]:
        return dict(self._globals)

    def mtp_entries(self) -> dict[str, tuple[str, str]]:
        return dict(self._mtp)

    def has_mtp(self) -> bool:
        return "mtp.fc.weight" in self._mtp

    def _tensor_meta(self, path: str, key: str) -> dict[str, Any]:
        hdr = self._header_cache.get(path)
        if hdr is None:
            hdr, _ = read_safetensors_header(path)
            self._header_cache[path] = hdr
        return hdr[key]

    def tensor_shape(self, entry: tuple[str, str]) -> tuple[int, ...]:
        return tuple(self._tensor_meta(*entry)["shape"])

    def read_weight_rows(self, entry, r0: int, r1: int, *, transpose=False, device=None):
        """Rows in Linear's [out, in] layout, including stored Conv1D matrices."""
        shape = self.tensor_shape(entry)
        if transpose:
            tile = self._pread_reader.read_matrix_slice(*entry, 0, shape[0], r0, r1).T.contiguous()
        else:
            tile = self._pread_reader.read_matrix_slice(*entry, r0, r1)
        return tile.to(device) if device is not None else tile

    def projection_io_stats(self):
        return self._pread_reader.matrix_io_stats()

    def layer_identity(self, layer_idx: int) -> dict[str, Any]:
        """Cache identity of one decoder layer: tensor names, dtypes, shapes, byte ranges and file stamps."""
        tensors: dict[str, Any] = {}
        files: dict[str, Any] = {}
        for name, (path, key) in sorted(self.layer_entries(layer_idx).items()):
            meta = self._tensor_meta(path, key)
            tensors[name] = {"shape": list(meta["shape"]), "dtype": meta["dtype"],
                             "file": os.path.basename(path), "offsets": list(meta["data_offsets"])}
            if path not in files:
                st = os.stat(path)
                files[os.path.basename(path)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        digest = hashlib.sha256(json.dumps({"tensors": tensors, "files": files}, sort_keys=True).encode()).hexdigest()
        return {"sha256": digest, "tensors": {k: {"shape": v["shape"]} for k, v in tensors.items()}}

    def expert_cache_stats(self) -> dict[str, Any] | None:
        return self._expert_loader.stats() if self._expert_loader is not None else None

    def prepare_model(self, model: Any, device: Any = None, dtype: Any = None, expert_cache_bytes: int = 0, quant_bits: int = 0) -> None:
        """Strips meta routed-expert parameters on HF MoE models and binds positioned-read expert routing."""
        import torch
        import torch.nn.functional as F

        if not self._routed_experts and not self._packed_experts:
            return
        layers = resolve_decoder_layers(model)
        if layers is None:
            raise UnsupportedModelError(f"{type(model).__name__} has no decoder layer stack for HF MoE preparation")

        if self._expert_loader is not None:
            self._expert_loader.close()
        default_dtype = dtype or torch.bfloat16
        loader = _HFExpertCacheAndLoader(
            self._pread_reader,
            self._routed_experts,
            self._packed_experts,
            device=device,
            dtype=default_dtype,
            budget_bytes=0 if quant_bits else int(expert_cache_bytes),
        )
        if quant_bits:
            from src.quantized_experts import QuantizedExpertCache
            loader = QuantizedExpertCache(loader, quant_bits, int(expert_cache_bytes))
        self._expert_loader = loader

        moe_layers = sorted(set(self._routed_experts) | set(self._packed_experts))
        for layer_idx in moe_layers:
            exp_path = self._routed_expert_container[layer_idx]
            experts_mod = layers[layer_idx].get_submodule(exp_path)
            for pname in (
                "gate_up_proj", "up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias",
                "gate_up_proj_blocks", "gate_up_proj_scales", "down_proj_blocks", "down_proj_scales",
            ):
                experts_mod._parameters.pop(pname, None)
                experts_mod._buffers.pop(pname, None)
            for child in experts_mod.modules():
                if child is not experts_mod:
                    child._parameters.clear()

            parent_path = exp_path.rsplit(".", 1)[0] if "." in exp_path else ""
            moe_parent = layers[layer_idx].get_submodule(parent_path) if parent_path else layers[layer_idx]
            is_llama4 = type(moe_parent).__name__ == "Llama4TextMoe"
            has_bias = layer_idx in loader._biases
            num_exp_layer = loader.num_experts_by_layer[layer_idx]
            if quant_bits:
                loader.configure_layer(layer_idx, experts_mod, has_bias, is_llama4)

            def _hf_sliced_experts_forward(
                self_exp,
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor | None = None,
                top_k_weights: torch.Tensor | None = None,
                *,
                router_indices: torch.Tensor | None = None,
                routing_weights: torch.Tensor | None = None,
                _layer_idx=layer_idx,
                _num_exp=num_exp_layer,
                _is_llama4=is_llama4,
                _has_bias=has_bias,
            ) -> torch.Tensor:
                idx_t = router_indices if top_k_index is None else top_k_index
                w_t = routing_weights if top_k_weights is None else top_k_weights
                n_e = int(getattr(self_exp, "num_experts", _num_exp))
                return _fast_moe_dispatch(
                    self_exp,
                    hidden_states,
                    idx_t,
                    w_t,
                    n_e,
                    lambda ids, dev, dt, evict: loader.load_batch(_layer_idx, ids, dev, dt, evict),
                    packed_loader=loader if quant_bits else None,
                    layer_idx=_layer_idx,
                    bias_lookup_fn=(
                        (lambda ids, dev, dt: loader.lookup_biases(_layer_idx, ids, dev, dt)) if _has_bias else None
                    ),
                    input_weighted=_is_llama4,
                )

            experts_mod.forward = types.MethodType(_hf_sliced_experts_forward, experts_mod)

            if is_llama4:
                def _llama4_moe_forward(self_moe, hidden_states: torch.Tensor):
                    orig_shape = hidden_states.shape
                    flat = hidden_states.reshape(-1, self_moe.hidden_dim)
                    router_logits = F.linear(flat, self_moe.router.weight, self_moe.router.bias)
                    top_vals, top_idx = torch.topk(router_logits, self_moe.router.top_k, dim=-1)
                    top_scores = torch.sigmoid(top_vals.float()).to(flat.dtype)
                    routed_out = self_moe.experts(flat, top_idx, top_scores)
                    out = self_moe.shared_expert(flat) + routed_out
                    return out.reshape(orig_shape), router_logits

                moe_parent.forward = types.MethodType(_llama4_moe_forward, moe_parent)

    def close(self) -> None:
        if self._expert_loader is not None:
            self._expert_loader.close()
            self._expert_loader = None
        self._pread_reader.close()


# --------------------------------------------------------------------------------------
# Direct GGUF weight source (BF16 dense trunk ring + on-demand sliced routed experts)
# --------------------------------------------------------------------------------------


class _ShapeOnlySlice:
    """Lightweight slice descriptor exposing ``get_shape()`` without touching tensor bytes."""

    __slots__ = ("_shape",)

    def __init__(self, shape: tuple[int, ...]):
        self._shape = tuple(shape)

    def get_shape(self) -> tuple[int, ...]:
        return self._shape


class _GGUFRowSlice:
    """Chunked 2D row reader for large global GGUF matrices (such as ``lm_head.weight``)."""

    def __init__(self, source: "GGUFModelSource", gguf_name: str, dtype: Any):
        self._source = source
        self._gguf_name = gguf_name
        self._dtype = dtype
        self._shape = source.post_shape(gguf_name)

    def get_shape(self) -> tuple[int, ...]:
        return self._shape

    def __getitem__(self, item: slice):
        rows = self._shape[0]
        if isinstance(item, slice):
            start, stop, step = item.indices(rows)
            if step != 1:
                raise ValueError("GGUF row slices require unit step")
            return self._source.read_matrix_row_range(self._gguf_name, start, stop, dtype=self._dtype)
        raise TypeError(f"Unsupported GGUF slice index: {item!r}")


class _GGUFLayerView:
    """``safe_open``-compatible view of one GGUF decoder layer's dense trunk."""

    def __init__(self, source: "GGUFModelSource", layer_idx: int, dtype: Any):
        self._source = source
        self._entries = source.layer_entries(layer_idx)
        self._dtype = dtype

    def keys(self) -> list[str]:
        return list(self._entries)

    def get_slice(self, key: str) -> _ShapeOnlySlice:
        return _ShapeOnlySlice(self._source.tensor_shape(self._entries[key]))

    def get_tensor(self, key: str, device: Any = None):
        _, gguf_name = self._entries[key]
        return self._source.read_converted_tensor(gguf_name, dtype=self._dtype, device=device)


class _GGUFGlobalsMap(collections.abc.MutableMapping):
    """Lazy globals mapping over GGUF ``token_embd``, ``output_norm`` and ``output``."""

    def __init__(self, source: "GGUFModelSource", dtype: Any):
        self._source = source
        self._dtype = dtype
        self._entries = source.globals_entries()
        self._keys: dict[str, None] = dict.fromkeys(self._entries)
        self._materialized: dict[str, Any] = {}

    def release_handle(self) -> None:
        self._source.release_handle()

    def get_tensor_slice(self, key: str) -> _GGUFRowSlice:
        if key not in self._keys:
            raise KeyError(key)
        _, gguf_name = self._entries[key]
        return _GGUFRowSlice(self._source, gguf_name, dtype=self._dtype)

    def lookup_rows(self, key: str, indices: Any, dtype: Any = None):
        if key not in self._keys:
            raise KeyError(key)
        target_dtype = dtype or self._dtype
        if key in self._materialized:
            return self._materialized[key][indices].to(dtype=target_dtype)
        _, gguf_name = self._entries[key]
        return self._source.lookup_matrix_rows(gguf_name, indices, dtype=target_dtype)

    def _read_full(self, key: str):
        _, gguf_name = self._entries[key]
        return self._source.read_converted_tensor(gguf_name, dtype=self._dtype)

    def __getitem__(self, key: str):
        if key not in self._keys:
            raise KeyError(key)
        if key not in self._materialized:
            self._materialized[key] = self._read_full(key)
        return self._materialized[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._keys[key] = None
        self._materialized[key] = value

    def __delitem__(self, key: str) -> None:
        if key not in self._keys:
            raise KeyError(key)
        del self._keys[key]
        self._materialized.pop(key, None)

    def pop(self, key: str, default: Any = _MISSING) -> Any:
        if key not in self._keys:
            if default is _MISSING:
                raise KeyError(key)
            return default
        tensor = self._materialized.pop(key) if key in self._materialized else self._read_full(key)
        self._keys.pop(key, None)
        return tensor

    def __iter__(self):
        return iter(list(self._keys))

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: object) -> bool:
        return key in self._keys

    def clear(self) -> None:
        self._materialized.clear()
        self._keys.clear()
        self._source.release_handle()

    def close(self) -> None:
        self.clear()


def _apply_shape_ops(torch_shape: tuple[int, ...], operations: Iterable[Any]) -> tuple[int, ...]:
    """Computes the target PyTorch shape after 1-to-1 GGUF ``ConversionOps`` (without reading bytes)."""
    from transformers.integrations.gguf.gguf_conversion_mapping import Unsqueeze
    from quintessentia_cli.gguf_arch_registry import SqueezeLast, Transpose2D

    shape = tuple(torch_shape)
    for op in operations:
        if isinstance(op, Unsqueeze):
            if op.expected_ndim is not None and len(shape) >= op.expected_ndim:
                continue
            pos = op.dim if op.dim >= 0 else len(shape) + 1 + op.dim
            shape = shape[:pos] + (1,) + shape[pos:]
        elif isinstance(op, Transpose2D) and len(shape) == 2:
            shape = (shape[1], shape[0])
        elif isinstance(op, SqueezeLast) and len(shape) > 1 and shape[-1] == 1:
            shape = shape[:-1]
    return shape


_GGUF_PACKED_EXPERT_LEAF_RE = re.compile(
    r"^(mlp\.experts|feed_forward\.experts|block_sparse_moe\.experts|mixer\.experts)"
    r"\.(gate_up_proj|gate_proj|up_proj|down_proj)(?:\.(weight|bias))?$"
)
_GGUF_EXPS_BIAS_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.bias$")


class _GGUFExpertCacheAndLoader:
    """Contiguous ``uint8`` VRAM arena + 4-worker pinned NVMe reader + NVRTC dequantizer for GGUF MoE."""

    def __init__(
        self,
        gguf_path: Path,
        routed_experts: dict[int, dict[str, dict[str, Any]]],
        per_expert_gguf: dict[int, dict[int, dict[str, dict[str, Any]]]],
        routed_biases: dict[int, dict[str, dict[str, Any]]],
        source: "GGUFModelSource",
        device: Any,
        dtype: Any,
        budget_bytes: int,
    ):
        import torch

        self.default_gguf_str = str(gguf_path)
        self.source = source
        self.device = _canonical_device(device)
        self.dtype = dtype or torch.bfloat16
        self.hits = 0
        self.misses = 0
        self._biases: dict[int, tuple[Any, Any, Any]] = {}

        self._layer_meta: dict[int, dict[str, Any]] = {}
        max_expert_bytes = 0
        total_experts = 0
        for l_idx, spec in routed_experts.items():
            g_inf, u_inf, d_inf = spec["gate"], spec["up"], spec["down"]
            n_exp = int(g_inf["torch_shape"][0])
            bg = int(g_inf["nbytes"]) // n_exp
            bu = int(u_inf["nbytes"]) // n_exp
            bd = int(d_inf["nbytes"]) // n_exp
            tot = bg + bu + bd
            max_expert_bytes = max(max_expert_bytes, tot)
            total_experts += n_exp
            self._layer_meta[l_idx] = {
                "kind": "3d",
                "num_experts": n_exp,
                "bg": bg,
                "bu": bu,
                "bd": bd,
                "tot": tot,
                "gate": g_inf,
                "up": u_inf,
                "down": d_inf,
            }

        for l_idx, by_id in per_expert_gguf.items():
            n_exp = len(by_id)
            sample = by_id[0]
            g0, u0, d0 = sample["gate"], sample["up"], sample["down"]
            bg, bu, bd = int(g0["nbytes"]), int(u0["nbytes"]), int(d0["nbytes"])
            tot = bg + bu + bd
            max_expert_bytes = max(max_expert_bytes, tot)
            total_experts += n_exp
            self._layer_meta[l_idx] = {
                "kind": "2d",
                "num_experts": n_exp,
                "bg": bg,
                "bu": bu,
                "bd": bd,
                "tot": tot,
                "by_id": by_id,
                "gate": {"ggml_type": g0["ggml_type"], "torch_shape": (n_exp, *g0["torch_shape"])},
                "up": {"ggml_type": u0["ggml_type"], "torch_shape": (n_exp, *u0["torch_shape"])},
                "down": {"ggml_type": d0["ggml_type"], "torch_shape": (n_exp, *d0["torch_shape"])},
            }

        for l_idx, bmap in routed_biases.items():
            gb = (
                source.read_converted_tensor(bmap["gate"]["name"], dtype=self.dtype, device=self.device)
                if "gate" in bmap
                else None
            )
            ub = (
                source.read_converted_tensor(bmap["up"]["name"], dtype=self.dtype, device=self.device)
                if "up" in bmap
                else None
            )
            db = (
                source.read_converted_tensor(bmap["down"]["name"], dtype=self.dtype, device=self.device)
                if "down" in bmap
                else None
            )
            self._biases[l_idx] = (gb, ub, db)

        self.max_expert_bytes = max_expert_bytes
        self._staging = _ParallelSliceStagingPool(
            slot_bytes=max(4096, _MAX_EXPERT_DEQUANT_BATCH * max_expert_bytes),
            device=self.device,
            workers=max(8, _IO_WORKERS),
        )

        if self.device.type == "cuda" and max_expert_bytes > 0 and budget_bytes >= max_expert_bytes * _MAX_EXPERT_DEQUANT_BATCH:
            num_slots = min(total_experts, int(budget_bytes) // max_expert_bytes)
        else:
            num_slots = 0

        from .slot_arena import allocate_slot_arena
        self.num_slots = num_slots
        self.arena = (
            allocate_slot_arena(
                (num_slots, max_expert_bytes), dtype=torch.uint8, device=self.device)
            if num_slots > 0
            else None
        )
        self.num_slots = int(self.arena.shape[0]) if self.arena is not None else 0
        self._lru: "OrderedDict[tuple[int, int], int]" = OrderedDict()
        # Combinatorial Multi-Cube L2 Host RAM + LFU-LRU Core Cube + Precision-Gated Prefetcher
        self.host_hits = 0
        self.prefetch_hits = 0
        self.prefetch_submitted = 0
        self.prefetch_ready_at_demand = 0
        self.prefetch_late_at_demand = 0
        self.gpu_l1_fast_layers = 0
        self._total_experts = total_experts
        self._host_slots = 0
        self._host_arena: Any = None
        self._host_lru: "OrderedDict[tuple[int, int], int]" = OrderedDict()
        self._host_free_slots: list[int] = []
        self._h2d_pin: Any = None
        self._d2h_pin: Any = None
        self._h2d_event: Any = None
        self._stage_gpu: Any = None
        self._freq: dict[tuple[int, int], int] = {}
        self._freq_ticks = 0
        self._force_l1_refresh = False
        self._prefill_l1_targets: dict[int, set[int]] = {}
        self._prefill_l2_targets: dict[int, set[int]] = {}
        self._route_trans: dict[tuple[int, int], dict[int, int]] = {}
        self._route_trans_h: dict[tuple[int, int, int], dict[int, int]] = {}  # (horizon 1..3, src_layer, src_eid) -> {dst_eid: cnt}
        self._last_layer_top1: dict[int, int] = {}
        self._last_layer_eids: dict[int, tuple[int, ...]] = {}
        self._pregating_layers: list[Any] = []
        self._pregating_hooks: list[Any] = []
        self._pregating_active: bool = False
        self._l1_slot_map_gpu: dict[int, Any] = {}
        self._l1_eids_by_layer: dict[int, set[int]] = {}
        self._l1_eids_tracked: bool = False
        if self.arena is not None and self.device.type == "cuda":
            for _li, _meta in self._layer_meta.items():
                self._l1_slot_map_gpu[_li] = torch.full(
                    (int(_meta["num_experts"]),), -1, dtype=torch.int32, device=self.device
                )
        self._cache_lock = threading.RLock()
        self._closed = False
        self._prefetch_lock = threading.Lock()
        self._prefetch_feedback = None
        self._prefetch_pool: ThreadPoolExecutor | None = None
        self._prefetch_futures: dict[tuple[int, int], Any] = {}
        self._prefetch_ready: "OrderedDict[tuple[int, int], Any]" = OrderedDict()
        self._pf_fd_lock = threading.Lock()
        self._pf_fds: dict[str, int] = {}
        # Fixed zero-allocation pinned DMA pool for background O_DIRECT prefetch (0 page faults, 0 main-thread memcpy!)
        self._pf_slot_lock = threading.Lock()
        self._pf_pool_bufs: list[Any] = []
        self._pf_free_slots: list[tuple[int, Any]] = []
        self._pf_pool_cap = 16

    def configure_gpu_cache(self, budget_bytes: int) -> int:
        """Install an optional bounded-block L1 and its routing maps together."""
        import torch
        from .slot_arena import allocate_slot_arena
        with self._cache_lock:
            if self._closed or self.arena is not None or self.max_expert_bytes <= 0:
                return self.num_slots
            slots = min(self._total_experts,max(0,int(budget_bytes))//self.max_expert_bytes)
            if slots < 4 or self.device.type != 'cuda':
                return 0
            arena = allocate_slot_arena((slots,self.max_expert_bytes),dtype=torch.uint8,device=self.device)
            self.arena = arena
            self.num_slots = int(arena.shape[0]) if arena is not None else 0
            if arena is not None:
                for layer,meta in self._layer_meta.items():
                    self._l1_slot_map_gpu[layer] = torch.full(
                        (int(meta['num_experts']),),-1,dtype=torch.int32,device=self.device)
            return self.num_slots

    def configure_host_cache(self, host_budget_bytes: int) -> int:
        """Allocate a strict zero-swap L2 Host RAM uint8 arena (populated CPU-side with ZERO D2H)."""
        import torch

        with self._cache_lock:
            if self._closed or self._host_arena is not None or self.max_expert_bytes <= 0 or host_budget_bytes <= 0:
                return self._host_slots
            from .cache_budget import read_host_cache_memory, safe_host_arena_bytes
            memory = read_host_cache_memory()
            pin_bytes = (
                max(4, _MAX_EXPERT_DEQUANT_BATCH) * self.max_expert_bytes
                if self.device.type == "cuda" and self._h2d_pin is None else 0
            )
            avail_cap = arena_allowance(host_budget_bytes, pin_bytes,
                                       lambda: safe_host_arena_bytes(host_budget_bytes, memory, auxiliary_bytes=pin_bytes))
            self._host_cache_budget_probe = {
                **memory.as_dict(), "requested_bytes": int(host_budget_bytes),
                "dma_workspace_bytes": pin_bytes, "arena_allowance_bytes": avail_cap,
            }
            rem_experts = max(0, self._total_experts - self.num_slots)
            n_h = min(rem_experts, avail_cap // self.max_expert_bytes)
            if n_h <= 0:
                return 0
            try:
                self._host_arena = pooled_empty((n_h, self.max_expert_bytes), dtype=torch.uint8, pool_tag='moe_l2')
                self._host_slots = n_h
                self._host_free_slots = list(range(n_h - 1, -1, -1))
                if self.device.type == "cuda":
                    if self._h2d_pin is None:
                        self._h2d_pin = pooled_empty(
                            (max(4, _MAX_EXPERT_DEQUANT_BATCH), self.max_expert_bytes),
                            dtype=torch.uint8,
                            pin_memory=True,
                            pool_tag='expert_dma',
                        )
                    if self._h2d_event is None:
                        self._h2d_event = torch.cuda.Event()
            except Exception:
                self._host_arena = None
                self._host_slots = 0
                self._host_free_slots.clear()
            return self._host_slots

    def stats(self) -> dict[str, Any]:
        with self._cache_lock:
            total = self.hits + self.host_hits + self.prefetch_hits + self.misses
            arena_bytes = int(self.arena.numel()) if self.arena is not None else 0
            host_bytes = int(self._host_arena.numel()) if self._host_arena is not None else 0
            eff_hits = self.hits + self.host_hits + self.prefetch_hits
            cold_demands = self.prefetch_hits + self.misses
            return {
                "slots": self.num_slots,
                "used_slots": len(self._lru),
                "arena_mib": round(arena_bytes / (1024 ** 2), 1),
                "arena_blocks": len(self.arena.blocks) if hasattr(self.arena, 'blocks') else int(self.arena is not None),
                "largest_arena_allocation_mib": round(max(
                    (b.numel()*b.element_size() for b in self.arena.blocks), default=0
                ) / (1024**2), 1) if hasattr(self.arena, 'blocks') else round(arena_bytes/(1024**2),1),
                "host_slots": self._host_slots,
                "used_host_slots": len(self._host_lru),
                "host_arena_mib": round(host_bytes / (1024 ** 2), 1),
                "hits": self.hits,
                "host_hits": self.host_hits,
                "host_staging_fallbacks": int(getattr(self, 'host_staging_fallbacks', 0)),
                "prefetch_hits": self.prefetch_hits,
                "prefetch_submitted": self.prefetch_submitted,
                "prefetch_ready_at_demand": self.prefetch_ready_at_demand,
                "prefetch_late_at_demand": self.prefetch_late_at_demand,
                "prefetch_precision_pct": round(100.0 * self.prefetch_hits / max(1, self.prefetch_submitted), 1)
                if self.prefetch_submitted > 0 else 0.0,
                "prefetch_recall_pct": round(100.0 * self.prefetch_hits / max(1, cold_demands), 1)
                if cold_demands > 0 else 0.0,
                "prefetch_source": "pre_gating" if self._pregating_active else "markov",
                "gpu_l1_fast_layers": self.gpu_l1_fast_layers,
                "misses": self.misses,
                "hit_rate_pct": round(100.0 * eff_hits / max(1, total), 1) if total > 0 else 0.0,
            }

    def _peek_l1_victim(self, protected: set[tuple[int, int]]) -> tuple[tuple[int, int] | None, int, int]:
        """LFU-LRU Core Cube scan: inspect oldest 12 unprotected LRU entries and find lowest-frequency victim."""
        best_key: tuple[int, int] | None = None
        best_slot = -1
        best_freq = 1 << 30
        scanned = 0
        for k, s in self._lru.items():
            if k in protected:
                continue
            f = self._freq.get(k, 1)
            if f < best_freq:
                best_freq = f
                best_key = k
                best_slot = s
                if f <= 1:
                    break
            scanned += 1
            if scanned >= 12:
                break
        return best_key, best_slot, best_freq

    def _should_admit_l1(self, key: tuple[int, int], protected: set[tuple[int, int]], *, from_l2: bool = False) -> bool:
        """Adaptive 2Q/SLRU L1 Core admission:
        - Free L1 slot -> always admit.
        - Force L1 refresh (Mirror SPLIT re-tokenization) -> always admit so L1 tracks the new semantic branch.
        - Promoted from L2 RAM (proven 2nd+ reuse) -> always admit into L1 Core (prevents topic ossification!).
        - Cold disk read -> admit only if already seen before (freq >= 2); first-time guests stage into L2 RAM first.
        """
        if self.arena is None or self.num_slots <= 0:
            return False
        if self._force_l1_refresh:
            return True
        if len(self._lru) < self.num_slots:
            return True
        if from_l2:
            return True
        return self._freq.get(key, 1) >= 2

    def _set_l1_slot_gpu(self, key: tuple[int, int], slot: int) -> None:
        self._l1_eids_tracked = True
        layer_set = self._l1_eids_by_layer.setdefault(key[0], set())
        if int(slot) >= 0:
            layer_set.add(int(key[1]))
        else:
            layer_set.discard(int(key[1]))
        tbl = self._l1_slot_map_gpu.get(key[0])
        if tbl is not None and 0 <= key[1] < int(tbl.shape[0]):
            import torch
            # Tables can originate during an inference-mode load. Admission
            # may happen in an HTTP/prefetch thread with its own Torch context.
            with torch.inference_mode():
                tbl[key[1]] = int(slot)

    def _insert_l2_single_u8(self, key: tuple[int, int], row_u8: Any) -> None:
        if self._host_arena is None:
            return
        tot = int(row_u8.numel())
        if tot <= 0 or tot > int(self._host_arena.shape[1]):
            return
        if key in self._lru or key in self._host_lru:
            return
        if self._host_free_slots:
            h_slot = self._host_free_slots.pop()
        elif self._host_lru:
            _, h_slot = self._host_lru.popitem(last=False)
        else:
            return
        self._host_arena[h_slot, :tot].copy_(row_u8)
        self._host_lru[key] = h_slot

    def _admit_l1_slot(self, key: tuple[int, int], protected: set[tuple[int, int]]) -> int:
        """Zero-D2H L1 admission: replaces lowest-frequency LRU victim (same-layer preferred on SPLIT refresh)."""
        with self._cache_lock:
            if key in self._host_lru:
                self._host_free_slots.append(self._host_lru.pop(key))
            evicted_key: tuple[int, int] | None = None
            if len(self._lru) < self.num_slots:
                s_idx = len(self._lru)
            else:
                v_key = None
                s_idx = -1
                if self._force_l1_refresh:
                    # Preserve per-layer L1 balance during SPLIT refresh by evicting oldest unprotected slot of SAME layer
                    # whenever this layer already holds >= target quota.
                    tgt_l = key[0]
                    per_l = max(4, self.num_slots // max(1, len(self._layer_meta)))
                    same_l = [(k, s) for k, s in self._lru.items() if k[0] == tgt_l]
                    if len(same_l) >= per_l:
                        for k_c, s_c in same_l:
                            if k_c not in protected:
                                v_key, s_idx = k_c, s_c
                                break
                if v_key is None:
                    v_key, s_idx, _ = self._peek_l1_victim(protected)
                if v_key is None:
                    evicted_key, s_idx = self._lru.popitem(last=False)
                else:
                    evicted_key = v_key
                    del self._lru[v_key]
            if evicted_key is not None:
                self._set_l1_slot_gpu(evicted_key, -1)
            self._lru[key] = s_idx
            self._set_l1_slot_gpu(key, s_idx)
            return s_idx

    def _insert_l2_from_cpu_grouped(
        self,
        layer_idx: int,
        src_u8: Any,
        disk_eids: list[int],
        store_indices: list[int],
        bg: int,
        bu: int,
        bd: int,
    ) -> None:
        """CPU-side zero-D2H L2 shadow insert overlapped directly with PCIe H2D transfer."""
        if self._host_arena is None or not store_indices:
            return
        k = len(disk_eids)
        u_dst0 = k * bg
        d_dst0 = k * (bg + bu)
        tot = bg + bu + bd
        for idx in store_indices:
            key = (layer_idx, disk_eids[idx])
            if key in self._lru or key in self._host_lru:
                continue
            if self._host_free_slots:
                h_slot = self._host_free_slots.pop()
            elif self._host_lru:
                _, h_slot = self._host_lru.popitem(last=False)
            else:
                return
            row = self._host_arena[h_slot]
            row[:bg].copy_(src_u8[idx * bg : (idx + 1) * bg])
            row[bg : bg + bu].copy_(src_u8[u_dst0 + idx * bu : u_dst0 + (idx + 1) * bu])
            row[bg + bu : tot].copy_(src_u8[d_dst0 + idx * bd : d_dst0 + (idx + 1) * bd])
            self._host_lru[key] = h_slot

    def _get_pf_fd(self, path: str) -> int:
        with self._pf_fd_lock:
            fd = self._pf_fds.get(path)
            if fd is None:
                fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
                self._pf_fds[path] = fd
            return fd

    def _borrow_pf_slot(self, tot: int):
        """Borrow a pre-allocated pinned CPU slot for background O_DIRECT prefetch (0 mmap/page-faults)."""
        import torch

        with self._pf_slot_lock:
            if not self._pf_pool_bufs and self.max_expert_bytes > 0:
                pin_ok = self.device.type == "cuda"
                n_cap = max(4, int(self._pf_pool_cap))
                sz = max(int(tot), int(self.max_expert_bytes))
                for sid in range(n_cap):
                    buf = pooled_empty(sz, dtype=torch.uint8, pin_memory=pin_ok)
                    self._pf_pool_bufs.append(buf)
                    self._pf_free_slots.append((sid, None))
            if not self._pf_free_slots:
                return None, None
            sid, ev = self._pf_free_slots.pop()
            buf = self._pf_pool_bufs[sid]
        if ev is not None:
            # A failed fence is not permission to overwrite a DMA source.
            ev.synchronize()
        return sid, buf

    def _release_pf_slot(self, sid: int, ev: Any = None) -> None:
        if sid is None or sid < 0:
            return
        with self._pf_slot_lock:
            if sid < len(self._pf_pool_bufs):
                self._pf_free_slots.append((sid, ev))

    def _recycle_future_slot(self, fut: Any) -> None:
        """Ensure any pinned buffer returned by a stale/discarded future is returned to the pool."""
        def _cb(done_f):
            try:
                if done_f.cancelled():
                    return
                res = done_f.result()
                if isinstance(res, tuple) and len(res) == 2:
                    self._release_pf_slot(res[0], None)
            except Exception:
                pass

        if fut.done():
            _cb(fut)
        else:
            fut.add_done_callback(_cb)

    def _read_single_expert_cpu_u8(self, layer_idx: int, eid: int):
        """Background thread-safe positioned read of 1 expert `[gate|up|down]` via O_DIRECT into a reusable pinned slot."""
        meta = self._layer_meta[layer_idx]
        bg, bu, bd, tot = int(meta["bg"]), int(meta["bu"]), int(meta["bd"]), int(meta["tot"])
        sid, out = self._borrow_pf_slot(tot)
        if out is None:
            return None
        try:
            mv = memoryview(out.numpy())[:tot]
            if meta["kind"] == "3d":
                specs = (
                    (str(meta["gate"].get("shard_path") or self.default_gguf_str), int(meta["gate"]["abs_offset"]) + eid * bg, 0, bg),
                    (str(meta["up"].get("shard_path") or self.default_gguf_str), int(meta["up"]["abs_offset"]) + eid * bu, bg, bu),
                    (str(meta["down"].get("shard_path") or self.default_gguf_str), int(meta["down"]["abs_offset"]) + eid * bd, bg + bu, bd),
                )
            else:
                ent = meta["by_id"][eid]
                specs = (
                    (str(ent["gate"].get("shard_path") or self.default_gguf_str), int(ent["gate"]["abs_offset"]), 0, bg),
                    (str(ent["up"].get("shard_path") or self.default_gguf_str), int(ent["up"]["abs_offset"]), bg, bu),
                    (str(ent["down"].get("shard_path") or self.default_gguf_str), int(ent["down"]["abs_offset"]), bg + bu, bd),
                )
            staging = getattr(self, "_staging", None)
            if staging is not None:
                for spec in specs:
                    staging._read_one(spec, mv)
                return (sid, out)
            for path, off, dst, nbytes in specs:
                fd = self._get_pf_fd(path)
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                    except OSError:
                        pass
                pos = 0
                if hasattr(os, "pread"):
                    while pos < nbytes:
                        chunk = os.pread(fd, nbytes - pos, off + pos)
                        if not chunk:
                            break
                        mv[dst + pos : dst + pos + len(chunk)] = chunk
                        pos += len(chunk)
                else:
                    with self._pf_fd_lock:
                        os.lseek(fd, off, os.SEEK_SET)
                        while pos < nbytes:
                            chunk = os.read(fd, nbytes - pos)
                            if not chunk:
                                break
                            mv[dst + pos : dst + pos + len(chunk)] = chunk
                            pos += len(chunk)
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            return (sid, out)
        except Exception:
            self._release_pf_slot(sid, None)
            raise

    def bind_external_expert_cache(self, cache: Any) -> None:
        """Share residency knowledge, not ownership or control of the Q1/ABC path."""
        self._external_expert_cache_ref = weakref.ref(cache) if cache is not None else None

    def _external_expert_cache(self):
        ref = getattr(self, '_external_expert_cache_ref', None)
        return ref() if ref is not None else None

    def _has_external_expert_cache(self) -> bool:
        return self.device.type == 'cuda' and self._external_expert_cache() is not None

    def _expert_is_resident(self, key) -> bool:
        if key in self._lru or key in self._host_lru:
            return True
        cache = self._external_expert_cache()
        return cache is not None and (key in cache._lru or key in cache._host_lru)

    def attach_pregating_layers(self, layers: Any) -> int:
        """Attach zero-substitution Pre-Gating prefetch hooks across all MoE layers (model-agnostic num_layers).

        At exact layer L (T=1), applies future layers' tiny resident routers + post_attention_layernorm
        to the exact live residual output h_L:
          - Verified on GPTOSS-120B: L->L+1 top-4 = 91.0% prec / 90.0% cold-miss recall,
            L->L+2 top-4 = 82.6% prec / 81.0% cold-miss recall, L->L+3 top-2 = 90.4% prec!
        ONLY queues cold experts (absent from L1 & L2) for background disk read with POSIX_FADV_DONTNEED;
        NEVER substitutes missing experts (100% exact mode preserved).
        """
        for hk in self._pregating_hooks:
            try:
                hk.remove()
            except Exception:
                pass
        self._pregating_hooks.clear()
        self._pregating_layers = list(layers)
        self._pregating_active = False
        if not hasattr(os, "pread") and getattr(self, "_staging", None) is None:
            return 0
        # Verify at least 2 layers have resident router/gate + post_attention_layernorm
        eligible = 0
        for li, lyr in enumerate(self._pregating_layers):
            mlp = getattr(lyr, "mlp", None)
            rtr = getattr(mlp, "router", None) or getattr(mlp, "gate", None)
            norm = getattr(lyr, "post_attention_layernorm", None)
            if rtr is not None and hasattr(rtr, "weight") and norm is not None and li in self._layer_meta:
                eligible += 1
        if eligible < 2:
            return 0

        for li, lyr in enumerate(self._pregating_layers):
            if li not in self._layer_meta:
                continue

            def _make_hook(layer_id: int):
                def _post_layer_hook(_m, _inp, out):
                    if os.environ.get("QUINTESSENTIA_DISABLE_PREFETCH") == "1" or os.environ.get("QUINTESSENTIA_DISABLE_PREGATING") == "1":
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    if h is None or h.ndim != 3 or int(h.shape[1]) != 1:
                        return
                    if h.device != self.device:
                        return
                    self._schedule_pregating_prefetch(layer_id, h[0, 0])
                return _post_layer_hook

            self._pregating_hooks.append(lyr.register_forward_hook(_make_hook(li)))
        self._pregating_active = True
        return len(self._pregating_hooks)

    def bind_prefetch_feedback(self, feedback) -> None:
        """Retire this request's own speculative reads, leaving unrelated work alone."""
        with self._prefetch_lock:
            old = getattr(self, "_prefetch_feedback", None)
            if old is not None:
                for key in list(old.pending):
                    future = self._prefetch_futures.pop(key, None)
                    if future is not None:
                        future.cancel()
                        self._recycle_future_slot(future)
                    ready = self._prefetch_ready.pop(key, None)
                    if isinstance(ready, tuple) and len(ready) == 2:
                        self._release_pf_slot(ready[0], None)
                    old.retire(key)
            self._prefetch_feedback = feedback

    def prefetch_expert_regions(self, regions: dict[int, list[int]], *, current_layer: int) -> int:
        """Queue raw host reads from prefill forecasts, independently of GPU B.

        No expert is executed/admitted to a compute cache here. Actual routing
        consumes matching bytes; stale predictions release their DMA leases.
        """
        if self._closed or os.environ.get('QUINTESSENTIA_DISABLE_PREFETCH') == '1':
            return 0
        keep = set(map(int, regions)) | {int(current_layer)}
        # The V4 caller supplies layers in traversal order, including empty
        # ones. Taking a numeric difference here would break at wrap-around.
        distances = {int(layer): d for d, layer in enumerate(regions, 1)}
        keys = []
        with self._cache_lock:
            for layer, eids in regions.items():
                meta = self._layer_meta.get(int(layer))
                if meta is None:
                    continue
                for eid in eids:
                    key = (int(layer), int(eid))
                    if 0 <= key[1] < meta['num_experts'] and not self._expert_is_resident(key) and key not in keys:
                        keys.append(key)
        with self._prefetch_lock:
            policy = getattr(self, "_prefetch_feedback", None)
            for key in list(self._prefetch_futures):
                if key[0] not in keep:
                    future = self._prefetch_futures.pop(key)
                    future.cancel()
                    self._recycle_future_slot(future)
            for key in list(self._prefetch_ready):
                if key[0] not in keep:
                    old = self._prefetch_ready.pop(key)
                    if isinstance(old, tuple) and len(old) == 2:
                        self._release_pf_slot(old[0], None)
            if policy is not None:
                policy.advance(self._prefetch_futures, self._prefetch_ready)
            if self._prefetch_pool is None:
                self._prefetch_pool = ThreadPoolExecutor(max_workers=4)
            budget = max(0, min(4, 12 - len(self._prefetch_futures) - len(self._prefetch_ready)))
            added = 0
            for key in keys:
                if added >= budget:
                    break
                if key in self._prefetch_ready or key in self._prefetch_futures:
                    continue
                if policy is not None and not policy.allows(key[0], distances[key[0]]):
                    continue
                self._prefetch_futures[key] = self._prefetch_pool.submit(self._read_single_expert_cpu_u8, *key)
                if policy is not None:
                    policy.issued(key, distances[key[0]])
                self.prefetch_submitted += 1
                added += 1
            return added

    def _schedule_pregating_prefetch(self, layer_idx: int, h_res_1d: Any) -> None:
        """Apply future layers' resident routers (L+2 top-4, L+3 top-2, L+1 top-4) to exact h_L and prefetch cold misses."""
        import torch
        import torch.nn.functional as F

        n_layers = len(self._pregating_layers)
        if layer_idx + 1 >= n_layers or (self.arena is None and not self._has_external_expert_cache()):
            return
        # Skip while inside CUDA graph capture (hooks are inactive in exact CUDAGraph anyway, safety guard)
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return

        # Horizon plan tuned from Bench10 + Margin Gate (eliminates low-confidence wasted NVMe reads!):
        #   L+2 & L+3 give ~44-66 ms lead time so reads finish BEFORE demand (zero single-thread stall!).
        base_margin = float(os.environ.get("QUINTESSENTIA_PREGATING_MARGIN", "0.2"))
        if os.environ.get("QUINTESSENTIA_PREGATING_NO_L1", "1") == "1":
            plan = ((2, 4, 1.0), (3, 2, 1.3))
        else:
            plan = ((2, 4, 1.0), (3, 2, 1.4), (1, 4, 0.5))
        h_vec = h_res_1d.detach().unsqueeze(0)
        idx_tensors: list[tuple[int, Any, Any]] = []
        with torch.no_grad():
            for horizon, k_pred, m_scale in plan:
                tgt = layer_idx + horizon
                if tgt >= n_layers or tgt not in self._layer_meta:
                    continue
                tgt_lyr = self._pregating_layers[tgt]
                mlp = getattr(tgt_lyr, "mlp", None)
                rtr = getattr(mlp, "router", None) or getattr(mlp, "gate", None)
                norm = getattr(tgt_lyr, "post_attention_layernorm", None)
                if rtr is None or norm is None:
                    continue
                rw = getattr(rtr, "weight", None)
                if rw is None or rw.device != h_vec.device:
                    continue
                rb = getattr(rtr, "bias", None)
                h_n = norm(h_vec)
                if h_n.dtype != rw.dtype:
                    h_n = h_n.to(rw.dtype)
                lg = F.linear(h_n, rw, rb)[0]
                n_exp = int(lg.shape[0])
                top_k_act = int(getattr(rtr, "top_k", getattr(mlp, "top_k", 4)))
                k_eff = min(k_pred, n_exp)
                k_pull = min(max(k_eff, top_k_act + 1), n_exp)
                tk = torch.topk(lg, k_pull, dim=-1)
                if base_margin > 0.0 and k_pull > top_k_act:
                    boundary = tk.values[top_k_act]
                    keep = (tk.values[:k_eff] - boundary) >= (base_margin * m_scale)
                else:
                    keep = torch.ones((k_eff,), dtype=torch.bool, device=lg.device)
                idx_tensors.append((tgt, tk.indices[:k_eff], keep))

        if not idx_tensors:
            return
        # Single tiny D2H transfer for all predicted expert ids + keep mask across horizons (~100 bytes!)
        cat_ids = torch.cat([t for _, t, _ in idx_tensors], dim=0).cpu().tolist()
        cat_keep = torch.cat([m for _, _, m in idx_tensors], dim=0).cpu().tolist()
        to_fetch: list[tuple[int, int]] = []
        off = 0
        with self._cache_lock:
            for tgt, t, _ in idx_tensors:
                cnt = int(t.numel())
                for eid, ok in zip(cat_ids[off : off + cnt], cat_keep[off : off + cnt]):
                    if not ok:
                        continue
                    k = (tgt, int(eid))
                    if self._expert_is_resident(k) or k in to_fetch:
                        continue
                    to_fetch.append(k)
                off += cnt

        if not to_fetch:
            return
        with self._prefetch_lock:
            if self._closed:
                return
            if self._prefetch_pool is None:
                pg_workers = max(1, min(8, int(os.environ.get("QUINTESSENTIA_PREGATING_WORKERS", "2"))))
                self._prefetch_pool = ThreadPoolExecutor(max_workers=pg_workers, thread_name_prefix="quint-moe-pg")
            stale_r = [rk for rk in self._prefetch_ready if rk[0] <= layer_idx or (layer_idx == 0 and rk[0] > 4)]
            for rk in stale_r:
                old_r = self._prefetch_ready.pop(rk, None)
                if isinstance(old_r, tuple) and len(old_r) == 2:
                    self._release_pf_slot(old_r[0], None)
            stale_f = [fk for fk in self._prefetch_futures if fk[0] <= layer_idx or (layer_idx == 0 and fk[0] > 4)]
            for fk in stale_f:
                f_old = self._prefetch_futures.pop(fk, None)
                if f_old is not None:
                    if not f_old.done():
                        f_old.cancel()
                    self._recycle_future_slot(f_old)
            while len(self._prefetch_ready) > 12:
                _, old_r = self._prefetch_ready.popitem(last=False)
                if isinstance(old_r, tuple) and len(old_r) == 2:
                    self._release_pf_slot(old_r[0], None)
            # Cap live in-flight futures to fixed pinned pool size (<=12 * 12.6 MiB ≈ 151 MiB)
            if len(self._prefetch_futures) >= 12:
                return
            budget = min(4, 12 - len(self._prefetch_futures))
            added = 0
            for k in to_fetch:
                if k in self._prefetch_ready or k in self._prefetch_futures:
                    continue
                fut = self._prefetch_pool.submit(self._read_single_expert_cpu_u8, k[0], k[1])
                self._prefetch_futures[k] = fut
                self.prefetch_submitted += 1
                added += 1
                if added >= budget:
                    break

    def _schedule_next_layer_prefetch(self, layer_idx: int, active_eids: Any) -> None:
        """Multi-horizon Markov L -> L+2, L+3, L+1 prefetch (fallback when Pre-Gating hooks are not active)."""
        if self._closed or self._pregating_active or os.environ.get("QUINTESSENTIA_DISABLE_PREFETCH") == "1":
            return
        if not hasattr(os, "pread") and getattr(self, "_staging", None) is None:
            return
        eids = [int(active_eids)] if isinstance(active_eids, int) else [int(e) for e in active_eids]
        if not eids:
            return
        to_fetch: list[tuple[int, int]] = []
        # Prioritize horizon d=2, then d=3 (enough NVMe lead time!), then d=1 as fallback
        with self._cache_lock:
            for horizon in (2, 3, 1):
                tgt_layer = layer_idx + horizon
                if tgt_layer not in self._layer_meta:
                    continue
                score_map: dict[int, float] = {}
                weight_norm = 0.0
                for rank, src_eid in enumerate(eids):
                    trans = self._route_trans_h.get((horizon, layer_idx, src_eid))
                    if not trans and horizon == 1:
                        trans = self._route_trans.get((layer_idx, src_eid))
                    if not trans:
                        continue
                    total_out = sum(trans.values())
                    if total_out < 3:
                        continue
                    rw = 1.0 / float(rank + 1)
                    weight_norm += rw
                    denom = max(1.0, float(total_out) / max(1.0, float(len(eids))))
                    for e_next, cnt in trans.items():
                        if cnt < 2:
                            continue
                        prob_est = min(1.0, float(cnt) / denom)
                        score_map[e_next] = score_map.get(e_next, 0.0) + rw * prob_est
                if not score_map or weight_norm <= 0.0:
                    continue
                cands = sorted(
                    ((e_next, sc / weight_norm) for e_next, sc in score_map.items()),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
                min_conf = 0.45 if horizon >= 2 else 0.50
                for e_next, conf in cands:
                    if conf < min_conf:
                        break
                    k = (tgt_layer, e_next)
                    if self._expert_is_resident(k) or k in to_fetch:
                        continue
                    to_fetch.append(k)
                    if len(to_fetch) >= 2:
                        break
                if len(to_fetch) >= 2:
                    break
        if not to_fetch:
            return
        with self._prefetch_lock:
            if self._closed:
                return
            if self._prefetch_pool is None:
                self._prefetch_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="quint-moe-pf")
            stale_r = [rk for rk in self._prefetch_ready if rk[0] <= layer_idx or (layer_idx == 0 and rk[0] > 4)]
            for rk in stale_r:
                old_r = self._prefetch_ready.pop(rk, None)
                if isinstance(old_r, tuple) and len(old_r) == 2:
                    self._release_pf_slot(old_r[0], None)
            stale_f = [fk for fk in self._prefetch_futures if fk[0] <= layer_idx or (layer_idx == 0 and fk[0] > 4)]
            for fk in stale_f:
                f_old = self._prefetch_futures.pop(fk, None)
                if f_old is not None:
                    if not f_old.done():
                        f_old.cancel()
                    self._recycle_future_slot(f_old)
            while len(self._prefetch_ready) > 8:
                _, old_r = self._prefetch_ready.popitem(last=False)
                if isinstance(old_r, tuple) and len(old_r) == 2:
                    self._release_pf_slot(old_r[0], None)
            if len(self._prefetch_futures) >= 12:
                return
            budget = min(len(to_fetch), 12 - len(self._prefetch_futures))
            added = 0
            for k in to_fetch:
                if k in self._prefetch_ready or k in self._prefetch_futures:
                    continue
                fut = self._prefetch_pool.submit(self._read_single_expert_cpu_u8, k[0], k[1])
                self._prefetch_futures[k] = fut
                self.prefetch_submitted += 1
                added += 1
                if added >= budget:
                    break

    def _pop_prefetched_cpu(self, key: tuple[int, int]):
        with self._prefetch_lock:
            policy = getattr(self, "_prefetch_feedback", None)
            t = self._prefetch_ready.pop(key, None)
            if t is not None:
                self.prefetch_ready_at_demand += 1
                if policy is not None:
                    policy.settle(policy.at_demand(key), True, True)
                return t
            fut = self._prefetch_futures.pop(key, None)
            if fut is not None:
                was_ready = fut.done()
                ticket = policy.at_demand(key) if policy is not None else None
        if fut is not None:
            res = None
            try:
                res = fut.result(timeout=5.0)
                if res is not None:
                    if was_ready:
                        self.prefetch_ready_at_demand += 1
                    else:
                        self.prefetch_late_at_demand += 1
                return res
            except Exception:
                self._recycle_future_slot(fut)
                return None
            finally:
                if ticket is not None:
                    # Never hold the queue lock over a disk wait or attribute
                    # completion to a later turn after cancel or timeout.
                    with self._prefetch_lock:
                        if policy is self._prefetch_feedback:
                            policy.settle(ticket, was_ready, res is not None)
        return None

    def try_forward_fused_mxfp4_t1_all_l1_gpu(
        self,
        layer_idx: int,
        self_exp: Any,
        x: Any,
        top_k_index: Any,
        top_k_weights: Any,
        has_bias: bool,
    ):
        """Zero-tolist GPU-only L1 fast path for exact T=1 MoE decode when ALL selected experts reside in L1 VRAM.

        Returns None immediately on ANY L1 miss so the caller falls through to exact L2/prefetch/disk fetch
        (ZERO expert substitution!).
        """
        import torch

        if self.arena is None or self.device.type != "cuda":
            return None
        tbl = self._l1_slot_map_gpu.get(layer_idx)
        meta = self._layer_meta.get(layer_idx)
        if tbl is None or meta is None:
            return None
        if (
            int(meta["gate"]["ggml_type"]) != GGML_TYPE_MXFP4
            or int(meta["up"]["ggml_type"]) != GGML_TYPE_MXFP4
            or int(meta["down"]["ggml_type"]) != GGML_TYPE_MXFP4
        ):
            return None
        if getattr(self_exp, "has_post_expert_norm", False) and hasattr(self_exp, "norm"):
            return None
        if getattr(self, "_l1_eids_tracked", False):
            if len(self._l1_eids_by_layer.get(layer_idx, ())) < int(top_k_index.shape[-1]):
                return None
        idx0 = top_k_index[0].to(dtype=torch.long)
        n_exp = int(tbl.shape[0])
        if n_exp <= 0 or idx0.numel() == 0:
            return None
        # Reject out-of-range expert indices explicitly rather than clamping them to 0 / n_exp - 1.
        in_range = (idx0 >= 0) & (idx0 < n_exp)
        safe_idx = torch.where(in_range, idx0, 0)
        slots_gpu = torch.where(in_range, tbl.index_select(0, safe_idx), -1)
        if bool((slots_gpu < 0).any().item()):
            return None  # At least one expert missing from L1 or out-of-range -> exact L2/disk path!

        from src.quintessentia_mxfp4_nvrtc import launch_mxfp4_combinatorial_moe_t1

        bg, bu, tot = int(meta["bg"]), int(meta["bu"]), int(meta["tot"])
        _, inter_dim, hidden_dim = meta["gate"]["torch_shape"]
        gb = ub = db = None
        biases_map = getattr(self, "_biases", None)
        if has_bias and isinstance(biases_map, dict) and layer_idx in biases_map:
            b_ent = biases_map.get(layer_idx)
            if b_ent is not None and len(b_ent) >= 3:
                def _pick_bias(bt):
                    if bt is None:
                        return None
                    sel = bt.index_select(0, safe_idx.to(bt.device))
                    if sel.device != x.device or sel.dtype != x.dtype:
                        sel = sel.to(device=x.device, dtype=x.dtype)
                    return sel
                gb = _pick_bias(b_ent[0])
                ub = _pick_bias(b_ent[1])
                db = _pick_bias(b_ent[2])

        if hasattr(self_exp, "alpha") and hasattr(self_exp, "limit"):
            alpha_v = float(self_exp.alpha)
            limit_v = float(self_exp.limit)
            up_plus_one = True
        else:
            alpha_v = 1.0
            limit_v = 0.0
            up_plus_one = False

        self.hits += int(idx0.numel())
        self.gpu_l1_fast_layers += 1
        return launch_mxfp4_combinatorial_moe_t1(
            x=x,
            arena=self.arena,
            stage=self._stage_gpu,
            slot_ids_gpu=slots_gpu,
            router_weights=top_k_weights[0],
            inter_dim=int(inter_dim),
            hidden_dim=int(hidden_dim),
            arena_stride=int(self.arena.shape[1]),
            stage_stride=int(self._stage_gpu.shape[1]) if self._stage_gpu is not None else tot,
            gate_off=0,
            up_off=bg,
            down_off=bg + bu,
            gate_bias=gb,
            up_bias=ub,
            down_bias=db,
            alpha=alpha_v,
            limit=limit_v,
            up_plus_one=up_plus_one,
        )

    def forward_fused_mxfp4_t1(
        self,
        layer_idx: int,
        self_exp: Any,
        x: Any,
        exp_ids: list[int],
        weights: Any,
        biases: Any,
    ):
        """Unified Combinatorial Multi-Cube MXFP4 T=1 execution across L1 VRAM, L2 Host RAM, Prefetch, and Disk."""
        import torch

        dev = _canonical_device(x.device)
        if dev.type != "cuda" or dev != self.device:
            return None
        meta = self._layer_meta.get(layer_idx)
        if meta is None:
            return None
        if (
            int(meta["gate"]["ggml_type"]) != GGML_TYPE_MXFP4
            or int(meta["up"]["ggml_type"]) != GGML_TYPE_MXFP4
            or int(meta["down"]["ggml_type"]) != GGML_TYPE_MXFP4
        ):
            return None
        if getattr(self_exp, "has_post_expert_norm", False) and hasattr(self_exp, "norm"):
            return None
        _, inter_dim, hidden_dim = meta["gate"]["torch_shape"]
        if (inter_dim & 31) != 0 or (hidden_dim & 31) != 0:
            return None

        from src.quintessentia_mxfp4_nvrtc import launch_mxfp4_combinatorial_moe_t1

        tot = int(meta["tot"])
        bg, bu, bd = int(meta["bg"]), int(meta["bu"]), int(meta["bd"])

        # Update combinatorial multi-horizon Markov (L-1, L-2, L-3 -> L) transition tables across ALL active experts
        for horizon in (1, 2, 3):
            prev_eids = self._last_layer_eids.get(layer_idx - horizon)
            if prev_eids:
                for src_eid in prev_eids:
                    tmap_h = self._route_trans_h.setdefault((horizon, layer_idx - horizon, src_eid), {})
                    for eid in exp_ids:
                        tmap_h[eid] = tmap_h.get(eid, 0) + 1
                    if horizon == 1:
                        tmap = self._route_trans.setdefault((layer_idx - 1, src_eid), {})
                        for eid in exp_ids:
                            tmap[eid] = tmap.get(eid, 0) + 1
        if exp_ids:
            self._last_layer_top1[layer_idx] = exp_ids[0]
            self._last_layer_eids[layer_idx] = tuple(int(e) for e in exp_ids)
        self._freq_ticks += len(exp_ids)
        if self._freq_ticks >= 4096:
            self._freq_ticks = 0
            for fk in list(self._freq.keys()):
                nv = (self._freq[fk] + 1) >> 1
                self._freq[fk] = nv
        for eid in exp_ids:
            k = (layer_idx, eid)
            self._freq[k] = self._freq.get(k, 0) + 1

        # Partition exp_ids across L1 VRAM Core / L2 Host RAM Shadow / Async Prefetch / Cold Disk
        protected = {(layer_idx, eid) for eid in exp_ids}
        can_admit = self.arena is not None and self.num_slots >= len(exp_ids)
        l2_eids: list[int] = []
        pf_cpu_map: dict[int, Any] = {}
        disk_eids: list[int] = []
        seen_miss: set[int] = set()

        with self._cache_lock:
            for eid in exp_ids:
                key = (layer_idx, eid)
                if self.arena is not None and key in self._lru:
                    self.hits += 1
                    self._lru.move_to_end(key)
                elif eid not in seen_miss:
                    seen_miss.add(eid)
                    if self._host_arena is not None and key in self._host_lru:
                        self.host_hits += 1
                        l2_eids.append(eid)
                    else:
                        pf_t = self._pop_prefetched_cpu(key)
                        if pf_t is not None:
                            self.prefetch_hits += 1
                            pf_cpu_map[eid] = pf_t
                        else:
                            self.misses += 1
                            disk_eids.append(eid)

        # Ensure reusable GPU staging buffer exists for frequency-gated transient experts (slot < 0)
        need_s = len(l2_eids) + len(pf_cpu_map) + len(disk_eids)
        if need_s > 0:
            if self._stage_gpu is None or self._stage_gpu.shape[0] < need_s or self._stage_gpu.shape[1] < tot:
                self._stage_gpu = torch.empty((max(need_s, 8), max(tot, self.max_expert_bytes)), dtype=torch.uint8, device=dev)

        stage_map: dict[int, int] = {}
        next_stage = 0

        # 1a. Promote L2 Host RAM hits via dedicated pinned H2D (ZERO D2H!)
        if l2_eids:
            if self._h2d_event is not None:
                self._h2d_event.synchronize()
            l2_count = len(l2_eids)
            if self._h2d_pin is None or self._h2d_pin.shape[0] < l2_count or self._h2d_pin.shape[1] < tot:
                self._h2d_pin = pooled_empty(
                    (max(l2_count, 8), max(tot, self.max_expert_bytes)),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
            if self._h2d_event is None and dev.type == "cuda":
                self._h2d_event = torch.cuda.Event()
            l2_plans: list[tuple[int, bool]] = []
            with self._cache_lock:
                for idx_r, eid in enumerate(l2_eids):
                    key = (layer_idx, eid)
                    admit = can_admit and self._should_admit_l1(key, protected, from_l2=True)
                    if admit:
                        h_slot = self._host_lru.pop(key)
                        self._h2d_pin[idx_r, :tot].copy_(self._host_arena[h_slot, :tot])
                        self._host_free_slots.append(h_slot)
                    else:
                        h_slot = self._host_lru[key]
                        self._host_lru.move_to_end(key)
                        self._h2d_pin[idx_r, :tot].copy_(self._host_arena[h_slot, :tot])
                    l2_plans.append((eid, admit))
                pin_batch = self._h2d_pin[:l2_count, :tot]
                for i_r, (eid, admit) in enumerate(l2_plans):
                    if admit:
                        s_idx = self._admit_l1_slot((layer_idx, eid), protected)
                        self.arena[s_idx, :tot].copy_(pin_batch[i_r], non_blocking=True)
                    else:
                        self._stage_gpu[next_stage, :tot].copy_(pin_batch[i_r], non_blocking=True)
                        stage_map[eid] = -(next_stage + 1)
                        next_stage += 1
            if self._h2d_event is not None:
                self._h2d_event.record()

        # 1b. Promote Async Prefetch hits DIRECTLY from pre-allocated pinned slots via async PCIe DMA
        #     (ZERO CPU memcpy into _h2d_pin, ZERO main-thread L2 copy, ZERO page faults!)
        if pf_cpu_map:
            pf_sids_to_release: list[int] = []
            for eid, pf_item in pf_cpu_map.items():
                if isinstance(pf_item, tuple) and len(pf_item) == 2:
                    pf_sid, pf_t = pf_item
                else:
                    pf_sid, pf_t = -1, pf_item
                key = (layer_idx, eid)
                admit = can_admit and self._should_admit_l1(key, protected, from_l2=False)
                if admit:
                    s_idx = self._admit_l1_slot(key, protected)
                    self.arena[s_idx, :tot].copy_(pf_t[:tot], non_blocking=True)
                else:
                    self._stage_gpu[next_stage, :tot].copy_(pf_t[:tot], non_blocking=True)
                    stage_map[eid] = -(next_stage + 1)
                    next_stage += 1
                    self._insert_l2_single_u8(key, pf_t[:tot])
                if pf_sid >= 0:
                    pf_sids_to_release.append(pf_sid)
            if pf_sids_to_release:
                pf_ev = torch.cuda.Event() if dev.type == "cuda" else None
                if pf_ev is not None:
                    pf_ev.record()
                for pf_sid in pf_sids_to_release:
                    self._release_pf_slot(pf_sid, pf_ev)

        # 2. Fetch cold disk misses in ONE parallel O_DIRECT batch; shadow-insert transient ones into L2 on CPU
        #    overlapped directly with PCIe H2D transfer (ZERO D2H, ZERO L1 Core pollution!).
        if disk_eids:
            disk_admit: list[bool] = [
                can_admit and self._should_admit_l1((layer_idx, eid), protected)
                for eid in disk_eids
            ]
            store_l2_idxs = [i for i, adm in enumerate(disk_admit) if not adm]
            cb = (
                (lambda src_u8: self._insert_l2_from_cpu_grouped(layer_idx, src_u8, disk_eids, store_l2_idxs, bg, bu, bd))
                if (self._host_arena is not None and store_l2_idxs)
                else None
            )
            mg, mu, md = self._fetch_grouped_u8(meta, disk_eids, on_cpu_ready=cb)
            miss_packed = torch.cat([mg, mu, md], dim=1)
            admit_rows: list[int] = []
            target_slots: list[int] = []
            for idx_d, eid in enumerate(disk_eids):
                if disk_admit[idx_d]:
                    target_slots.append(self._admit_l1_slot((layer_idx, eid), protected))
                    admit_rows.append(idx_d)
                else:
                    self._stage_gpu[next_stage, :tot].copy_(miss_packed[idx_d])
                    stage_map[eid] = -(next_stage + 1)
                    next_stage += 1
            if target_slots:
                slot_t = torch.tensor(target_slots, dtype=torch.long, device=dev)
                if len(admit_rows) == len(disk_eids):
                    self.arena[:, :tot].index_copy_(0, slot_t, miss_packed)
                else:
                    row_t = torch.tensor(admit_rows, dtype=torch.long, device=dev)
                    self.arena[:, :tot].index_copy_(0, slot_t, miss_packed.index_select(0, row_t))

        # 3. Kick off async combinatorial Markov L->L+1 prefetch while GPU runs fused MXFP4 kernels!
        if exp_ids:
            self._schedule_next_layer_prefetch(layer_idx, exp_ids)

        # 4. Build unified combinatorial slot_ids across L1 VRAM (>=0) and Staging (<0)
        slot_ids = [
            self._lru[(layer_idx, eid)] if (self.arena is not None and (layer_idx, eid) in self._lru) else stage_map[eid]
            for eid in exp_ids
        ]

        gb = biases[0] if (biases is not None and biases[0] is not None) else None
        ub = biases[1] if (biases is not None and biases[1] is not None) else None
        db = biases[2] if (biases is not None and biases[2] is not None) else None

        if hasattr(self_exp, "alpha") and hasattr(self_exp, "limit"):
            alpha_v = float(self_exp.alpha)
            limit_v = float(self_exp.limit)
            up_plus_one = True
        else:
            alpha_v = 1.0
            limit_v = 0.0
            up_plus_one = False

        return launch_mxfp4_combinatorial_moe_t1(
            x=x,
            arena=self.arena,
            stage=self._stage_gpu,
            slot_ids=slot_ids,
            router_weights=weights,
            inter_dim=int(inter_dim),
            hidden_dim=int(hidden_dim),
            arena_stride=int(self.arena.shape[1]) if self.arena is not None else tot,
            stage_stride=int(self._stage_gpu.shape[1]) if self._stage_gpu is not None else tot,
            gate_off=0,
            up_off=bg,
            down_off=bg + bu,
            gate_bias=gb,
            up_bias=ub,
            down_bias=db,
            alpha=alpha_v,
            limit=limit_v,
            up_plus_one=up_plus_one,
            zero_block_thresh=0.0,
        )

    def lookup_biases(self, layer_idx: int, exp_ids: list[int], dev: Any, comp_dtype: Any):
        import torch

        biases_map = getattr(self, "_biases", None)
        if not isinstance(biases_map, dict):
            return None
        entry = biases_map.get(layer_idx)
        if entry is None or len(entry) < 3:
            return None
        gb, ub, db = entry[0], entry[1], entry[2]
        if gb is None and ub is None and db is None:
            return None
        idx_cpu = torch.tensor(exp_ids, dtype=torch.long, device="cpu")
        g_sel = gb.index_select(0, idx_cpu.to(gb.device)).to(device=dev, dtype=comp_dtype) if gb is not None else None
        u_sel = ub.index_select(0, idx_cpu.to(ub.device)).to(device=dev, dtype=comp_dtype) if ub is not None else None
        d_sel = db.index_select(0, idx_cpu.to(db.device)).to(device=dev, dtype=comp_dtype) if db is not None else None
        return g_sel, u_sel, d_sel

    def _fetch_grouped_u8(self, meta: dict[str, Any], exp_ids: list[int], on_cpu_ready: Any = None):
        """Reads ``[all_gates | all_ups | all_downs]`` so consecutive experts coalesce into sequential NVMe reads."""
        k = len(exp_ids)
        bg, bu, bd, tot = meta["bg"], meta["bu"], meta["bd"], meta["tot"]
        u_dst0 = k * bg
        d_dst0 = k * (bg + bu)
        if meta["kind"] == "3d":
            g_path = str(meta["gate"].get("shard_path") or self.default_gguf_str)
            u_path = str(meta["up"].get("shard_path") or self.default_gguf_str)
            d_path = str(meta["down"].get("shard_path") or self.default_gguf_str)
            g_base = int(meta["gate"]["abs_offset"])
            u_base = int(meta["up"]["abs_offset"])
            d_base = int(meta["down"]["abs_offset"])
            g_tasks = [(g_path, g_base + eid * bg, idx * bg, bg) for idx, eid in enumerate(exp_ids)]
            u_tasks = [(u_path, u_base + eid * bu, u_dst0 + idx * bu, bu) for idx, eid in enumerate(exp_ids)]
            d_tasks = [(d_path, d_base + eid * bd, d_dst0 + idx * bd, bd) for idx, eid in enumerate(exp_ids)]
        else:
            by_id = meta["by_id"]
            g_tasks = [
                (str(by_id[eid]["gate"].get("shard_path") or self.default_gguf_str), int(by_id[eid]["gate"]["abs_offset"]), idx * bg, bg)
                for idx, eid in enumerate(exp_ids)
            ]
            u_tasks = [
                (str(by_id[eid]["up"].get("shard_path") or self.default_gguf_str), int(by_id[eid]["up"]["abs_offset"]), u_dst0 + idx * bu, bu)
                for idx, eid in enumerate(exp_ids)
            ]
            d_tasks = [
                (str(by_id[eid]["down"].get("shard_path") or self.default_gguf_str), int(by_id[eid]["down"]["abs_offset"]), d_dst0 + idx * bd, bd)
                for idx, eid in enumerate(exp_ids)
            ]
        u8 = self._staging.fetch_to_device(g_tasks + u_tasks + d_tasks, k * tot, on_cpu_ready=on_cpu_ready)
        return (
            u8[:u_dst0].reshape(k, bg),
            u8[u_dst0:d_dst0].reshape(k, bu),
            u8[d_dst0 : k * tot].reshape(k, bd),
        )

    def _dequant_split(self, g_raw: Any, u_raw: Any, d_raw: Any, k: int, meta: dict[str, Any], dtype: Any):
        g_inf, u_inf, d_inf = meta["gate"], meta["up"], meta["down"]
        _, g1, g2 = g_inf["torch_shape"]
        _, u1, u2 = u_inf["torch_shape"]
        _, d1, d2 = d_inf["torch_shape"]
        gate_w = self.source._decode_u8_tensor(g_raw, int(g_inf["ggml_type"]), (k, g1, g2), dtype=dtype)
        up_w = self.source._decode_u8_tensor(u_raw, int(u_inf["ggml_type"]), (k, u1, u2), dtype=dtype)
        down_w = self.source._decode_u8_tensor(d_raw, int(d_inf["ggml_type"]), (k, d1, d2), dtype=dtype)
        return gate_w, up_w, down_w

    def _dequant_packed(self, packed_u8: Any, meta: dict[str, Any], dtype: Any):
        k = packed_u8.shape[0]
        bg, bu, bd = meta["bg"], meta["bu"], meta["bd"]
        g_raw = packed_u8[:, :bg].contiguous().reshape(-1)
        u_raw = packed_u8[:, bg : bg + bu].contiguous().reshape(-1)
        d_raw = packed_u8[:, bg + bu : bg + bu + bd].contiguous().reshape(-1)
        return self._dequant_split(g_raw, u_raw, d_raw, k, meta, dtype)

    def raw_expert_bytes(self, layer_idx: int) -> int:
        """Exact quantized row size including gate, up and down blocks."""
        return int(self._layer_meta[int(layer_idx)]["tot"])

    def fetch_raw_u8(self, layer_idx: int, exp_ids: list[int]) -> tuple[dict[int, tuple[Any, Any, Any]], int]:
        """Linear CPU->GPU raw-byte injection: streams quantized GGUF bytes directly to GPU (0 CPU compute / 0 dequant!)."""
        if not exp_ids:
            return {}, 0
        meta = self._layer_meta[int(layer_idx)]
        import torch
        raw_map = {}
        missing = []
        bg, bu, tot = int(meta['bg']), int(meta['bu']), int(meta['tot'])
        for eid in exp_ids:
            item = self._pop_prefetched_cpu((int(layer_idx),int(eid)))
            if item is None:
                missing.append(int(eid))
                continue
            sid, host = item if isinstance(item,tuple) and len(item)==2 else (-1,item)
            row = host[:tot]
            if self.device.type=='cpu':
                packed=pooled_empty(row.shape,dtype=row.dtype,device='cpu',pool_tag='queued_raw_copy')
                packed.copy_(row)
            else:
                packed=row.to(self.device,non_blocking=row.is_pinned())
            raw_map[int(eid)] = (packed[:bg],packed[bg:bg+bu],packed[bg+bu:tot])
            self.prefetch_hits += 1
            if sid >= 0:
                event = torch.cuda.Event() if self.device.type=='cuda' else None
                if event is not None:
                    event.record(torch.cuda.current_stream(self.device))
                self._release_pf_slot(sid,event)
        if missing:
            g2, u2, d2 = self._fetch_grouped_u8(meta, missing)
            raw_map.update({eid:(g2[i],u2[i],d2[i]) for i,eid in enumerate(missing)})
        return raw_map, int(len(exp_ids) * meta["tot"])

    def dequant_raw_u8(
        self,
        layer_idx: int,
        raw_map: dict[int, tuple[Any, Any, Any]],
        exp_ids: list[int],
        dtype: Any,
    ) -> dict[int, tuple[Any, Any]]:
        """GPU-side selective dequantization: dequantizes ONLY router-selected experts from pre-injected VRAM raw bytes."""
        import torch

        if not exp_ids:
            return {}
        meta = self._layer_meta[int(layer_idx)]
        k = len(exp_ids)
        if k == 1:
            e0 = int(exp_ids[0])
            g_r, u_r, d_r = raw_map[e0]
            g_w, u_w, d_w = self._dequant_split(g_r.reshape(-1), u_r.reshape(-1), d_r.reshape(-1), 1, meta, dtype)
            return {e0: (torch.cat([g_w[0], u_w[0]], dim=0).contiguous(), d_w[0].contiguous())}
        g_cat = torch.cat([raw_map[int(e)][0] for e in exp_ids], dim=0).reshape(-1)
        u_cat = torch.cat([raw_map[int(e)][1] for e in exp_ids], dim=0).reshape(-1)
        d_cat = torch.cat([raw_map[int(e)][2] for e in exp_ids], dim=0).reshape(-1)
        g_w, u_w, d_w = self._dequant_split(g_cat, u_cat, d_cat, k, meta, dtype)
        return {
            int(eid): (torch.cat([g_w[j], u_w[j]], dim=0).contiguous(), d_w[j].contiguous())
            for j, eid in enumerate(exp_ids)
        }

    def observe_prefill_counts(self, layer_idx: int, counts: dict[int, int]) -> None:
        """Pick balanced per-layer L1/L2 prefill warming targets without inflating decode LFU counters."""
        if not counts:
            return
        # Seed freq gently (capped at 1) so prefill warms all 36 layers evenly without ossifying L1 against decode!
        for eid in counts:
            k = (layer_idx, int(eid))
            if k not in self._freq:
                self._freq[k] = 1
        n_layers = max(1, len(self._layer_meta))
        q_l1 = max(1, self.num_slots // n_layers) if self.num_slots > 0 else 0
        q_l2 = max(1, self._host_slots // n_layers) if self._host_slots > 0 else 0
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        l1_set = {int(e) for e, _ in ranked[:q_l1]}
        l2_set = {int(e) for e, _ in ranked[q_l1 : q_l1 + q_l2]}
        self._prefill_l1_targets[layer_idx] = l1_set
        self._prefill_l2_targets[layer_idx] = l2_set

    def _stage_l2_host_rows(self, layer_idx: int, exp_ids: list[int], tot: int):
        """Keep DMA sources independent of immediately reusable L2 slots.

        One reusable pinned batch is fenced before its next CPU overwrite.
        If optional staging cannot fit, callers use synchronous H2D instead.
        """
        import torch
        if not exp_ids:
            return None
        if self._h2d_event is not None:
            self._h2d_event.synchronize()
        count = len(exp_ids)
        if self._h2d_pin is None or self._h2d_pin.shape[0] < count or self._h2d_pin.shape[1] < tot:
            try:
                staging = pooled_empty(
                    (max(count, 8), max(tot, self.max_expert_bytes)), dtype=torch.uint8,
                    pin_memory=self.device.type == 'cuda', pool_tag='io_staging')
            except PoolExhausted:
                self.host_staging_fallbacks = getattr(self, 'host_staging_fallbacks', 0) + 1
                return None
            self._h2d_pin = staging
        if self._h2d_event is None and self.device.type == 'cuda':
            self._h2d_event = torch.cuda.Event()
        for i, eid in enumerate(exp_ids):
            self._h2d_pin[i, :tot].copy_(self._host_arena[self._host_lru[(layer_idx, eid)], :tot])
        return self._h2d_pin[:count, :tot]

    def load_batch(self, layer_idx: int, batch_ids: list[int], dev: Any, comp_dtype: Any, allow_evict: bool):
        import torch

        dev = _canonical_device(dev)
        meta = self._layer_meta[layer_idx]
        bg, bu, bd, tot = int(meta["bg"]), int(meta["bu"]), int(meta["bd"]), int(meta["tot"])
        k = len(batch_ids)
        with self._cache_lock:
            if ((self.arena is None or dev != self.device) and self._host_arena is None
                    and not (dev == self.device and self._has_external_expert_cache())):
                self.misses += k
                g2, u2, d2 = self._fetch_grouped_u8(meta, batch_ids)
                return self._dequant_split(
                    g2.to(device=dev).reshape(-1),
                    u2.to(device=dev).reshape(-1),
                    d2.to(device=dev).reshape(-1),
                    k,
                    meta,
                    comp_dtype,
                )

            use_l1 = self.arena is not None and dev == self.device
            l2_eids: list[int] = []
            pf_cpu_map: dict[int, Any] = {}
            miss_ids: list[int] = []
            seen_miss: set[int] = set()
            for eid in batch_ids:
                key = (layer_idx, eid)
                if use_l1 and key in self._lru:
                    self.hits += 1
                    if allow_evict:
                        self._lru.move_to_end(key)
                elif eid not in seen_miss:
                    seen_miss.add(eid)
                    if self._host_arena is not None and key in self._host_lru:
                        self.host_hits += 1
                        l2_eids.append(eid)
                    else:
                        pf_t = self._pop_prefetched_cpu(key)
                        if pf_t is not None:
                            self.prefetch_hits += 1
                            pf_cpu_map[eid] = pf_t
                        else:
                            self.misses += 1
                            miss_ids.append(eid)

            if use_l1 and not l2_eids and not pf_cpu_map and not miss_ids:
                slots = torch.tensor([self._lru[(layer_idx, eid)] for eid in batch_ids], dtype=torch.long, device=dev)
                packed = self.arena.index_select(0, slots)[:, :tot]
                return self._dequant_packed(packed, meta, comp_dtype)

            protected = {(layer_idx, eid) for eid in batch_ids}
            pf_l1 = self._prefill_l1_targets.get(layer_idx) if (use_l1 and not allow_evict) else None
            pf_l2 = self._prefill_l2_targets.get(layer_idx) if not allow_evict else None
            can_admit = use_l1 and (
                (allow_evict and self.num_slots >= len(batch_ids))
                or (len(self._lru) + len(l2_eids) + len(pf_cpu_map) + len(miss_ids) <= self.num_slots)
            )
            transient_u8: dict[int, Any] = {}

            l2_staging = self._stage_l2_host_rows(layer_idx, l2_eids, tot)
            async_l2 = dev.type == 'cuda' and l2_staging is not None
            for l2_i, eid in enumerate(l2_eids):
                key = (layer_idx, eid)
                if pf_l1 is not None:
                    admit = can_admit and eid in pf_l1 and (len(self._lru) < self.num_slots or self._should_admit_l1(key, protected, from_l2=True))
                else:
                    admit = can_admit and self._should_admit_l1(key, protected, from_l2=True)
                if admit:
                    h_slot = self._host_lru.pop(key)
                    row_cpu = l2_staging[l2_i] if l2_staging is not None else self._host_arena[h_slot, :tot]
                    s_idx = self._admit_l1_slot(key, protected)
                    self.arena[s_idx, :tot].copy_(row_cpu, non_blocking=async_l2)
                    self._host_free_slots.append(h_slot)
                else:
                    h_slot = self._host_lru[key]
                    self._host_lru.move_to_end(key)
                    row_cpu = l2_staging[l2_i] if l2_staging is not None else self._host_arena[h_slot, :tot]
                    transient_u8[eid] = (row_cpu.to(device=dev, non_blocking=async_l2)
                                         if dev.type == 'cuda' else pooled_cpu(row_cpu, tag='io_staging'))
            if l2_staging is not None and self._h2d_event is not None:
                self._h2d_event.record(torch.cuda.current_stream(dev))

            if pf_cpu_map:
                pf_sids: list[int] = []
                for eid, pf_item in pf_cpu_map.items():
                    if isinstance(pf_item, tuple) and len(pf_item) == 2:
                        pf_sid, pf_t = pf_item
                    else:
                        pf_sid, pf_t = -1, pf_item
                    key = (layer_idx, eid)
                    if pf_l1 is not None:
                        admit = can_admit and eid in pf_l1 and (len(self._lru) < self.num_slots or self._should_admit_l1(key, protected, from_l2=False))
                    else:
                        admit = can_admit and self._should_admit_l1(key, protected, from_l2=False)
                    if admit:
                        s_idx = self._admit_l1_slot(key, protected)
                        self.arena[s_idx, :tot].copy_(pf_t[:tot], non_blocking=(dev.type == "cuda"))
                    else:
                        transient_u8[eid] = pf_t[:tot].to(device=dev, non_blocking=(dev.type == "cuda"))
                        if self._host_arena is not None and (pf_l2 is None or eid in pf_l2):
                            self._insert_l2_single_u8(key, pf_t[:tot])
                    if pf_sid >= 0:
                        pf_sids.append(pf_sid)
                if pf_sids:
                    pf_ev = torch.cuda.Event() if dev.type == "cuda" else None
                    if pf_ev is not None:
                        pf_ev.record()
                    for pf_sid in pf_sids:
                        self._release_pf_slot(pf_sid, pf_ev)

            if miss_ids:
                if pf_l1 is not None:
                    admit_flags = [
                        can_admit and eid in pf_l1 and (len(self._lru) < self.num_slots or self._should_admit_l1((layer_idx, eid), protected))
                        for eid in miss_ids
                    ]
                else:
                    admit_flags = [
                        can_admit and self._should_admit_l1((layer_idx, eid), protected)
                        for eid in miss_ids
                    ]
                if pf_l2 is not None:
                    store_l2_idxs = [i for i, eid in enumerate(miss_ids) if (eid in pf_l2) and not admit_flags[i]]
                else:
                    store_l2_idxs = [i for i, adm in enumerate(admit_flags) if not adm]
                cb = (
                    (lambda src_u8: self._insert_l2_from_cpu_grouped(layer_idx, src_u8, miss_ids, store_l2_idxs, bg, bu, bd))
                    if (self._host_arena is not None and store_l2_idxs)
                    else None
                )
                mg, mu, md = self._fetch_grouped_u8(meta, miss_ids, on_cpu_ready=cb)
                if not any(admit_flags) and not l2_eids and not pf_cpu_map and miss_ids == batch_ids:
                    return self._dequant_split(
                        mg.to(device=dev).reshape(-1),
                        mu.to(device=dev).reshape(-1),
                        md.to(device=dev).reshape(-1),
                        k,
                        meta,
                        comp_dtype,
                    )
                miss_packed = torch.cat([mg, mu, md], dim=1)
                if miss_packed.device != dev:
                    miss_packed = miss_packed.to(device=dev)
                admit_rows = [idx_m for idx_m, adm in enumerate(admit_flags) if adm]
                if admit_rows:
                    t_slots = [self._admit_l1_slot((layer_idx, miss_ids[idx_m]), protected) for idx_m in admit_rows]
                    slot_t = torch.tensor(t_slots, dtype=torch.long, device=dev)
                    row_t = torch.tensor(admit_rows, dtype=torch.long, device=dev)
                    self.arena[:, :tot].index_copy_(0, slot_t, miss_packed.index_select(0, row_t))
                for idx_m, eid in enumerate(miss_ids):
                    if not admit_flags[idx_m]:
                        transient_u8[eid] = miss_packed[idx_m]

            packed = torch.empty((k, tot), dtype=torch.uint8, device=dev)
            for i, eid in enumerate(batch_ids):
                key = (layer_idx, eid)
                if use_l1 and key in self._lru:
                    packed[i].copy_(self.arena[self._lru[key], :tot])
                else:
                    packed[i].copy_(transient_u8[eid])
            return self._dequant_packed(packed, meta, comp_dtype)

    def close(self) -> None:
        self._closed = True
        for hk in self._pregating_hooks:
            try:
                hk.remove()
            except Exception:
                pass
        self._pregating_hooks.clear()
        self._pregating_active = False
        with self._prefetch_lock:
            pool = self._prefetch_pool
            self._prefetch_pool = None
            for fk, f_old in list(self._prefetch_futures.items()):
                if f_old is not None:
                    if not f_old.done():
                        f_old.cancel()
                    self._recycle_future_slot(f_old)
            self._prefetch_futures.clear()
            for _, old_r in list(self._prefetch_ready.items()):
                if isinstance(old_r, tuple) and len(old_r) == 2:
                    self._release_pf_slot(old_r[0], None)
            self._prefetch_ready.clear()
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
        with self._pf_slot_lock:
            self._pf_pool_bufs.clear()
            self._pf_free_slots.clear()
        with self._pf_fd_lock:
            for _fd in self._pf_fds.values():
                try:
                    os.close(_fd)
                except OSError:
                    pass
            self._pf_fds.clear()
        self._staging.close()
        with self._cache_lock:
            self._lru.clear()
            self._l1_eids_by_layer.clear()
            self._host_lru.clear()
            self._host_free_slots.clear()
            self._biases.clear()
            self.arena = None
            self._host_arena = None
            self._h2d_pin = None
            self._d2h_pin = None
            self._h2d_event = None
        self._stage_gpu = None


class GGUFModelSource:
    """Positioned-read GGUF weight source for the unified BF16 ring engine.

    * Dense layer trunk tensors are mapped through extended zero-gguf conversion ops into
      canonical parameter names and shapes for ``StableWeightManager`` / ``GPURingPipeline``.
    * Routed MoE expert tensors (``blk.{i}.ffn_{gate,up,down}_exps.weight`` or per-expert 2D)
      stay excluded from ring slots; ``prepare_model`` strips the meta expert parameters and
      binds an on-demand forward pass that reads and NVRTC-dequantizes only the routed experts'
      byte slices (backed by a single-allocation VRAM hot-expert slot cache).
    * Supports single GGUF files and split ``-00001-of-0000N.gguf`` shards while ignoring
      ``mmproj`` vision projectors. Never calls ``mmap`` and never writes files into ``model_dir``.
    """

    kind = "gguf"

    def __init__(self, model_dir: str | Path):
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
        from transformers.integrations.gguf.dequant import GGML_BLOCK
        from quintessentia_cli.gguf_arch_registry import get_extended_gguf_mapping

        self.model_dir = Path(model_dir).resolve()
        if detect_format(self.model_dir) != "gguf":
            raise UnsupportedModelError(f"{self.model_dir}: not a GGUF model folder")
        self.gguf_paths = find_gguf_files(self.model_dir)
        self.gguf_path = self.gguf_paths[0]
        self.gguf_file = self.gguf_path.name
        self.arch = _validate_gguf_header(self.gguf_path)
        meta, raw_tensors = _read_gguf_shards_cached(self.gguf_paths)
        self.metadata = meta

        cfg_obj = load_runtime_config(self.model_dir)
        text_cfg = cfg_obj.get_text_config() if hasattr(cfg_obj, "get_text_config") else cfg_obj
        cfg_dict = _normalize_decoder_shape_keys(text_cfg.to_dict())
        hf_type = str(cfg_dict.get("model_type") or "")
        expected_layers = int(cfg_dict.get("num_hidden_layers") or 0)

        all_names = tuple(t["name"] for t in raw_tensors)
        mapping = deepcopy(get_extended_gguf_mapping(self.arch, text_cfg, tensor_names=all_names))
        renamings = [e for e in mapping if isinstance(e, WeightRenaming)]
        converters = [e for e in mapping if isinstance(e, WeightConverter)]
        pattern_to_converter = {pat: conv for conv in converters for pat in conv.source_patterns}

        self._tensor_info: dict[str, dict[str, Any]] = {}
        self._canonical_by_gguf: dict[str, str] = {}
        self._converter_by_gguf: dict[str, tuple[Any, str] | None] = {}
        self._post_shapes: dict[str, tuple[int, ...]] = {}
        self._layers: dict[int, dict[str, tuple[str, str]]] = {}
        self._routed_experts: dict[int, dict[str, dict[str, Any]]] = {}
        self._per_expert_gguf: dict[int, dict[int, dict[str, dict[str, Any]]]] = {}
        self._routed_expert_biases: dict[int, dict[str, dict[str, Any]]] = {}
        self._routed_expert_container: dict[int, str] = {}
        self._stored: dict[str, tuple[str, str]] = {}
        self._mtp: dict[str, tuple[str, str]] = {}

        from transformers.integrations.gguf.gguf_conversion_mapping import SubtractOne
        from transformers.core_model_loading import WeightConverter

        _qwen35_zero_centered_norms = hf_type in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
        _nextn_map = {
            "nextn.eh_proj.weight": ("mtp.fc.weight", False),
            "nextn.enorm.weight": ("mtp.pre_fc_norm_embedding.weight", _qwen35_zero_centered_norms),
            "nextn.hnorm.weight": ("mtp.pre_fc_norm_hidden.weight", _qwen35_zero_centered_norms),
            "nextn.shared_head_norm.weight": ("mtp.norm.weight", _qwen35_zero_centered_norms),
        }

        default_shard_str = str(self.gguf_path)
        for t in raw_tensors:
            gguf_name = t["name"]
            if gguf_name.startswith(("v.", "mm.", "audio.", "mtp.")):
                continue
            blk_m = re.match(r"^blk\.(\d+)\.(.+)$", gguf_name)
            is_mtp_blk = False
            if blk_m and expected_layers > 0 and int(blk_m.group(1)) >= expected_layers:
                # Extra MTP/NextN block stored at blk.<expected_layers>.* (e.g. Qwen3.5 / Qwythos blk.32.*).
                # Keep the primary MTP head (mtp_idx == 0) in self._mtp; skip deeper MTP blocks if any.
                if int(blk_m.group(1)) == expected_layers:
                    is_mtp_blk = True
                else:
                    continue

            gt = int(t["ggml_type"])
            if (
                self._raw_torch_dtype(gt) is None
                and gt not in GGML_BLOCK
                and gt not in _EXTRA_GGML_BLOCKS
                and gt != GGML_TYPE_I2_S
            ):
                raise UnsupportedModelError(
                    f"{self.gguf_path}: tensor {gguf_name!r} uses unsupported ggml quantization {t['type_name']} ({gt})"
                )

            shard_str = str(t.get("shard_path") or default_shard_str)
            torch_shape = tuple(int(d) for d in reversed(t["dims"]))
            info = dict(t)
            info["shard_path"] = shard_str
            info["torch_shape"] = torch_shape
            self._tensor_info[gguf_name] = info

            if is_mtp_blk and blk_m is not None:
                blk_idx = int(blk_m.group(1))
                leaf_raw = blk_m.group(2)
                if leaf_raw in _nextn_map:
                    mtp_canon, need_sub1 = _nextn_map[leaf_raw]
                    self._canonical_by_gguf[gguf_name] = mtp_canon
                    if need_sub1:
                        pat = re.escape(leaf_raw)
                        wc = WeightConverter(
                            source_patterns=[pat],
                            target_patterns=[mtp_canon],
                            operations=[SubtractOne()],
                        )
                        self._converter_by_gguf[gguf_name] = (wc, pat)
                    else:
                        self._converter_by_gguf[gguf_name] = None
                    self._post_shapes[gguf_name] = torch_shape
                    self._mtp[mtp_canon] = (shard_str, gguf_name)
                    continue
                # Standard decoder-layer tensor inside the MTP block (e.g. attn_q, ffn_gate, attn_norm...)
                canonical, src_pat = rename_source_key(gguf_name, renamings, converters)
                conv = pattern_to_converter.get(src_pat) if src_pat is not None else None
                self._canonical_by_gguf[gguf_name] = canonical
                self._converter_by_gguf[gguf_name] = (conv, src_pat) if conv is not None else None
                ops = getattr(conv, "operations", ()) if conv is not None else ()
                self._post_shapes[gguf_name] = _apply_shape_ops(torch_shape, ops)
                m_mtp = _LAYER_RE.match(canonical)
                if m_mtp and int(m_mtp.group(1)) == blk_idx:
                    mtp_canon = f"mtp.layers.0.{m_mtp.group(2)}"
                    self._mtp[mtp_canon] = (shard_str, gguf_name)
                elif canonical.startswith("mtp.layers."):
                    self._mtp[canonical] = (shard_str, gguf_name)
                elif canonical.startswith("mtp."):
                    leaf = canonical.removeprefix("mtp.")
                    self._mtp[f"mtp.layers.0.{leaf}"] = (shard_str, gguf_name)
                continue

            eb_m = _GGUF_EXPS_BIAS_RE.match(gguf_name)
            if eb_m:
                b_idx, b_slot = int(eb_m.group(1)), eb_m.group(2)
                self._post_shapes[gguf_name] = torch_shape
                self._routed_expert_biases.setdefault(b_idx, {})[b_slot] = info
                continue

            canonical, src_pat = rename_source_key(gguf_name, renamings, converters)
            conv = pattern_to_converter.get(src_pat) if src_pat is not None else None
            self._canonical_by_gguf[gguf_name] = canonical
            self._converter_by_gguf[gguf_name] = (conv, src_pat) if conv is not None else None

            m = _LAYER_RE.match(canonical)
            if m and not canonical.startswith("mtp."):
                idx = int(m.group(1))
                leaf = m.group(2)
                pm = _GGUF_PACKED_EXPERT_LEAF_RE.match(leaf)
                if pm:
                    exp_path, proj_kind, suffix = pm.groups()
                    self._routed_expert_container[idx] = exp_path
                    if proj_kind == "gate_up_proj":
                        slot = "gate" if "gate_exps" in gguf_name or "gate_projs" in gguf_name else "up"
                    else:
                        slot = _HF_EXPERT_ROLE[proj_kind]
                    if suffix == "bias":
                        self._post_shapes[gguf_name] = torch_shape
                        self._routed_expert_biases.setdefault(idx, {})[slot] = info
                    else:
                        self._routed_experts.setdefault(idx, {})[slot] = info
                    continue
                em2 = _HF_EXPERT_LEAF_RE.match(leaf)
                if em2:
                    exp_path, exp_id_s, proj_name = em2.groups()
                    self._routed_expert_container[idx] = exp_path
                    self._per_expert_gguf.setdefault(idx, {}).setdefault(int(exp_id_s), {})[
                        _HF_EXPERT_ROLE[proj_name]
                    ] = info
                    continue

                ops = getattr(conv, "operations", ()) if conv is not None else ()
                post_sh = _apply_shape_ops(torch_shape, ops)
                self._post_shapes[gguf_name] = post_sh

                # Phi-2 GGUFs store fused attn_qkv.{weight,bias} while HF PhiForCausalLM uses separate q/k/v_proj
                if hf_type == "phi" and leaf in ("self_attn.qkv_proj.weight", "self_attn.qkv_proj.bias"):
                    sfx = "weight" if leaf.endswith(".weight") else "bias"
                    n_h = int(cfg_dict.get("num_attention_heads") or 1)
                    n_kv = int(cfg_dict.get("num_key_value_heads") or n_h)
                    hd = int(cfg_dict.get("hidden_size") or 0) // max(1, n_h)
                    q_rows = n_h * hd
                    kv_rows = n_kv * hd
                    tail = post_sh[1:]
                    for sub_proj, r0, r1 in (
                        ("q_proj", 0, q_rows),
                        ("k_proj", q_rows, q_rows + kv_rows),
                        ("v_proj", q_rows + kv_rows, q_rows + 2 * kv_rows),
                    ):
                        virt = f"{gguf_name}#row_slice:{r0}:{r1}"
                        self._post_shapes[virt] = (r1 - r0, *tail)
                        self._layers.setdefault(idx, {})[f"model.layers.{idx}.self_attn.{sub_proj}.{sfx}"] = (
                            shard_str,
                            virt,
                        )
                    continue

                self._layers.setdefault(idx, {})[f"model.layers.{idx}.{leaf}"] = (shard_str, gguf_name)
                continue

            ops = getattr(conv, "operations", ()) if conv is not None else ()
            self._post_shapes[gguf_name] = _apply_shape_ops(torch_shape, ops)
            self._stored[canonical] = (shard_str, gguf_name)

        # Merge split gate/up shared MLP weights into fused input_linear (e.g. GraniteMoeHybrid)
        for idx, entries in self._layers.items():
            for sfx in ("weight", "bias"):
                gk = f"model.layers.{idx}.shared_mlp._gate_proj.{sfx}"
                uk = f"model.layers.{idx}.shared_mlp._up_proj.{sfx}"
                ik = f"model.layers.{idx}.shared_mlp.input_linear.{sfx}"
                if gk in entries and uk in entries:
                    g_shard, g_name = entries.pop(gk)
                    _, u_name = entries.pop(uk)
                    g_sh = self._post_shapes[g_name]
                    u_sh = self._post_shapes[u_name]
                    virt = f"{g_name}#cat0:{u_name}"
                    self._post_shapes[virt] = (g_sh[0] + u_sh[0], *g_sh[1:])
                    entries[ik] = (g_shard, virt)
                elif uk in entries:
                    entries[ik] = entries.pop(uk)

        for idx, exp_parts in self._routed_experts.items():
            if set(exp_parts) != {"gate", "up", "down"}:
                raise UnsupportedModelError(
                    f"{self.gguf_path}: layer {idx} has incomplete routed expert tensors {sorted(exp_parts)}"
                )
        for idx, by_id in self._per_expert_gguf.items():
            for eid, exp_parts in by_id.items():
                if set(exp_parts) != {"gate", "up", "down"}:
                    raise UnsupportedModelError(
                        f"{self.gguf_path}: layer {idx} expert {eid} has incomplete 2D tensors {sorted(exp_parts)}"
                    )

        self._globals: dict[str, tuple[str, str]] = {}
        consumed_stored: set[str] = set()
        for canonical, aliases in _GLOBAL_ALIASES.items():
            for alias in aliases:
                if alias in self._stored:
                    self._globals[canonical] = self._stored[alias]
                    consumed_stored.add(alias)
                    break
        for canonical, aliases in _OPTIONAL_GLOBAL_ALIASES.items():
            for alias in aliases:
                if alias in self._stored:
                    self._globals[canonical] = self._stored[alias]
                    consumed_stored.add(alias)
                    break
        if "lm_head.weight" not in self._globals and "model.embed_tokens.weight" in self._globals:
            if cfg_dict.get("tie_word_embeddings", True):
                self._globals["lm_head.weight"] = self._globals["model.embed_tokens.weight"]
        for raw_k, entry in self._stored.items():
            if raw_k in consumed_stored or raw_k.startswith(("mtp.", "v.", "mm.", "audio.")):
                continue
            target_k = _EXTRA_GLOBAL_RENAMES.get(raw_k, raw_k)
            if target_k not in self._globals:
                self._globals[target_k] = entry

        missing = [k for k in _GLOBAL_ALIASES if k not in self._globals]
        if missing:
            raise UnsupportedModelError(f"{self.gguf_path}: GGUF misses global tensors {missing}")

        self.num_layers = int(cfg_dict.get("num_hidden_layers") or len(self._layers))
        absent = [i for i in range(self.num_layers) if i not in self._layers]
        if absent:
            raise UnsupportedModelError(f"{self.gguf_path}: GGUF misses decoder layers {absent[:8]}")

        self._io_lock = threading.Lock()
        self._file_handles: dict[str, Any] = {}
        self._preferred_device: Any = None
        self._expert_loader: _GGUFExpertCacheAndLoader | None = None

    # -- file I/O (positioned reads, zero mmap) ----------------------------------------

    def _ensure_file(self, shard_path: str | Path | None = None):
        key = str(shard_path or self.gguf_path)
        f = self._file_handles.get(key)
        if f is None or f.closed:
            f = open(key, "rb", buffering=0)
            self._file_handles[key] = f
        return f

    def _read_into(self, abs_offset: int, buf: bytearray | memoryview, shard_path: str | None = None) -> None:
        view = buf if isinstance(buf, memoryview) else memoryview(buf).cast('B')
        if len(view) == 0:
            return
        target = str(shard_path or self.gguf_path)
        with self._io_lock:
            f = self._ensure_file(target)
            _pread_or_seek_into(f, abs_offset, view, target)

    def release_handle(self) -> None:
        with self._io_lock:
            for f in self._file_handles.values():
                try:
                    f.close()
                except OSError:
                    pass
            self._file_handles.clear()

    def close(self) -> None:
        if self._expert_loader is not None:
            self._expert_loader.close()
            self._expert_loader = None
        self.release_handle()

    # -- model_source contract ---------------------------------------------------------

    def layer_entries(self, layer_idx: int) -> dict[str, tuple[str, str]]:
        return dict(self._layers[int(layer_idx)])

    def globals_entries(self) -> dict[str, tuple[str, str]]:
        return dict(self._globals)

    def mtp_entries(self) -> dict[str, tuple[str, str]]:
        return dict(self._mtp)

    def has_mtp(self) -> bool:
        return "mtp.fc.weight" in self._mtp

    def post_shape(self, gguf_name: str) -> tuple[int, ...]:
        return self._post_shapes[gguf_name]

    def tensor_shape(self, entry: tuple[str, str]) -> tuple[int, ...]:
        _, gguf_name = entry
        return self._post_shapes[gguf_name]

    def expert_cache_stats(self) -> dict[str, Any] | None:
        return self._expert_loader.stats() if self._expert_loader is not None else None

    def layer_identity(self, layer_idx: int) -> dict[str, Any]:
        tensors: dict[str, Any] = {}
        files: dict[str, Any] = {}
        for name, (shard_path, gguf_name) in sorted(self.layer_entries(layer_idx).items()):
            base_name = gguf_name.split("#cat0:", 1)[0].split("#row_slice:", 1)[0]
            info = self._tensor_info[base_name]
            tensors[name] = {
                "shape": list(self._post_shapes[gguf_name]),
                "ggml_type": int(info["ggml_type"]),
                "file": os.path.basename(shard_path),
                "offset": int(info["abs_offset"]),
                "nbytes": int(info["nbytes"]),
            }
            if shard_path not in files:
                st = os.stat(shard_path)
                files[shard_path] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        payload = {
            "files": {os.path.basename(k): v for k, v in sorted(files.items())},
            "tensors": tensors,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return {"sha256": digest, "tensors": {k: {"shape": v["shape"]} for k, v in tensors.items()}}

    def open_layer(self, layer_idx: int, dtype: Any = None) -> _GGUFLayerView:
        import torch

        return _GGUFLayerView(self, layer_idx, dtype=dtype or torch.bfloat16)

    def open_globals(self, dtype: Any = None) -> _GGUFGlobalsMap:
        import torch

        return _GGUFGlobalsMap(self, dtype=dtype or torch.bfloat16)

    # -- tensor unpacking & conversion -------------------------------------------------

    @staticmethod
    def _raw_torch_dtype(ggml_type: int):
        import torch

        return {
            GGML_TYPE_F32: torch.float32,
            GGML_TYPE_F16: torch.float16,
            GGML_TYPE_BF16: torch.bfloat16,
            GGML_TYPE_F64: torch.float64,
            GGML_TYPE_I8: torch.int8,
            GGML_TYPE_I16: torch.int16,
            GGML_TYPE_I32: torch.int32,
            GGML_TYPE_I64: torch.int64,
        }.get(ggml_type)

    def _decode_u8_tensor(self, u8: Any, ggml_type: int, shape: tuple[int, ...], dtype: Any):
        raw_dt = self._raw_torch_dtype(ggml_type)
        if raw_dt is not None:
            return u8.view(raw_dt).reshape(shape).to(dtype=dtype)
        return dequantize_gguf_tensor(u8, ggml_type, dtype=dtype).reshape(shape)

    def _decode_bytes(
        self,
        buf: bytearray,
        ggml_type: int,
        shape: tuple[int, ...],
        dtype: Any,
        device: Any = None,
    ):
        import torch

        raw_dt = self._raw_torch_dtype(ggml_type)
        target_dev = torch.device(device) if device is not None else torch.device("cpu")
        if raw_dt is not None:
            t = torch.frombuffer(buf, dtype=raw_dt) if buf else pooled_empty(0, dtype=raw_dt)
            return t.reshape(shape).to(device=target_dev, dtype=dtype)
        u8 = torch.frombuffer(buf, dtype=torch.uint8) if buf else pooled_empty(0, dtype=torch.uint8)
        if target_dev.type == "cuda":
            u8 = u8.to(device=target_dev)
        return dequantize_gguf_tensor(u8, ggml_type, dtype=dtype).reshape(shape)

    def read_converted_tensor(self, gguf_name: str, dtype: Any = None, device: Any = None):
        import torch
        from transformers.integrations.gguf.gguf_conversion_mapping import LogNegate, SubtractOne

        if "#cat0:" in gguf_name:
            parts = gguf_name.split("#cat0:")
            return torch.cat(
                [self.read_converted_tensor(p, dtype=dtype, device=device) for p in parts], dim=0
            ).contiguous()

        row_slice: tuple[int, int] | None = None
        if "#row_slice:" in gguf_name:
            gguf_name, bounds = gguf_name.split("#row_slice:", 1)
            r0_s, r1_s = bounds.split(":", 1)
            row_slice = (int(r0_s), int(r1_s))

        target_dtype = dtype or torch.bfloat16
        info = self._tensor_info[gguf_name]
        conv_entry = self._converter_by_gguf.get(gguf_name)
        ops = getattr(conv_entry[0], "operations", ()) if conv_entry is not None else ()
        needs_fp32 = any(isinstance(op, (SubtractOne, LogNegate)) for op in ops)
        work_dtype = torch.float32 if needs_fp32 else target_dtype

        buf = pooled_bytes(int(info["nbytes"]))
        self._read_into(int(info["abs_offset"]), buf, shard_path=info.get("shard_path"))
        tensor = self._decode_bytes(buf, int(info["ggml_type"]), info["torch_shape"], dtype=work_dtype, device=device)
        del buf

        if conv_entry is not None:
            conv, src_pat = conv_entry
            canonical = self._canonical_by_gguf[gguf_name]
            cur = {src_pat: tensor}
            for op in conv.operations:
                cur = op.convert(
                    cur,
                    source_patterns=conv.source_patterns,
                    target_patterns=conv.target_patterns,
                    full_layer_name=canonical,
                )
            tensor = next(iter(cur.values()))

        if row_slice is not None:
            tensor = tensor[row_slice[0] : row_slice[1]]

        if tensor.dtype != target_dtype:
            tensor = tensor.to(dtype=target_dtype)
        if device is not None and tensor.device != torch.device(device):
            tensor = tensor.to(device=device)
        return tensor.contiguous()

    def _row_byte_stride(self, info: dict[str, Any]) -> int:
        from transformers.integrations.gguf.dequant import GGML_BLOCK, row_bytes

        shape = info["torch_shape"]
        if len(shape) != 2:
            raise ValueError(f"Row slicing requires a 2D tensor, got {shape}")
        gt = int(info["ggml_type"])
        raw_dt = self._raw_torch_dtype(gt)
        if raw_dt is not None:
            return int(shape[1]) * raw_dt.itemsize
        if gt in GGML_BLOCK:
            return row_bytes(gt, int(shape[1]))
        if gt in _EXTRA_GGML_BLOCKS:
            _, block_elems, block_bytes = _EXTRA_GGML_BLOCKS[gt]
            return (int(shape[1]) // block_elems) * block_bytes
        if gt == GGML_TYPE_I2_S:
            return int(shape[1]) // 4
        raise UnsupportedModelError(f"Unsupported row-slice ggml type {gt}")

    def read_matrix_row_range(self, gguf_name: str, r0: int, r1: int, dtype: Any = None):
        import torch

        target_dtype = dtype or torch.bfloat16
        info = self._tensor_info[gguf_name]
        rows, cols = info["torch_shape"]
        r0 = max(0, min(int(r0), rows))
        r1 = max(r0, min(int(r1), rows))
        count = r1 - r0
        dev = self._preferred_device or torch.device("cpu")
        if count == 0:
            return torch.empty((0, cols), dtype=target_dtype, device=dev)
        stride = self._row_byte_stride(info)
        gt = int(info["ggml_type"])
        if gt == GGML_TYPE_I2_S:
            buf = pooled_bytes(count * stride + 32)
            row_buf = memoryview(buf).cast('B')[: count * stride]
            self._read_into(int(info["abs_offset"]) + r0 * stride, row_buf, shard_path=info.get("shard_path"))
            trailer = memoryview(buf).cast('B')[count * stride :]
            self._read_into(
                int(info["abs_offset"]) + int(info["nbytes"]) - 32, trailer, shard_path=info.get("shard_path")
            )
            return self._decode_bytes(buf, gt, (count, cols), dtype=target_dtype, device=dev)
        buf = pooled_bytes(count * stride)
        self._read_into(int(info["abs_offset"]) + r0 * stride, buf, shard_path=info.get("shard_path"))
        return self._decode_bytes(buf, gt, (count, cols), dtype=target_dtype, device=dev)

    def lookup_matrix_rows(self, gguf_name: str, indices: Any, dtype: Any = None):
        import torch

        target_dtype = dtype or torch.bfloat16
        info = self._tensor_info[gguf_name]
        _, cols = info["torch_shape"]
        flat_cpu = indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if flat_cpu.numel() == 0:
            return pooled_empty((*indices.shape, cols), dtype=target_dtype)

        uniq_ids, inverse = torch.unique(flat_cpu, sorted=True, return_inverse=True)
        uniq_list = uniq_ids.tolist()
        stride = self._row_byte_stride(info)
        base = int(info["abs_offset"])
        shard = info.get("shard_path")
        buf = pooled_bytes(len(uniq_list) * stride)
        view = memoryview(buf).cast('B')

        # Coalesce contiguous token IDs into single positioned reads.
        pos = 0
        n = len(uniq_list)
        while pos < n:
            end = pos + 1
            while end < n and uniq_list[end] == uniq_list[end - 1] + 1:
                end += 1
            run_len = end - pos
            self._read_into(
                base + int(uniq_list[pos]) * stride,
                view[pos * stride : (pos + run_len) * stride],
                shard_path=shard,
            )
            pos = end

        dev = self._preferred_device or torch.device("cpu")
        uniq_rows = self._decode_bytes(buf, int(info["ggml_type"]), (n, cols), dtype=target_dtype, device=dev)
        gathered = uniq_rows.index_select(0, inverse.to(device=uniq_rows.device))
        return gathered.reshape(*indices.shape, cols)

    # -- on-demand sliced routed MoE experts -------------------------------------------

    def _read_expert_batch(self, info: dict[str, Any], expert_ids: list[int], dtype: Any, device: Any):
        num_experts, d1, d2 = info["torch_shape"]
        exp_bytes = int(info["nbytes"]) // int(num_experts)
        base = int(info["abs_offset"])
        shard = info.get("shard_path")
        k = len(expert_ids)
        buf = pooled_bytes(k * exp_bytes)
        view = memoryview(buf).cast('B')

        pos = 0
        while pos < k:
            end = pos + 1
            while end < k and expert_ids[end] == expert_ids[end - 1] + 1:
                end += 1
            run_len = end - pos
            self._read_into(
                base + int(expert_ids[pos]) * exp_bytes,
                view[pos * exp_bytes : (pos + run_len) * exp_bytes],
                shard_path=shard,
            )
            pos = end

        return self._decode_bytes(buf, int(info["ggml_type"]), (k, d1, d2), dtype=dtype, device=device)

    def prepare_model(self, model: Any, device: Any = None, dtype: Any = None, expert_cache_bytes: int = 0, quant_bits: int = 0) -> None:
        """Strips meta routed-expert parameters and binds sliced GGUF expert execution."""
        import torch

        if device is not None:
            self._preferred_device = torch.device(device)
        if not self._routed_experts and not self._per_expert_gguf:
            return

        layers = resolve_decoder_layers(model)
        if layers is None:
            raise UnsupportedModelError(f"{type(model).__name__} has no decoder layer stack for GGUF MoE preparation")

        if self._expert_loader is not None:
            self._expert_loader.close()
        loader = _GGUFExpertCacheAndLoader(
            self.gguf_path,
            self._routed_experts,
            self._per_expert_gguf,
            self._routed_expert_biases,
            source=self,
            device=device,
            dtype=dtype,
            budget_bytes=0 if quant_bits else int(expert_cache_bytes),
        )
        if quant_bits:
            from src.quantized_experts import QuantizedExpertCache
            loader = QuantizedExpertCache(loader, quant_bits, int(expert_cache_bytes))
        self._expert_loader = loader

        moe_layers = sorted(set(self._routed_experts) | set(self._per_expert_gguf))
        for layer_idx in moe_layers:
            exp_path = self._routed_expert_container.get(layer_idx, "mlp.experts")
            try:
                experts_mod = layers[layer_idx].get_submodule(exp_path)
            except AttributeError as exc:
                raise UnsupportedModelError(
                    f"Layer {layer_idx} has no {exp_path} module for GGUF routed experts"
                ) from exc

            # Remove meta parameters so neither _load_resident_layer nor ring hooks expect them in slots.
            for pname in (
                "gate_up_proj", "up_proj", "down_proj", "gate_up_proj_bias", "down_proj_bias",
                "gate_up_proj_blocks", "gate_up_proj_scales", "down_proj_blocks", "down_proj_scales",
            ):
                experts_mod._parameters.pop(pname, None)
                experts_mod._buffers.pop(pname, None)
            for child in experts_mod.modules():
                if child is not experts_mod:
                    child._parameters.clear()

            num_exp_layer = int(loader._layer_meta[layer_idx]["num_experts"])
            has_bias = layer_idx in loader._biases
            if quant_bits:
                loader.configure_layer(layer_idx, experts_mod, has_bias)

            def _sliced_experts_forward(
                self_exp,
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor | None = None,
                top_k_weights: torch.Tensor | None = None,
                *,
                router_indices: torch.Tensor | None = None,
                routing_weights: torch.Tensor | None = None,
                _layer_idx=layer_idx,
                _num_exp=num_exp_layer,
                _has_bias=has_bias,
            ) -> torch.Tensor:
                idx_t = router_indices if top_k_index is None else top_k_index
                w_t = routing_weights if top_k_weights is None else top_k_weights
                n_e = int(getattr(self_exp, "num_experts", _num_exp))
                fused_fn = (
                    (
                        lambda s_e, x_v, e_ids, w_v: loader.forward_fused_mxfp4_t1(
                            _layer_idx,
                            s_e,
                            x_v,
                            e_ids,
                            w_v,
                            loader.lookup_biases(_layer_idx, e_ids, x_v.device, x_v.dtype) if _has_bias else None,
                        )
                    )
                    if (not quant_bits and hasattr(loader, "forward_fused_mxfp4_t1"))
                    else None
                )
                gpu_l1_fn = (
                    (
                        lambda s_e, x_v, idx_g, w_g: loader.try_forward_fused_mxfp4_t1_all_l1_gpu(
                            _layer_idx, s_e, x_v, idx_g, w_g, _has_bias
                        )
                    )
                    if (not quant_bits and hasattr(loader, "try_forward_fused_mxfp4_t1_all_l1_gpu"))
                    else None
                )
                exp_b = int(getattr(loader, "max_expert_bytes", 0) or 0)
                pf_bs = (
                    max(_MAX_EXPERT_DEQUANT_BATCH, min(32, (64 * 1024 * 1024) // max(1, exp_b)))
                    if exp_b > 0
                    else _MAX_EXPERT_DEQUANT_BATCH
                )
                return _fast_moe_dispatch(
                    self_exp,
                    hidden_states,
                    idx_t,
                    w_t,
                    n_e,
                    lambda ids, dev, dt, evict: loader.load_batch(_layer_idx, ids, dev, dt, evict),
                    packed_loader=loader if quant_bits else None,
                    layer_idx=_layer_idx,
                    bias_lookup_fn=(
                        (lambda ids, dev, dt: loader.lookup_biases(_layer_idx, ids, dev, dt)) if _has_bias else None
                    ),
                    fused_mxfp4_fn=fused_fn,
                    gpu_l1_fast_fn=gpu_l1_fn,
                    prefill_observer=(
                        (lambda cnts: loader.observe_prefill_counts(_layer_idx, cnts))
                        if hasattr(loader, "observe_prefill_counts")
                        else None
                    ),
                    prefill_batch_size=pf_bs,
                )

            experts_mod.forward = types.MethodType(_sliced_experts_forward, experts_mod)

        if not quant_bits and hasattr(loader, "attach_pregating_layers"):
            loader.attach_pregating_layers(layers)


def open_model_source(model_dir: str | Path):
    """Returns ``HFShardedSource`` or ``GGUFModelSource``; ``None`` for Quintessentia containers."""
    fmt = detect_format(model_dir)
    if fmt == "hf":
        quant = raw_text_config_dict(model_dir).get("quantization_config") or {}
        if quant.get("quant_method") in {"fp8", "awq", "gptq"} or (
            quant.get("quant_method") == "bitsandbytes"
            and (quant.get("load_in_8bit") or quant.get("_load_in_8bit"))
        ):
            from quintessentia_cli.hf_quantized_source import HFQuantizedSource
            return HFQuantizedSource(model_dir)
        return HFShardedSource(model_dir)
    if fmt == "gguf":
        return GGUFModelSource(model_dir)
    if fmt == "quintessentia":
        return None
    raise UnsupportedModelError(f"{model_dir}: unrecognised model folder")
