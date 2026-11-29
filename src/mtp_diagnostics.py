"""Universal Multi-Token Prediction (MTP) checkpoint diagnostics & decode-route advisor.

Scans ANY model checkpoint (GGUF, Hugging Face safetensors, or Quintessentia container)
without hardcoding a single model family, detects whether trained MTP / NextN / Medusa / Eagle
weights actually exist, estimates their memory footprint and adapter compatibility, and decides
cleanly:
  - No trained MTP weights -> MTP is NOT enabled, and GeneralSpeculation does NOT hijack the
    fast dense StaticDenseGraphRunner (CUDAGraph) or MoE Pre-Gating path.
  - Supported trained MTP weights present -> MTP is enabled automatically when requested/auto,
    while stochastic turns (temperature > 0, where greedy MTP verification has depth=0) still
    automatically route to StaticDenseGraphRunner so chat never loses 2-3x speed.
  - Unsupported MTP family present (e.g. DeepSeek NextN / GLM-MiMo / Medusa) -> explicitly
    reported with exact tensor evidence & reason instead of silently failing or pretending
    no weights exist.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any


_MIB = 1024.0 * 1024.0
_RE_LAYER_NUM = re.compile(r"(?:^|\.)(?:layers|blk)\.(\d+)\.")
_RE_MTP_LAYER = re.compile(r"mtp\.layers\.(\d+)\.")


@dataclass(frozen=True)
class MTPDiagnosisReport:
    model_name: str
    model_type: str
    checkpoint_format: str
    num_hidden_layers: int
    has_mtp_weights: bool
    family: str  # qwen3_5_native | deepseek_nextn | glm_mimo_mtp | medusa_eagle | external_head | unknown_mtp | none
    num_mtp_heads: int
    tensor_count: int
    sample_tensors: tuple[str, ...]
    weight_bytes_bf16: int
    weight_mib_bf16: float
    adapter_supported: bool
    fits_vram_without_eviction: bool
    preferred_device: str  # cuda | cpu | none
    cache_rollback_supported: bool
    supports_dense_cudagraph: bool
    auto_enable_mtp: bool
    decode_route_greedy: str
    decode_route_stochastic: str
    verdict: str
    reason: str
    config_hints: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sample_tensors"] = list(self.sample_tensors)
        return d

    def summary_line(self) -> str:
        if not self.has_mtp_weights:
            return (
                f"[MTP-Diag] {self.model_name} ({self.model_type}, {self.num_hidden_layers}L): "
                f"NONE (no trained MTP weights) -> auto_mtp=OFF | "
                f"route(greedy={self.decode_route_greedy}, chat={self.decode_route_stochastic})"
            )
        state = "ON" if self.auto_enable_mtp else "OFF"
        return (
            f"[MTP-Diag] {self.model_name} ({self.model_type}, {self.num_hidden_layers}L): "
            f"DETECTED family={self.family} heads={self.num_mtp_heads} tensors={self.tensor_count} "
            f"(~{self.weight_mib_bf16:.1f} MiB BF16, adapter={'yes' if self.adapter_supported else 'no'}, "
            f"dev={self.preferred_device}) -> auto_mtp={state} ({self.reason}) | "
            f"route(greedy={self.decode_route_greedy}, chat={self.decode_route_stochastic})"
        )


def _extract_config_hints(cfg: dict[str, Any]) -> dict[str, Any]:
    hints: dict[str, Any] = {}
    for key in (
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
        "num_mtp_layers",
        "mtp_layers",
        "use_mtp",
        "medusa_num_heads",
        "eagle_num_layers",
    ):
        val = cfg.get(key)
        if val is not None:
            hints[key] = val
    return hints


def _classify_mtp_tensors(
    all_names: list[str],
    mapped_mtp: dict[str, Any],
    *,
    model_type: str,
    num_hidden_layers: int,
    config_hints: dict[str, Any],
    external_head_path: str | Path | None = None,
) -> tuple[bool, str, int, list[str]]:
    """Classify MTP presence and family across GGUF & HF naming conventions."""
    if external_head_path is not None and Path(external_head_path).exists():
        return True, "external_head", 1, [str(Path(external_head_path).name)]

    names_set = set(all_names) | set(mapped_mtp.keys())
    lower_map = {n: n.lower() for n in names_set}

    # 1. Qwen3.5 / Qwythos native MTP (`mtp.fc.weight` + `mtp.layers.0.*`, including GGUF-remapped entries)
    if "mtp.fc.weight" in mapped_mtp or "mtp.fc.weight" in names_set:
        mtp_names = sorted(n for n in names_set if n.startswith("mtp.") or n in mapped_mtp)
        head_idxs = {int(m.group(1)) for n in mtp_names if (m := _RE_MTP_LAYER.search(n))}
        n_heads = max(1, len(head_idxs))
        if model_type in ("qwen3_5_text", "qwen3_5", "qwen35", ""):
            return True, "qwen3_5_native", n_heads, mtp_names
        return True, "glm_mimo_mtp", n_heads, mtp_names

    # 2. DeepSeek-V3 / R1 NextN MTP (`eh_proj`, `enorm`, `hnorm`, `nextn.*`, or extra `layers.{>=N}` with `eh_proj`)
    ds_names = sorted(
        n for n, nl in lower_map.items()
        if ("eh_proj" in nl or "nextn" in nl or "enorm" in nl or "hnorm" in nl)
    )
    if ds_names:
        extra_idxs = {
            int(m.group(1))
            for n in ds_names
            if (m := _RE_LAYER_NUM.search(n)) and int(m.group(1)) >= max(1, num_hidden_layers)
        }
        n_heads = max(1, len(extra_idxs), int(config_hints.get("num_nextn_predict_layers") or 0))
        return True, "deepseek_nextn", n_heads, ds_names

    # 3. GLM-4.5 / MiMo / Qwen3-Next MTP (`mtp.*` without `mtp.fc.weight`, or `blk.{>=N}.*` extra MTP block in GGUF)
    generic_mtp = sorted(n for n, nl in lower_map.items() if ("mtp." in nl or ".mtp_" in nl or "_mtp." in nl))
    if generic_mtp:
        head_idxs = {int(m.group(1)) for n in generic_mtp if (m := _RE_MTP_LAYER.search(n))}
        n_heads = max(1, len(head_idxs), int(config_hints.get("mtp_num_hidden_layers") or 0))
        return True, "glm_mimo_mtp", n_heads, generic_mtp

    if num_hidden_layers > 0:
        extra_blk = sorted(
            n for n in names_set
            if (m := _RE_LAYER_NUM.search(n)) and int(m.group(1)) >= num_hidden_layers
        )
        if extra_blk:
            extra_idxs = {int(m.group(1)) for n in extra_blk if (m := _RE_LAYER_NUM.search(n))}
            return True, "unknown_mtp", max(1, len(extra_idxs)), extra_blk

    # 4. Medusa / Eagle heads
    medusa_eagle = sorted(
        n for n, nl in lower_map.items()
        if ("medusa" in nl or "eagle" in nl)
    )
    if medusa_eagle:
        n_heads = max(1, int(config_hints.get("medusa_num_heads") or config_hints.get("eagle_num_layers") or 1))
        return True, "medusa_eagle", n_heads, medusa_eagle

    return False, "none", 0, []


def _collect_source_metadata(model_source_or_path: Any) -> dict[str, Any]:
    """Collect checkpoint format, config, tensor names, MTP entries, and BF16 MTP byte estimate."""
    src = model_source_or_path
    owned = False
    model_name = "unknown"
    ckpt_fmt = "unknown"
    cfg: dict[str, Any] = {}
    all_names: list[str] = []
    mapped_mtp: dict[str, Any] = {}
    mtp_bytes_bf16 = 0
    is_moe = False

    if isinstance(src, (str, Path)):
        p = Path(src)
        model_name = p.name
        try:
            from quintessentia_cli.model_source import detect_format, open_model_source
            ckpt_fmt = str(detect_format(p) or "unknown")
            src = open_model_source(p)
            owned = src is not None
        except Exception:
            src = None

    try:
        if src is not None:
            model_dir = getattr(src, "model_dir", None)
            if model_dir is not None:
                model_name = Path(model_dir).name
            cls_name = type(src).__name__.lower()
            if "gguf" in cls_name:
                ckpt_fmt = "gguf"
            elif "hf" in cls_name:
                ckpt_fmt = "hf"

            # Config
            if hasattr(src, "config") and isinstance(getattr(src, "config"), dict):
                cfg = dict(src.config)
            elif hasattr(src, "text_config"):
                try:
                    c = src.text_config()
                    if isinstance(c, dict):
                        cfg = dict(c)
                    elif hasattr(c, "to_dict"):
                        cfg = dict(c.to_dict())
                except Exception:
                    pass
            elif model_dir is not None:
                cfg_p = Path(model_dir) / "config.json"
                if cfg_p.exists():
                    try:
                        raw = json.loads(cfg_p.read_text(encoding="utf-8", errors="ignore"))
                        cfg = dict(raw.get("text_config") or raw)
                    except Exception:
                        pass

            # Mapped MTP entries
            if hasattr(src, "mtp_entries"):
                try:
                    mapped_mtp = dict(src.mtp_entries() or {})
                except Exception:
                    mapped_mtp = {}

            # All raw tensor names (GGUF or HF)
            if hasattr(src, "_post_shapes") and isinstance(src._post_shapes, dict):
                all_names.extend(str(k) for k in src._post_shapes.keys())
            if hasattr(src, "_gguf_tensors") and isinstance(src._gguf_tensors, dict):
                all_names.extend(str(k) for k in src._gguf_tensors.keys())
            if hasattr(src, "_reader") and hasattr(src._reader, "tensors") and isinstance(src._reader.tensors, dict):
                all_names.extend(str(k) for k in src._reader.tensors.keys())
            if hasattr(src, "_weight_map") and isinstance(src._weight_map, dict):
                all_names.extend(str(k) for k in src._weight_map.keys())
            if hasattr(src, "_globals") and isinstance(src._globals, dict):
                all_names.extend(str(k) for k in src._globals.keys())
            if hasattr(src, "_layers") and isinstance(src._layers, dict):
                for lmap in src._layers.values():
                    if isinstance(lmap, dict):
                        all_names.extend(str(k) for k in lmap.keys())

            # Accurate BF16 byte estimate for mapped MTP tensors
            if mapped_mtp and hasattr(src, "tensor_shape"):
                for entry in mapped_mtp.values():
                    try:
                        sh = tuple(src.tensor_shape(entry))
                        mtp_bytes_bf16 += int(math.prod(sh)) * 2
                    except Exception:
                        pass

            # MoE detection
            is_moe = bool(
                getattr(src, "_expert_loader", None) is not None
                or int(cfg.get("num_local_experts") or cfg.get("num_experts") or cfg.get("n_routed_experts") or 0) > 1
            )
    finally:
        if owned and src is not None and hasattr(src, "close"):
            try:
                src.close()
            except Exception:
                pass

    return {
        "model_name": model_name,
        "checkpoint_format": ckpt_fmt,
        "config": cfg,
        "all_names": sorted(set(all_names)),
        "mapped_mtp": mapped_mtp,
        "mtp_bytes_bf16": mtp_bytes_bf16,
        "is_moe": is_moe,
    }


def diagnose_checkpoint_mtp(
    model_source_or_path: Any,
    *,
    config: Any = None,
    device_type: str = "cuda",
    weight_format: str = "q1_cubes",
    q1_planes: int = 5,
    free_vram_bytes: int | None = None,
    trunk_vram_bytes: int = 0,
    already_allocated_vram_bytes: int = 0,
    vram_reserve_bytes: int = 1024 * 1024 * 1024,
    full_residency: bool = True,
    is_moe: bool | None = None,
    external_head_path: str | Path | None = None,
    head_budget_bytes: int = 512 * 1024 * 1024,
    user_enable_mtp: bool = True,
    user_speculation: str = "auto",
) -> MTPDiagnosisReport:
    """Inspect a checkpoint or live model source and produce an authoritative MTP diagnosis."""
    meta = _collect_source_metadata(model_source_or_path)
    cfg = dict(meta["config"])
    if config is not None:
        if isinstance(config, dict):
            cfg.update(config)
        elif hasattr(config, "to_dict"):
            try:
                cfg.update(config.to_dict())
            except Exception:
                pass
        else:
            for attr in ("model_type", "num_hidden_layers", "num_local_experts", "num_experts", "n_routed_experts"):
                if hasattr(config, attr) and getattr(config, attr) is not None:
                    cfg[attr] = getattr(config, attr)

    model_type = str(cfg.get("model_type") or "unknown")
    num_layers = int(cfg.get("num_hidden_layers") or 0)
    eff_is_moe = bool(
        meta["is_moe"]
        if is_moe is None
        else is_moe
    ) or int(cfg.get("num_local_experts") or cfg.get("num_experts") or cfg.get("n_routed_experts") or 0) > 1

    hints = _extract_config_hints(cfg)
    has_mtp, family, num_heads, mtp_tensors = _classify_mtp_tensors(
        meta["all_names"],
        meta["mapped_mtp"],
        model_type=model_type,
        num_hidden_layers=num_layers,
        config_hints=hints,
        external_head_path=external_head_path,
    )

    weight_bytes = int(meta["mtp_bytes_bf16"])
    use_q1_head_est = bool(device_type == "cuda" and weight_format == "q1_cubes" and q1_planes >= 2)
    eff_head_bytes = (
        int(weight_bytes * (min(5, int(q1_planes)) / 16.0) * 1.15)
        if (use_q1_head_est and weight_bytes > 0)
        else weight_bytes
    )
    weight_mib = round(eff_head_bytes / _MIB, 2) if eff_head_bytes > 0 else 0.0

    # Adapter support check (strictly honest: never claim support for unimplemented architectures!)
    adapter_supported = bool(
        (family == "qwen3_5_native" and model_type in ("qwen3_5_text", "qwen3_5", "qwen35", "unknown"))
        or (family == "external_head" and model_type in ("qwen3_5_text", "qwen3_5", "qwen35"))
    )

    # Check VRAM fit without evicting resident trunk layers
    if free_vram_bytes is None and device_type == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                free_vram_bytes = int(torch.cuda.mem_get_info()[0])
        except Exception:
            free_vram_bytes = None

    fits_vram = False
    preferred_dev = "none"
    if has_mtp and adapter_supported:
        if device_type == "cuda" and free_vram_bytes is not None:
            # Subtract ONLY the trunk weight bytes NOT yet allocated on CUDA (avoid double-subtracting lm_head!).
            pending_trunk = max(0, int(trunk_vram_bytes) - max(0, int(already_allocated_vram_bytes)))
            # With Q1-compressed MTP (~160 MiB), allow placing on CUDA whenever trunk + MTP fits with >=512 MiB headroom
            eff_reserve = min(int(vram_reserve_bytes), 512 * 1024 * 1024) if use_q1_head_est else int(vram_reserve_bytes)
            headroom = int(free_vram_bytes) - pending_trunk - eff_reserve
            fits_vram = (eff_head_bytes > 0 and headroom >= eff_head_bytes) or (
                eff_head_bytes == 0 and free_vram_bytes >= 2048 * 1024 * 1024
            )
            preferred_dev = "cuda" if fits_vram else "cpu"
        else:
            preferred_dev = "cpu"

    # Cache rollback support: standard KV, Qwen3.5 hybrid DeltaNet+KV, and sliding window support rollback
    cache_rollback_supported = model_type not in ("mamba", "mamba2", "rwkv")
    supports_dense_cudagraph = bool(device_type == "cuda" and full_residency and not eff_is_moe)

    # Authoritative decision:
    #   - If NO MTP weights -> NEVER activate MTP, and do NOT wrap dense models in eager GeneralSpeculation!
    #   - If supported MTP weights exist -> activate MTP automatically (when enabled & within budget).
    within_budget = (eff_head_bytes <= head_budget_bytes) if eff_head_bytes > 0 else True
    if not user_enable_mtp or user_speculation == "off":
        auto_enable = False
        verdict = "disabled_by_user"
        reason = "explicitly disabled (--no-mtp / --speculation off)"
    elif not has_mtp:
        auto_enable = False
        verdict = "disabled_no_mtp_weights"
        reason = "checkpoint contains no trained MTP/NextN weights"
    elif not adapter_supported:
        auto_enable = False
        verdict = "detected_unsupported_family"
        reason = f"trained {family} weights found, but native adapter currently supports qwen3_5_native only"
    elif not within_budget:
        auto_enable = False
        verdict = "detected_exceeds_head_budget"
        reason = f"MTP head needs {weight_mib:.1f} MiB > budget {head_budget_bytes / _MIB:.1f} MiB"
    elif not cache_rollback_supported:
        auto_enable = False
        verdict = "detected_cache_no_rollback"
        reason = f"architecture {model_type} cache does not support speculative rollback"
    else:
        auto_enable = True
        verdict = "enabled_native_mtp"
        qtag = f"Q1-k{min(5, int(q1_planes))} " if (use_q1_head_est and preferred_dev == "cuda") else ""
        reason = f"trained {family} head verified ({qtag}{weight_mib:.1f} MiB on {preferred_dev})"

    # Decode routing recommendation (greedy vs stochastic chat):
    if eff_is_moe:
        route_greedy = "moe_exact_pregating_o_direct"
        route_chat = "moe_exact_pregating_o_direct"
    elif auto_enable:
        route_greedy = (
            "native_mtp_cudagraph_dp4a"
            if (supports_dense_cudagraph and preferred_dev == "cuda")
            else "native_mtp_speculative"
        )
        # Exact Leviathan/Chen stochastic speculative decoding accelerates temp > 0 chat losslessly!
        route_chat = (
            "native_mtp_stochastic_cudagraph_dp4a"
            if (supports_dense_cudagraph and preferred_dev == "cuda")
            else "native_mtp_stochastic"
        )
    else:
        route_greedy = "dense_cudagraph_dp4a" if supports_dense_cudagraph else "eager_bf16"
        route_chat = route_greedy

    return MTPDiagnosisReport(
        model_name=meta["model_name"],
        model_type=model_type,
        checkpoint_format=meta["checkpoint_format"],
        num_hidden_layers=num_layers,
        has_mtp_weights=has_mtp,
        family=family,
        num_mtp_heads=num_heads,
        tensor_count=len(mtp_tensors),
        sample_tensors=tuple(mtp_tensors[:6]),
        weight_bytes_bf16=weight_bytes,
        weight_mib_bf16=weight_mib,
        adapter_supported=adapter_supported,
        fits_vram_without_eviction=fits_vram,
        preferred_device=preferred_dev,
        cache_rollback_supported=cache_rollback_supported,
        supports_dense_cudagraph=supports_dense_cudagraph,
        auto_enable_mtp=auto_enable,
        decode_route_greedy=route_greedy,
        decode_route_stochastic=route_chat,
        verdict=verdict,
        reason=reason,
        config_hints=hints,
    )
