"""Tests for 8192-limit fix, self-cleaning TempDiskKVL3Store, INT8 Disk-L3 spill, and session parking."""
from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


class _TestLocker:
    name = "test_only_unpinned"
    cuda_registered = False

    def lock(self, address, size):
        return None

    def unlock(self, address, size):
        return None

    def synchronize(self):
        return None

    def close(self):
        return None


@pytest.mark.parametrize("host_mib", [6144, 768])
def test_compute_runtime_limits_no_longer_collapses_to_8192_on_tight_vram_calibration(monkeypatch, host_mib):
    """Reproduces Anton's live 8192 bug: 1146.2 MiB free VRAM + 731 MiB chunk_ws on Qwen3.5-9B."""
    from quintessentia_cli import runtime_config, kv_disk_l3, host_memory_pool
    from quintessentia_cli.runtime_config import compute_runtime_limits

    GiB = 1024 ** 3
    MiB = 1024 ** 2
    # Fix the whole hardware scenario. Free RAM on the pytest host is not a
    # property of the emulated 8 GiB GPU, and disk needs a live staging slot.
    monkeypatch.setenv("QUINTESSENTIA_KV_OFFLOAD", "auto")
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_L3", "auto")
    monkeypatch.setattr(runtime_config, "_available_host_ram_bytes", lambda: host_mib * MiB)
    monkeypatch.setattr(kv_disk_l3, "available_kv_disk_bytes", lambda: 8 * GiB)
    monkeypatch.setattr(kv_disk_l3, "kv_quant_mode", lambda: "int8")
    monkeypatch.setattr(host_memory_pool, "active_pool", lambda: None)
    qwen35_cfg = {
        "model_type": "qwen3_5_text",
        "max_position_embeddings": 262144,
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
        "linear_num_value_heads": 32,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
    }
    eng = SimpleNamespace(
        config=qwen35_cfg,
        device=SimpleNamespace(type="cuda"),
        vram_mode="normal",
        prefill_chunk_tokens=512,
        kv_offload_enabled=True,
        plan=SimpleNamespace(
            total_bytes=8 * GiB,
            free_bytes=int(6.83 * GiB),
            weights_bytes=int(5.4 * GiB),
            max_context_tokens=8192,
        ),
        _idle_free_vram_bytes=int(1146.2 * MiB),
        calibration={"ok": True, "chunk_workspace_mib": 731.0},
    )
    lim = compute_runtime_limits(eng, busy=True)
    assert lim["kv_bytes_per_token"] == 32768
    assert lim["native_context_length"] == 262144
    if host_mib == 6144:
        assert lim["effective_context_length"] >= 65536
        assert lim["context_limit_source"] in ("auto_vram_offload", "auto_vram_disk_offload")
    else:
        assert lim["context_limit_source"] == "auto_vram"
        assert lim["effective_context_length"] == lim["fast_vram_context_length"]
    assert lim["fast_vram_context_length"] is not None and lim["fast_vram_context_length"] >= 8192
    assert lim["kv_disk_l3_enabled"] is True


def test_temp_disk_kv_l3_int8_and_exact_roundtrip_crop_and_autoclean(tmp_path):
    from quintessentia_cli.kv_disk_l3 import TempDiskKVL3Store

    store = TempDiskKVL3Store(base_dir=tmp_path, enabled=True)
    lf_q8 = store.create_layer_file(b=1, h=4, d=128, dv=128, dtype=torch.bfloat16, quant_int8=True)
    lf_exact = store.create_layer_file(b=1, h=4, d=128, dv=128, dtype=torch.bfloat16, quant_int8=False)
    tdir = store.temp_dir
    assert tdir is not None and tdir.is_dir()

    torch.manual_seed(42)
    k1 = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)
    v1 = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)
    k2 = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    v2 = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)

    for lf in (lf_q8, lf_exact):
        lf.write_tokens(0, k1, v1)
        lf.write_tokens(32, k2, v2)
        assert lf.seq_len == 48

    # Exact BF16: bit-identical
    ke, ve = lf_exact.read_dequantized_cpu(48)
    torch.testing.assert_close(ke, torch.cat([k1, k2], dim=1), atol=0.0, rtol=0.0)
    torch.testing.assert_close(ve, torch.cat([v1, v2], dim=1), atol=0.0, rtol=0.0)

    # INT8: ~2x smaller on disk and >0.9995 cosine similarity
    assert lf_q8.disk_bytes < int(lf_exact.disk_bytes * 0.55)
    kq, vq = lf_q8.read_dequantized_cpu(48)
    k_ref = torch.cat([k1, k2], dim=1).float().reshape(-1)
    v_ref = torch.cat([v1, v2], dim=1).float().reshape(-1)
    cos_k = torch.nn.functional.cosine_similarity(kq.float().reshape(-1), k_ref, dim=0).item()
    cos_v = torch.nn.functional.cosine_similarity(vq.float().reshape(-1), v_ref, dim=0).item()
    assert cos_k > 0.9995
    assert cos_v > 0.9995

    # O(1) truncate + overwrite tail
    lf_q8.truncate(32)
    k3 = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    v3 = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    lf_q8.write_tokens(32, k3, v3)
    assert lf_q8.seq_len == 40
    kq2, _ = lf_q8.read_dequantized_cpu(40)
    cos_tail = torch.nn.functional.cosine_similarity(
        kq2[:, 32:, :, :].float().reshape(-1), k3.float().reshape(-1), dim=0
    ).item()
    assert cos_tail > 0.9995

    # Closing the store MUST remove the temporary directory completely!
    store.close()
    assert not tdir.exists()


def test_orphan_temp_dir_sweep_ignores_live_and_removes_dead_pid(tmp_path):
    from quintessentia_cli.kv_disk_l3 import TempDiskKVL3Store

    dead_dir = tmp_path / "quintessentia_kv_l3_99999999_stale"
    dead_dir.mkdir()
    (dead_dir / "leftover.bin").write_bytes(b"1234")
    unrelated = tmp_path / "keep_me_unrelated"
    unrelated.mkdir()

    store = TempDiskKVL3Store(base_dir=tmp_path, enabled=True)
    try:
        live_dir = store.ensure_dir()
        assert live_dir.is_dir()
        assert not dead_dir.exists()
        assert unrelated.is_dir()
    finally:
        store.close()
    assert not live_dir.exists()
    assert unrelated.is_dir()


def test_pinned_kv_layer_spills_to_disk_l3_on_pool_exhaustion_and_session_parks(tmp_path):
    """When fixed HostMemoryPool overflows, KV layers spill seamlessly to temp Disk L3 instead of crashing."""
    from transformers import PretrainedConfig
    from quintessentia_cli import host_memory_pool as memory
    from quintessentia_cli.kv_disk_l3 import TempDiskKVL3Store
    from quintessentia_cli.kv_offload import make_offloaded_kv_cache
    from quintessentia_cli.unified_runtime import QuintessentiaKVPrefixSession

    cfg = PretrainedConfig(
        num_hidden_layers=2,
        num_key_value_heads=4,
        num_attention_heads=4,
        head_dim=256,
        hidden_size=1024,
        layer_types=["full_attention", "full_attention"],
    )
    # 2 layers * 1024 tokens * 4 KiB/tok/layer = 8 MiB required in BF16,
    # while pool is only 3 MiB -> MUST spill to Disk L3 without PoolExhausted!
    store = TempDiskKVL3Store(base_dir=tmp_path, enabled=True)
    pool = memory.HostMemoryPool(3 * memory.MiB, locker=_TestLocker())
    try:
        with memory.using_pool(pool):
            cache = make_offloaded_kv_cache(
                cfg,
                initial_capacity=1024,
                chunk_pad=128,
                pin_memory=False,
                device=torch.device("cpu"),
                offload_layer_count=2,
                disk_l3_store=store,
            )
            torch.manual_seed(7)
            k_a = torch.randn(1, 4, 512, 256, dtype=torch.bfloat16)
            v_a = torch.randn(1, 4, 512, 256, dtype=torch.bfloat16)
            k_b = torch.randn(1, 4, 512, 256, dtype=torch.bfloat16)
            v_b = torch.randn(1, 4, 512, 256, dtype=torch.bfloat16)

            for idx in range(2):
                cache.update(k_a, v_a, idx)
            for idx in range(2):
                out_k, out_v = cache.update(k_b, v_b, idx)
                assert out_k.shape == (1, 4, 1024, 256)
                assert out_v.shape == (1, 4, 1024, 256)

            assert cache.disk_kv_layer_count >= 1
            assert cache.disk_kv_bytes() > 0

            # Crop rollback works cleanly on disk-backed layers too
            cache.crop(-128)
            assert cache.get_seq_length() == 896

            # Session parking transfers disk handles zero-copy (and spills remaining layers if pool tight)
            session = QuintessentiaKVPrefixSession(disk_l3_store=store)
            session.record_turn_end(
                config=cfg,
                all_ids_full=list(range(896)),
                past_key_values=cache,
                last_fed_h_post=None,
                engine=SimpleNamespace(device="cpu"),
                mtp_head=None,
                captured={},
                consumed_tokens=896,
            )
            assert session.parked_backbone is not None
            assert session.parked_disk_bytes > 0
            assert not session.tainted

            # Unpark and verify fidelity
            restored, _ = session.unpark_to_gpu(
                torch.device("cpu"),
                mtp_head=None,
                first_new_token=999,
                offload_kv=False,
            )
            assert restored.get_seq_length() == 896
            ref_k = torch.cat([k_a, k_b], dim=2)[:, :, :896, :]
            cos = torch.nn.functional.cosine_similarity(
                restored.layers[0].keys.float().reshape(-1), ref_k.float().reshape(-1), dim=0
            ).item()
            assert cos > 0.9995

            del restored, cache, session
    finally:
        gc.collect()
        pool.close()
        tdir = store.temp_dir
        store.close()
    assert pool.stats()["backing_released"]
    assert tdir is not None and not tdir.exists()
