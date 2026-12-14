"""Virtual context fill and the live memory planner, without a GPU or model files."""
from types import SimpleNamespace

import pytest

from quintessentia_cli.kv_capacity import simulate_context_fill

MiB = 1 << 20


def probe(**overrides):
    args = dict(native=262144, layers=8, layer_bytes=4096, vram=472 * MiB,
                ram=1024 * MiB, disk=2048 * MiB, disk_layer_bytes=2064,
                staging_ram=512 * MiB, fixed_pool=False)
    return simulate_context_fill(**{**args, **overrides})


def test_recurrent_and_workspace_reserves_have_priority_over_plan_floor(monkeypatch):
    from quintessentia_cli import runtime_config as rc, kv_disk_l3
    monkeypatch.setenv("QUINTESSENTIA_KV_OFFLOAD", "auto")
    monkeypatch.setattr(kv_disk_l3, "available_kv_disk_bytes", lambda: 4 << 30)
    monkeypatch.setattr(rc, "_available_host_ram_bytes", lambda: 6 << 30)
    eng = SimpleNamespace(
        device="cuda", kv_offload_enabled=True, plan=SimpleNamespace(max_context_tokens=8192),
        calibration={"ok": True, "chunk_workspace_mib": 735.6}, prefill_chunk_tokens=512,
        config=dict(max_position_embeddings=262144, num_hidden_layers=32, hidden_size=4096,
                    layer_types=["linear_attention"] * 24 + ["full_attention"] * 8,
                    num_attention_heads=16, num_key_value_heads=4, head_dim=256, linear_num_value_heads=32),
    )
    windows = []
    for free_mib in [500, 850, 1160, 1377, 1379, 1400, 1500, 3000]:
        monkeypatch.setattr(rc, "_query_physical_avail_vram", lambda *_: (free_mib * MiB, 8192 * MiB))
        limits = rc.compute_runtime_limits(eng, simulate=True)
        fill = limits["context_simulation"]
        assert fill["recurrent_bytes"] > 0 and fill["guard_bytes"] > 0 and fill["workspace_bytes"] > 0
        assert fill["kv_budget_bytes"] == max(0, free_mib * MiB - fill["recurrent_bytes"]
                                               - fill["guard_bytes"] - fill["workspace_bytes"])
        assert limits["effective_context_length"] <= fill["tokens"]
        windows.append(limits["effective_context_length"])
    assert windows == sorted(windows)
    assert windows[0] == 0 and windows[-1] == 262144


def test_fill_keeps_whole_layers_and_reserves_disk_read_space():
    for pool in [False, True]:
        plan = probe(fixed_pool=pool)
        assert plan["gpu_layers"] + plan["ram_layers"] + plan["disk_layers"] == 8
        assert plan["disk_bytes"] == plan["disk_layers"] * plan["tokens"] * 2064
        assert plan["disk_bytes"] <= 2048 * MiB
        assert plan["vram_bytes"] <= 472 * MiB
        assert 0 < plan["host_staging_bytes"] <= 512 * MiB
        assert plan["ram_bytes"] + (0 if pool else plan["host_staging_bytes"]) <= 1024 * MiB
        assert plan["tokens"] > probe(fixed_pool=pool, disk=0)["tokens"]
    assert probe(staging_ram=0)["disk_layers"] == 0
    assert probe(vram=0)["tokens"] == 0
    assert probe(vram=16 << 30)["tokens"] == 262144
    assert probe(vram=16 << 30)["staging_slots"] == 0
    assert probe(native=4096)["tokens"] == 4096
    assert probe(forced_offload=True)["staging_slots"] == 2
    assert probe(disk_layer_bytes=4096)["tokens"] < probe()["tokens"]


def test_more_memory_cannot_shrink_window_when_double_buffering_becomes_possible():
    for ram in (128, 512, 1024, 2048, 4096):
        sizes = [probe(vram=free * MiB, disk=0, ram=ram * MiB, fixed_pool=True)["tokens"]
                 for free in range(128, 3200, 16)]
        assert sizes == sorted(sizes)


def test_host_limited_probe_can_be_realized_with_one_slot(monkeypatch):
    import torch
    from quintessentia_cli import kv_offload as kv
    monkeypatch.setenv("QUINTESSENTIA_KV_OFFLOAD", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args: 0)
    fill = probe(vram=176 * MiB, ram=512 * MiB, disk=0, fixed_pool=True)
    assert fill["gpu_layers"] == 1 and fill["staging_slots"] == 1
    # 176 MiB for KV after the same 128 MiB workspace and driver margin.
    free = (176 + 128) * MiB + int(8192 * MiB * 0.05)
    monkeypatch.setattr(kv, "_query_physical_avail_vram", lambda *_: (free, 8192 * MiB))
    eng = SimpleNamespace(device=torch.device("cuda"), prefill_chunk_tokens=512, _kv_chunk_cap=512,
                          config=dict(num_hidden_layers=8, num_attention_heads=16, num_key_value_heads=4,
                                      hidden_size=4096, head_dim=256),
                          _calibrated_limits={"context_simulation": fill})
    assert kv.plan_kv_cache(eng, fill["tokens"]) == (True, 7, True)


def test_linux_tmpfs_is_not_an_independent_disk(monkeypatch, tmp_path):
    from quintessentia_cli import kv_disk_l3 as disk
    tmpfs = tmp_path / "memory"
    tmpfs.mkdir()
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_L3", "auto")
    monkeypatch.delenv("QUINTESSENTIA_KV_DISK_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "storage"))
    monkeypatch.setattr(disk.tempfile, "gettempdir", lambda: str(tmpfs))
    monkeypatch.setattr(disk, "_memory_backed", lambda path: path == tmpfs)
    base = disk.resolve_kv_disk_base_dir()
    assert base == tmp_path / "storage" / "quintessentia" / "kv-l3"
    store = disk.TempDiskKVL3Store()
    d = store.ensure_dir()
    assert d.parent == base
    store.close()
    assert not d.exists()
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_DIR", str(tmpfs))
    assert disk.resolve_kv_disk_base_dir() == tmpfs
    assert disk.available_kv_disk_bytes() == 0


@pytest.mark.parametrize("free_mib,expected", [(1160, 128), (1379, 256), (2500, 512)])
def test_prefill_keeps_space_for_one_kv_layer(monkeypatch, free_mib, expected):
    import torch
    from quintessentia_cli import kv_offload as kv
    monkeypatch.setenv("QUINTESSENTIA_KV_OFFLOAD", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *args: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args: 0)
    monkeypatch.setattr(kv, "_query_physical_avail_vram", lambda *_: (free_mib * MiB, 8192 * MiB))
    eng = SimpleNamespace(device=torch.device("cuda"), prefill_chunk_tokens=512, _kv_chunk_cap=512,
                          config=dict(num_hidden_layers=8, num_attention_heads=16, num_key_value_heads=4,
                                      hidden_size=4096, head_dim=256),
                          calibration={"ok": True, "chunk_workspace_mib": 735.6})
    assert kv.plan_kv_cache(eng, 98304)[0]
    assert eng._kv_chunk_cap == expected
