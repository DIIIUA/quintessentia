"""Tests for advisory doctor preflight -> server startup integration."""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from quintessentia_cli import cli, host_memory_pool as pool_mod
from quintessentia_cli.lan_server import QuintessentiaLANServer


def _make_serve_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    base = dict(
        model="fake-model",
        quintessentia_root=str(tmp_path),
        download_dir=None,
        device="cpu",
        vram_mode="normal",
        ram_pool="off",
        no_mtp=True,
        fast_vocab=False,
        max_drafts=3,
        max_context=None,
        prefill_chunk=None,
        weight_format="auto",
        feedback_mode="auto",
        q1_planes=None,
        cube_root_bits=None,
        cube_blueprint=None,
        q1_early_stop=True,
        auto_fit_q1=None,
        min_q1_planes=3,
        max_q1_planes=8,
        lm_head_planes=None,
        q1_kl_target=None,
        prefill_wavefront=False,
        progressive_start=True,
        speculation="auto",
        mtp_head=None,
        mtp_head_budget_mib=512,
        region_pruning=True,
        thought_anchor=False,
        max_slot_mib=None,
        puzzle_overlay=False,
        puzzle_slice_ratio=0.35,
        rest_tol=None,
        expert_relay=False,
        rssf="on",
        token_ledger=True,
        session_id="default",
        hud=False,
        host="127.0.0.1",
        advertise_host=None,
        port=0,
        beacon_port=0,
        api_key="test-key",
        require_auth=False,
        no_beacon=True,
        max_request_bytes=1024 * 1024,
        log_file=None,
        no_log_file=True,
        no_preempt=False,
        no_doctor_preflight=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_advisory_preflight_context_supplies_baseline_and_falls_back_cleanly():
    probe = dict(
        total=16 * pool_mod.GiB,
        available=4 * pool_mod.GiB,
        commit_available=20 * pool_mod.GiB,
        guest_total=10 * pool_mod.GiB,
        guest_available=9 * pool_mod.GiB,
        source="wsl_guest_and_windows_physical_and_commit",
    )
    preflight = {"advisory": True, "ram_pool_plan": {"memory_probe": probe}}

    class Engine:
        @pool_mod.with_host_pool
        def __init__(self, ram_pool="auto", device="cpu"):
            pass

    captured = {}

    def fake_reserve(plan, **kwargs):
        captured["plan"] = dict(plan)

        class DummyPool:
            capacity = 4096
            requested_bytes = plan["requested_bytes"]

            def stats(self):
                return {"allocated_bytes": 4096, "physically_locked_bytes": 4096}

            def close(self):
                pass

        return DummyPool(), {"selected_bytes": 4096}

    with patch.object(pool_mod, "_ACTIVE", None), \
         patch.object(pool_mod, "measure_pool_memory", side_effect=AssertionError("should reuse fresh advisory probe")), \
         patch.object(pool_mod, "reserve_auto_pool", side_effect=fake_reserve):
        with pool_mod.advisory_preflight_context(preflight):
            eng = Engine(ram_pool="auto", device="cpu")
            assert captured["plan"].get("advisory_preflight_baseline") is True
            assert captured["plan"]["operator_ceiling_bytes"] == 10 * pool_mod.GiB
            pool_mod.close_engine_pool(eng)

    # Missing/broken preflight must never block: transparently falls back to live measure_pool_memory.
    with patch.object(pool_mod, "_ACTIVE", None), \
         patch.object(pool_mod, "measure_pool_memory", return_value=probe) as live_probe, \
         patch.object(pool_mod, "reserve_auto_pool", side_effect=fake_reserve):
        with pool_mod.advisory_preflight_context({"advisory": True, "ok": False, "error": "doctor failed"}):
            eng = Engine(ram_pool="auto", device="cpu")
            live_probe.assert_called_once()
            pool_mod.close_engine_pool(eng)


def test_run_server_doctor_preflight_is_fail_open_and_saves_snapshot(tmp_path):
    args = _make_serve_args(tmp_path)
    fake_report = {
        "advisory": True,
        "ok": True,
        "source": "serve_preflight",
        "generated_at": 1700000000.0,
        "execution_device": "auto",
        "gpu_name": "Test RTX",
        "vram_plan": {"full_residency": True, "resident_layers": 32, "layers_total": 32, "free_mib": 7000.0},
        "ram_pool_plan": {
            "operator_ceiling_bytes": 10 * pool_mod.GiB,
            "requested_bytes": 8 * pool_mod.GiB,
            "budget_authority": "linux_guest",
        },
        "warnings": [],
        "advisory_hints": {"advisory": True, "max_context_tokens": 8192, "prefill_chunk_tokens": 512},
    }
    with patch.object(cli, "collect_doctor_report", return_value=dict(fake_report)):
        res = cli.run_server_doctor_preflight(args, root=tmp_path)
        assert res["advisory"] is True
        assert res["ok"] is True
        snap = tmp_path / "logs" / "doctor-last.json"
        assert snap.is_file()
        assert json.loads(snap.read_text(encoding="utf-8"))["gpu_name"] == "Test RTX"

    # Doctor crash must NEVER abort server startup.
    with patch.object(cli, "collect_doctor_report", side_effect=RuntimeError("nvml exploded")):
        res = cli.run_server_doctor_preflight(args, root=tmp_path)
        assert res["advisory"] is True
        assert res["ok"] is False
        assert "nvml exploded" in res["error"]


def test_cmd_serve_runs_doctor_before_engine_and_exposes_preflight_in_api_info(tmp_path):
    events = []
    args = _make_serve_args(tmp_path)
    preflight = {
        "advisory": True,
        "ok": True,
        "source": "serve_preflight",
        "generated_at": 1700000001.0,
        "gpu_name": "RTX Test 8GB",
        "cuda_available": True,
        "execution_device": "auto",
        "model_dir": str(tmp_path / "models" / "demo"),
        "model_format": "hf",
        "warnings": ["advisory note"],
        "mtp_diagnostics_line": "MTP off",
        "vram_plan": {
            "resident_layers": 28,
            "layers_total": 32,
            "weights_mib": 5120.0,
            "max_context_tokens": 8192,
            "prefill_chunk_tokens": 512,
        },
        "ram_pool_plan": {
            "mode": "auto",
            "operator_ceiling_bytes": 10 * pool_mod.GiB,
            "requested_bytes": 8 * pool_mod.GiB,
            "budget_authority": "linux_guest",
        },
        "advisory_hints": {
            "advisory": True,
            "q1_planes": 5,
            "max_context_tokens": 8192,
            "prefill_chunk_tokens": 512,
        },
    }

    class FakeEngine:
        model_id = "demo-model"
        config = {}
        calibration = None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def status_snapshot(self):
            return {
                "model_id": self.model_id,
                "backend": "unified-q1-cubes",
                "weight_format": "q1_cubes",
                "q1_planes": 5,
                "q1_planes_loaded": 5,
                "cube_root_bits": 8,
                "gpu_name": "RTX Test 8GB",
                "vram_mode": "normal",
                "mtp_enabled": False,
                "vram_plan": {"resident_layers": 30, "layers_total": 32, "weights_mib": 5000.0},
                "ram_pool": {"physically_locked_bytes": 7 * pool_mod.GiB},
            }

    def fake_preflight(a, *, root=None):
        events.append("doctor_preflight")
        return preflight

    def fake_engine_from_args(a, *, doctor_preflight=None):
        events.append(("engine_from_args", doctor_preflight is preflight))
        eng = FakeEngine()
        eng.doctor_preflight = doctor_preflight
        return eng

    def fake_serve_forever(self):
        events.append(("serve", self.doctor_preflight is preflight))
        self.start_background()
        try:
            url = f"http://127.0.0.1:{self.http_port}/api/info"
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pf = data["doctor_preflight"]
            assert pf["advisory"] is True
            assert pf["ok"] is True
            assert pf["warnings"] == ["advisory note"]
            assert pf["comparison"]["predicted_resident_layers"] == 28
            assert pf["comparison"]["actual_resident_layers"] == 30
            assert pf["comparison"]["predicted_ram_requested_mib"] == 8192.0
            assert pf["comparison"]["actual_ram_locked_mib"] == 7168.0
            # Fallback advisory context limit used when engine config lacks native context.
            assert data["limits"]["effective_context_length"] == 8192
            assert data["limits"]["context_limit_source"] == "doctor_preflight_advisory"
        finally:
            self.stop()

    with patch.object(cli, "find_quintessentia_root", return_value=tmp_path), \
         patch.object(cli, "run_server_doctor_preflight", side_effect=fake_preflight), \
         patch.object(cli, "_engine_from_args", side_effect=fake_engine_from_args), \
         patch.object(QuintessentiaLANServer, "serve_forever", fake_serve_forever):
        rc = cli.cmd_serve(args)
        assert rc == cli.EXIT_OK

    assert events == [
        "doctor_preflight",
        ("engine_from_args", True),
        ("serve", True),
    ]
