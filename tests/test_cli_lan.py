"""CPU-only checks for the CLI streaming splitter and LAN helpers (no GPU, no model)."""
import json
import socket

from quintessentia_cli.cli import build_parser
from quintessentia_cli.lan_server import (
    DISCOVER_MAGIC,
    UDPLANBeacon,
    _subnet_broadcast_targets,
    detect_lan_ips,
    format_connection_passport,
)
from quintessentia_cli.unified_runtime import _IncrementalThinkSplitter, quintessentia_spec_lookup


def _run_splitter(chunks, start_in_thinking=True):
    sp = _IncrementalThinkSplitter(start_in_thinking=start_in_thinking)
    out = []
    for c in chunks:
        out.extend(sp.push(c))
    out.extend(sp.push("", final=True))
    thinking = "".join(t for p, t in out if p == "thinking")
    answer = "".join(t for p, t in out if p == "answer")
    return thinking, answer


def test_think_splitter_handles_tag_split_across_chunks():
    thinking, answer = _run_splitter(["Reason", "ing </th", "ink>\n\nFinal", " answer"])
    assert thinking == "Reasoning "
    assert answer == "Final answer"


def test_think_splitter_without_thinking_phase():
    thinking, answer = _run_splitter(["Direct ", "answer"], start_in_thinking=False)
    assert thinking == ""
    assert answer == "Direct answer"


def test_think_splitter_moves_a_model_opened_think_block_out_of_the_answer():
    # SmolLM3 with /think: the prompt ends at `assistant\n`, the model writes `<think>` itself.
    thinking, answer = _run_splitter(["\n<th", "ink>\nPlan", " it.\n</think>\n", "\nDone."], start_in_thinking=False)
    assert thinking == "Plan it.\n"
    assert answer == "Done."
    # An answer that merely starts like the tag, or mentions it later, stays an answer.
    assert _run_splitter(["<", "b>bold</b>"], start_in_thinking=False) == ("", "<b>bold</b>")
    assert _run_splitter(["Use <think> tags"], start_in_thinking=False) == ("", "Use <think> tags")
    assert _run_splitter(["<th"], start_in_thinking=False) == ("", "<th")


def test_spec_lookup_proposes_tokens_after_repeated_suffix():
    history = [1, 2, 3, 4, 9, 9, 1, 2, 3]
    assert quintessentia_spec_lookup(history, max_drafts=2) == [4, 9]
    assert quintessentia_spec_lookup([1, 2], max_drafts=2) == []


def test_lan_helpers_and_passport():
    primary, all_ips = detect_lan_ips()
    assert primary in all_ips
    targets = _subnet_broadcast_targets(["192.168.1.219"])
    assert "255.255.255.255" in targets and "192.168.1.255" in targets
    text = format_connection_passport(
        {
            "hostname": "node",
            "gpu_name": "GPU",
            "vram_mode": "8gb",
            "model_id": "model",
            "local_web_url": "http://127.0.0.1:8787",
            "lan_web_url": "http://192.168.1.2:8787",
            "openai_base_url": "http://192.168.1.2:8787/v1",
            "api_key": "quintessentia-local",
            "require_auth": False,
            "lan_ip": "192.168.1.2",
            "all_lan_ips": ["192.168.1.2"],
            "http_port": 8787,
            "beacon_port": 8788,
        }
    )
    assert "http://192.168.1.2:8787/v1" in text and "quintessentia-local" in text


def test_udp_beacon_answers_discovery_probe():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tmp:
        tmp.bind(("127.0.0.1", 0))
        port = tmp.getsockname()[1]
    beacon = UDPLANBeacon(lambda: {"service": "quintessentia", "http_port": 8787}, ["127.0.0.1"], beacon_port=port, interval_s=60)
    beacon.start()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cli:
            cli.settimeout(3.0)
            cli.sendto(DISCOVER_MAGIC, ("127.0.0.1", port))
            while True:
                data, _ = cli.recvfrom(4096)
                info = json.loads(data.decode("utf-8"))
                if info.get("service") == "quintessentia":
                    break
        assert info["http_port"] == 8787
    finally:
        beacon.stop()


def test_cli_parser_commands():
    parser = build_parser()
    args = parser.parse_args(["serve", "--port", "9000", "--require-auth"])
    assert args.command == "serve" and args.port == 9000 and args.require_auth
    args = parser.parse_args(["ask", "--no-think", "hello", "world"])
    assert args.prompt == ["hello", "world"] and args.no_think
    args = parser.parse_args(["bench", "--model", "1", "--runs", "3", "--max-tokens", "64", "--no-think"])
    assert args.command == "bench" and args.runs == 3 and args.max_tokens == 64 and args.no_think
    args = parser.parse_args(["hud", "--status"])
    assert args.command == "hud" and args.status is True
    args = parser.parse_args(["hud", "--stop"])
    assert args.command == "hud" and args.stop is True
    args = parser.parse_args(["hud", "--install-desktop"])
    assert args.command == "hud" and args.install_desktop is True


def test_hud_backend_rssf_extract_and_standby_env():
    from quintessentia_cli.hud import hud_backend

    extracted = hud_backend._extract_rssf_fields_from_metrics({
        "kv_gpu_layers": 2,
        "kv_offloaded_layers": 6,
        "kv_promoted_layers": 1,
        "rssf_generation_balance": {
            "entry_balance": {"d3_margin": 2.22},
            "entry_collapse": {"loss_of_archive": False},
            "turn_end_balance": {"d3_margin": 3.75, "regime": "EXPAND"},
            "prefill_damped_chunks": 2,
            "prefill_scale_breaks": 0,
            "active_scales": {
                "m0_trunk_q1": {},
                "m3_cold_warmup": {},
                "m6_probability_path": {},
                "kv_placement": {},
            },
        },
    })
    assert extracted["kv_gpu_layers"] == 2 and extracted["kv_offloaded_layers"] == 6
    assert extracted["rssf_d3_margin"] == 3.75 and extracted["rssf_regime"] == "EXPAND"
    assert extracted["rssf_active_scales"] == ["M0", "M3", "M6", "KV"]

    standby_win = hud_backend.read_live_telemetry(
        {"telemetry_file": "/nonexistent/quint_missing_12345.json"}, wsl_running=False
    )
    assert standby_win["env"] == "Windows" or standby_win["source"] == "live_json"


def test_doctor_flags_order_and_cli_conflicts(tmp_path, monkeypatch):
    import json
    import pytest
    from types import SimpleNamespace
    import src.mtp_diagnostics as md
    import quintessentia_cli.unified_runtime as ur
    from quintessentia_cli.cli import _engine_from_args, _sync_hud_bundle_to, build_parser, cmd_doctor, start_hud_console_heartbeat, stop_hud_console_heartbeat
    import quintessentia_cli.cli as cli_mod

    p = build_parser()
    doc_args = p.parse_args([
        "doctor", "--model", str(tmp_path), "--no-mtp", "--speculation", "off",
        "--mtp-head-budget-mib", "256", "--prefill-wavefront", "--rssf", "off", "--no-q1-early-stop",
    ])
    assert doc_args.no_mtp is True and doc_args.speculation == "off"
    assert doc_args.mtp_head_budget_mib == 256 and doc_args.prefill_wavefront is True
    assert doc_args.rssf == "off" and doc_args.q1_early_stop is False

    # Conflicting explicit CLI options must fail cleanly instead of silent overrides (DEF-017)
    for bad_argv in (
        ["ask", "--q1-planes", "8", "--cube-root-bits", "4", "hi"],
        ["ask", "--min-q1-planes", "6", "--max-q1-planes", "4", "hi"],
        ["ask", "--q1-kl-target", "0.05", "--no-auto-fit-q1", "hi"],
        ["ask", "--weight-format", "bf16", "--rest-tol", "0.1", "hi"],
        ["ask", "--speculation", "native", "--no-mtp", "hi"],
    ):
        with pytest.raises(ValueError):
            _engine_from_args(p.parse_args(bad_argv))

    # Doctor runs resolve_auto_v4_plan -> plan_for_checkpoint -> diagnose_checkpoint_mtp and uses fallback 5 (DEF-016)
    seen_order = []
    (tmp_path / "config.json").write_text('{"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 32}', encoding="utf-8")
    monkeypatch.setattr(cli_mod, "resolve_model_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(cli_mod, "detect_format", lambda *a: "hf")
    monkeypatch.setattr("quintessentia_cli.model_source.runtime_profile", lambda *a: {"fast_qwen": False})
    monkeypatch.setattr(cli_mod, "resolve_auto_v4_plan", lambda **k: seen_order.append("v4") or {"weight_format": "q1_cubes", "feedback_mode": "mirror_scales", "q1_planes": None, "cube_root_bits": 8, "auto_fit_q1_planes": False, "q1_imprint_puzzle": False, "auto_v4_selected": False, "reason": "test"})
    monkeypatch.setattr(ur, "plan_for_checkpoint", lambda *a, **kw: seen_order.append(("plan", kw.get("weight_format"), kw.get("q1_planes"))) or ({}, SimpleNamespace(full_residency=True, resident_layers=2, layers_total=2, ring_slots=0, mode="normal", total_bytes=1, free_bytes=1, reserve_bytes=0, enable_mtp=False, weights_bytes=1024, as_dict=lambda: {}), False))
    monkeypatch.setattr(md, "diagnose_checkpoint_mtp", lambda *a, **kw: seen_order.append(("mtp", kw.get("weight_format"), kw.get("q1_planes"))) or SimpleNamespace(to_dict=lambda: {}, summary_line=lambda: "ok"))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda *a: "MockGPU")
    monkeypatch.setattr("quintessentia_cli.gpu_memory.measure_gpu_memory", lambda *a: {"free_bytes": 8 * 1024**3, "total_bytes": 8 * 1024**3, "source": "cuda_only"})
    out_json = tmp_path / "doc.json"
    assert cmd_doctor(p.parse_args(["doctor", "--model", str(tmp_path), "--rssf", "off", "--json-out", str(out_json)])) == 0
    assert seen_order == ["v4", ("plan", "q1_cubes", 5), ("mtp", "q1_cubes", 5)]
    doc_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc_rep["rssf_balance_enabled"] is False

    # DEF-020: --install-desktop writes QUINTESSENTIA_PYTHON and heartbeat handles SIGBREAK
    hud_dir = tmp_path / "hud_install"
    _sync_hud_bundle_to(hud_dir, include_launchers=True)
    assert "QUINTESSENTIA_PYTHON" in (hud_dir / "launch.vbs").read_text(encoding="utf-8")
    import signal
    reg_sigs = []
    monkeypatch.setattr(signal, "signal", lambda s, fn: reg_sigs.append(s))
    start_hud_console_heartbeat()
    stop_hud_console_heartbeat(signal_stop=False)
    if hasattr(signal, "SIGBREAK"):
        assert signal.SIGBREAK in reg_sigs


def test_udp_beacon_windows_exclusive_and_ephemeral_port():
    import os
    import pytest
    b1 = UDPLANBeacon(lambda: {"service": "quintessentia"}, ["127.0.0.1"], beacon_port=0, interval_s=60)
    b1.start()
    try:
        assert b1.beacon_port > 0
        if os.name == "nt":
            b2 = UDPLANBeacon(lambda: {"service": "quintessentia"}, ["127.0.0.1"], beacon_port=b1.beacon_port, interval_s=60)
            with pytest.raises(OSError):
                b2.start()
            b2.stop()
    finally:
        b1.stop()


def test_hud_owner_heartbeat_identifies_its_pid_namespace(tmp_path, monkeypatch):
    import types
    from quintessentia_cli import cli

    cache = tmp_path / "hud_cache"
    cache.mkdir()
    for platform, domain in (("posix", "posix"), ("nt", "windows")):
        monkeypatch.setattr(cli, "os", types.SimpleNamespace(name=platform, getpid=lambda: 2147483646))
        cli._touch_hud_owner_flags([cache])
        payload = (cache / "console_owner_alive.flag").read_text(encoding="ascii")
        actual_domain, pid, timestamp = payload.split(":")
        assert (actual_domain, int(pid)) == (domain, 2147483646)
        assert float(timestamp) > 0

