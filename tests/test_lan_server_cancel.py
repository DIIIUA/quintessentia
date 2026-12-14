"""CPU checks for the LAN server: request limits, auth, stop, preemption and disconnect detection.

A fake engine stands in for the GPU model; it polls `cancel_check` the way the real engine does
(every prefill chunk and decode step) and counts how many generations hold "VRAM" at once.
"""
import http.client
import json
import socket
import threading
import time

import pytest

from quintessentia_cli.lan_server import QuintessentiaLANServer
from quintessentia_cli.unified_runtime import GenerationCancelled


class FakeEngine:
    model_id = "fake-model"

    def __init__(self, prefill_steps=0, decode_steps=200, step_s=0.01):
        self.prefill_steps = prefill_steps
        self.decode_steps = decode_steps
        self.step_s = step_s
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.started = 0
        self.cleanups = 0
        self.cancel_phases = []
        self.last_metrics = {}
        self.first_token = threading.Event()

    def status_snapshot(self):
        return {"model_id": self.model_id, "gpu_name": "fake", "vram_mode": "normal", "mtp_enabled": False}

    def reset_session(self):
        pass

    def stream_chat(self, messages, max_new_tokens=16, enable_thinking=True, use_session_cache=False,
                    stop_on_eos=True, cancel_check=None):
        with self.lock:
            self.active += 1
            self.started += 1
            self.max_active = max(self.max_active, self.active)
        try:
            for _ in range(self.prefill_steps):
                if cancel_check and cancel_check():
                    self.cancel_phases.append("prefill")
                    raise GenerationCancelled("prefill")
                time.sleep(self.step_s)
            for i in range(min(self.decode_steps, max_new_tokens)):
                if cancel_check and cancel_check():
                    self.cancel_phases.append("decode")
                    raise GenerationCancelled("decode")
                time.sleep(self.step_s)
                self.first_token.set()
                yield {"type": "delta", "phase": "answer", "text": f"t{i} "}
            self.last_metrics = {"finish_reason": "length", "prompt_tokens": 3, "generated_tokens": max_new_tokens}
            yield {"type": "done", "thinking_text": "", "answer_text": "ok", "metrics": self.last_metrics}
        finally:
            with self.lock:
                self.active -= 1
                self.cleanups += 1


@pytest.fixture
def server(tmp_path):
    servers = []

    def make(engine=None, **kw):
        eng = engine or FakeEngine()
        srv = QuintessentiaLANServer(eng, host="127.0.0.1", http_port=0, enable_beacon=False,
                                  log_file=str(tmp_path / "logs" / "server.log"), **kw)
        srv.start_background()
        servers.append(srv)
        return srv, eng

    yield make
    for s in servers:
        s.stop()


def _post(port, path, body=None, headers=None, raw=None, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else b"")
    h = {"Content-Type": "application/json", "Content-Length": str(len(data))}
    h.update(headers or {})
    conn.request("POST", path, body=data, headers=h)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp.status, payload


def _start_stream(port, max_tokens=200):
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": max_tokens}).encode()
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode() + body
    )
    return sock


def _wait(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_oversized_body_is_rejected_without_reading_it(server):
    srv, eng = server(max_request_bytes=1024)
    sock = socket.create_connection(("127.0.0.1", srv.http_port), timeout=5)
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 50000000\r\n\r\n")
    reply = sock.recv(4096).decode("utf-8", "replace")
    sock.close()
    assert reply.startswith("HTTP/1.1 413")
    assert eng.started == 0


def test_bad_requests_get_clear_errors(server):
    srv, _ = server()
    assert _post(srv.http_port, "/v1/chat/completions", raw=b"{not json")[0] == 400
    assert _post(srv.http_port, "/v1/chat/completions", body={"messages": []})[0] == 400
    assert _post(srv.http_port, "/v1/chat/completions", body={"messages": [{"role": "user", "content": "x"}], "max_tokens": "abc"})[0] == 400


def test_context_budget_error_is_a_client_error_and_server_recovers(server):
    from quintessentia_cli.unified_runtime import ContextBudgetExceeded
    srv, engine = server(engine=FakeEngine(decode_steps=2))
    original = engine.stream_chat
    def oversized(*args, **kwargs):
        raise ContextBudgetExceeded("Context budget exceeded")
        yield
    engine.stream_chat = oversized
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2}
    status, payload = _post(srv.http_port, "/v1/chat/completions", body=body)
    assert status == 400 and json.loads(payload)["error"]["type"] == "context_length_exceeded"
    engine.stream_chat = original
    assert _post(srv.http_port, "/v1/chat/completions", body=body)[0] == 200


def test_api_key_is_enforced_and_non_ascii_keys_do_not_crash(server):
    srv, eng = server(api_key="sekret", require_auth=True)
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 2}
    assert _post(srv.http_port, "/v1/chat/completions", body=body)[0] == 401
    raw = json.dumps(body).encode()
    sock = socket.create_connection(("127.0.0.1", srv.http_port), timeout=5)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer "
        + "ключ".encode("utf-8") + f"\r\nContent-Length: {len(raw)}\r\n\r\n".encode() + raw
    )
    assert sock.recv(4096).startswith(b"HTTP/1.1 401")
    sock.close()
    assert eng.started == 0
    status, payload = _post(srv.http_port, "/v1/chat/completions", body=body, headers={"Authorization": "Bearer sekret"})
    assert status == 200 and json.loads(payload)["choices"][0]["message"]["content"] == "ok"


def test_stop_endpoint_cancels_running_generation(server):
    srv, eng = server(engine=FakeEngine(decode_steps=1000))
    sock = _start_stream(srv.http_port, max_tokens=1000)
    assert eng.first_token.wait(5)
    t0 = time.time()
    status, payload = _post(srv.http_port, "/v1/chat/stop")
    assert status == 200 and json.loads(payload)["stopped"] is True
    assert _wait(lambda: eng.cleanups == 1, 2.0), "generation was not cleaned up after stop"
    assert time.time() - t0 < 1.0
    data = b""
    while b"[DONE]" not in data:
        chunk = sock.recv(65536)
        if not chunk:
            break
        data += chunk
    sock.close()
    assert b"quintessentia_cancelled" in data


def test_new_request_preempts_old_one_and_never_overlaps(server):
    srv, eng = server(engine=FakeEngine(decode_steps=1000))
    first = _start_stream(srv.http_port, max_tokens=1000)
    assert eng.first_token.wait(5)
    status, payload = _post(srv.http_port, "/v1/chat/completions",
                            body={"messages": [{"role": "user", "content": "again"}], "max_tokens": 3})
    first.close()
    assert status == 200
    assert eng.max_active == 1, "two generations held VRAM at the same time"
    assert eng.cancel_phases and eng.cancel_phases[0] == "decode"
    assert srv.coordinator.snapshot()["preemptions"] >= 1


def test_client_disconnect_is_detected_during_prefill(server):
    srv, eng = server(engine=FakeEngine(prefill_steps=1000, step_s=0.01))
    sock = _start_stream(srv.http_port)
    assert _wait(lambda: eng.active == 1, 5.0)
    t0 = time.time()
    sock.close()  # Client call.cancel(): FIN while the server is still in prefill
    assert _wait(lambda: eng.cleanups == 1, 3.0), "server did not notice the closed socket during prefill"
    assert time.time() - t0 < 1.5
    assert eng.cancel_phases == ["prefill"]


def test_server_log_is_written(server, tmp_path):
    srv, _ = server()
    _post(srv.http_port, "/v1/chat/completions", body={"messages": [{"role": "user", "content": "x"}], "max_tokens": 2})
    srv.stop()
    log = (tmp_path / "logs" / "server.log").read_text(encoding="utf-8")
    assert "server started" in log and " start " in log and " end ok " in log


def _get(port, path, headers=None, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("GET", path, headers=headers or {})
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp.status, json.loads(payload)


@pytest.mark.parametrize("calibrated", [True, False])
def test_virtual_fill_is_per_launch_and_does_not_shrink_with_own_kv(server, monkeypatch, calibrated):
    from types import SimpleNamespace
    from quintessentia_cli import runtime_config as rc, kv_disk_l3, host_memory_pool

    mib = 1 << 20
    free = 1160.4
    host_free = 4096
    disk_free = 2048
    monkeypatch.setenv("QUINTESSENTIA_KV_OFFLOAD", "auto")
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_L3", "auto")
    monkeypatch.setenv("QUINTESSENTIA_KV_QUANT", "auto")
    monkeypatch.setattr(rc, "_query_physical_avail_vram", lambda *_: (int(free * mib), 8192 * mib))
    monkeypatch.setattr(rc, "_available_host_ram_bytes", lambda: host_free * mib)
    monkeypatch.setattr(kv_disk_l3, "available_kv_disk_bytes", lambda: disk_free * mib)
    monkeypatch.setattr(host_memory_pool, "active_pool", lambda: None)
    calls = []
    simulate = rc.simulate_context_fill

    def counted(**kw):
        calls.append(kw)
        return simulate(**kw)

    monkeypatch.setattr(rc, "simulate_context_fill", counted)
    eng = FakeEngine(decode_steps=50)
    eng.config = dict(model_type="qwen3_5_text", max_position_embeddings=262144,
                      num_hidden_layers=32, hidden_size=4096, num_attention_heads=16,
                      num_key_value_heads=4, head_dim=256,
                      layer_types=["linear_attention"] * 24 + ["full_attention"] * 8,
                      linear_num_value_heads=32, linear_num_key_heads=16,
                      linear_key_head_dim=128, linear_value_head_dim=128)
    eng.device = SimpleNamespace(type="cuda")
    eng.plan = SimpleNamespace(total_bytes=8192 * mib, max_context_tokens=8192)
    eng.prefill_chunk_tokens = 512
    eng.kv_offload_enabled = True
    eng._idle_free_vram_bytes = int(free * mib)
    eng.status_snapshot = lambda: {"model_id": eng.model_id, "limits": rc.compute_runtime_limits(eng)}
    if calibrated:
        eng.calibration = {"ok": True, "chunk_workspace_mib": 735.6}
        eng._calibrated_limits = rc.compute_runtime_limits(eng, simulate=True)
    srv, _ = server(engine=eng)
    assert len(calls) == 1
    monkeypatch.setattr(srv, "gpu_sample", lambda: {})
    first = _get(srv.http_port, "/api/info")[1]
    cap = first["limits"]["effective_context_length"]
    assert first["generation"]["max_completed_prompt_tokens"] == 0
    assert 65000 < cap <= 262144
    if calibrated:
        assert cap == 106496
    fill = first["limits"]["context_simulation"]
    assert fill["method"] == "virtual_fill" and 0 < fill["probes"] < 64
    assert fill["gpu_layers"] + fill["ram_layers"] + fill["disk_layers"] == 8
    assert fill["vram_bytes"] <= fill["kv_budget_bytes"]
    assert fill["disk_bytes"] <= fill["disk_budget_bytes"]
    assert fill["host_staging_bytes"] + fill["ram_bytes"] <= fill["ram_budget_bytes"]
    assert fill["disk_layers"] > 0
    idle = eng._idle_free_vram_bytes
    for free, host_free, disk_free in [(887, 3150, 1600), (850, 2400, 1000), (780, 990, 0), (1379, 6000, 3000)]:
        info = _get(srv.http_port, "/api/info")[1]
        limits = info["limits"]
        assert limits == info["engine"]["limits"]
        for key in ("effective_context_length", "max_input_tokens", "max_output_tokens",
                    "context_limit_source", "fast_vram_context_length"):
            assert limits[key] == first["limits"][key]
        assert limits["live_context_length"] != cap
        assert eng._idle_free_vram_bytes == idle
        assert _get(srv.http_port, "/health")[1]["limits"] == limits
        for endpoint in ("/v1/models", "/api/v0/models"):
            assert _get(srv.http_port, endpoint)[1]["data"][0]["loaded_context_length"] == cap
        assert _get(srv.http_port, "/props")[1]["n_ctx"] == cap
        assert _get(srv.http_port, "/api/extra/true_max_context_length")[1]["value"] == cap
        status, raw = _post(srv.http_port, "/api/show", {"model": eng.model_id})
        assert status == 200 and json.loads(raw)["model_info"]["general.context_length"] == cap
    assert len(calls) == 1
    free = 850
    stream = _start_stream(srv.http_port)
    try:
        assert eng.first_token.wait(5)
        mid_request = _get(srv.http_port, "/api/info")[1]
        assert mid_request["generation"]["busy"]
        assert mid_request["limits"]["effective_context_length"] == cap
        assert mid_request["limits"]["live_context_length"] < cap
        assert eng._idle_free_vram_bytes == idle
    finally:
        stream.close()
    assert srv.coordinator.wait_idle(5)
    status, _ = _post(srv.http_port, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "probe"}], "max_tokens": 2,
    })
    assert status == 200
    assert _get(srv.http_port, "/api/info")[1]["generation"]["max_completed_prompt_tokens"] == 3
    # A new server with a newly loaded model must obtain its own window.
    eng._calibrated_limits = None
    other, _ = server(engine=eng)
    assert len(calls) == 2
    assert 0 < other.runtime_limits()["effective_context_length"] < cap


def test_real_cpu_calibration_and_chat_share_the_loaded_window(server, tmp_path, monkeypatch):
    from test_cpu_independence import tiny_checkpoint
    from quintessentia_cli.unified_runtime import QuintessentiaUnifiedEngine

    monkeypatch.setenv("QUINTESSENTIA_HUD_TELEMETRY", str(tmp_path / "hud.json"))
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_DIR", str(tmp_path / "kv"))
    tiny_checkpoint(tmp_path)
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="bf16", speculation="off",
                                     prefill_chunk_tokens=64, max_context_tokens=1024, verbose=False,
                                     enable_token_ledger=False) as eng:
        cal = eng.calibrate_hardware_limits(probe_tokens=64, verbose=False)
        assert cal["ok"], cal
        srv, _ = server(eng)
        monkeypatch.setattr(srv, "gpu_sample", lambda: {})
        before = _get(srv.http_port, "/api/info")[1]
        cap = before["limits"]["effective_context_length"]
        assert cap == cal["effective_context_length"] > 0
        assert before["generation"]["max_completed_prompt_tokens"] == 0
        for request in ("one", "longer request for another turn"):
            status, raw = _post(srv.http_port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": request}], "max_tokens": 4,
                "enable_thinking": False,
            })
            assert status == 200, raw
            info = _get(srv.http_port, "/api/info")[1]
            assert info["limits"]["effective_context_length"] == cap
            assert info["generation"]["max_completed_prompt_tokens"] == json.loads(raw)["usage"]["prompt_tokens"]


def test_context_discovery_endpoints_and_sse_disconnect_log(server, tmp_path):
    from types import SimpleNamespace
    srv, eng = server(engine=FakeEngine(decode_steps=500, step_s=0.01))
    eng.config = SimpleNamespace(max_position_embeddings=40960)

    st, m_v1 = _get(srv.http_port, "/v1/models")
    d0 = m_v1["data"][0]
    assert st == 200
    assert d0["context_length"] == 40960
    assert d0["max_model_len"] == 40960
    assert d0["loaded_context_length"] == 40960
    assert d0["max_context_length"] == 40960
    assert d0["context_window"] == 40960
    assert d0["n_ctx"] == 40960
    assert d0["num_ctx"] == 40960
    assert d0["native_context_length"] == 40960
    assert d0["max_output_tokens"] == 20480
    assert d0["max_completion_tokens"] == 20480
    assert d0["max_input_tokens"] == 36864
    assert d0["max_prompt_tokens"] == 36864
    assert d0["context_limit_enforced"] is False
    assert d0["capabilities"]["tool_calling"] is True

    st, m_lms = _get(srv.http_port, "/api/v0/models")
    assert st == 200 and m_lms["data"][0]["max_context_length"] == 40960
    assert m_lms["data"][0]["loaded_context_length"] == 40960
    assert m_lms["data"][0]["max_output_tokens"] == 20480
    assert m_lms["data"][0]["max_input_tokens"] == 36864

    st, props = _get(srv.http_port, "/props")
    assert st == 200 and props["default_generation_settings"]["n_ctx"] == 40960
    assert props["n_ctx"] == 40960 and props["max_output_tokens"] == 20480 and props["max_input_tokens"] == 36864

    st, kobold = _get(srv.http_port, "/api/extra/true_max_context_length")
    assert st == 200 and kobold["value"] == 40960 and kobold["max_output_tokens"] == 20480

    st, show_raw = _post(srv.http_port, "/api/show", body={"name": eng.model_id})
    show = json.loads(show_raw)
    assert st == 200
    assert show["model_info"]["general.context_length"] == 40960
    assert "num_ctx 40960" in show["parameters"]
    assert "tools" in show["capabilities"]

    sock = _start_stream(srv.http_port, max_tokens=500)
    assert eng.first_token.wait(5)
    sock.close()
    assert _wait(lambda: eng.cleanups == 1, 3.0)
    srv.stop()
    log = (tmp_path / "logs" / "server.log").read_text(encoding="utf-8")
    assert "end cancelled" in log
    assert "end ok" not in log



@pytest.mark.parametrize("requested", [40000, 1_000_000])
def test_requested_output_is_not_silently_capped(server, requested):
    class RecordingEngine(FakeEngine):
        def stream_chat(self, *args, **kwargs):
            self.requested = kwargs["max_new_tokens"]
            yield from super().stream_chat(*args, **kwargs)
    eng=RecordingEngine(decode_steps=1,step_s=0)
    srv,_=server(engine=eng)
    status,_=_post(srv.http_port,"/v1/chat/completions",{"messages":[{"role":"user","content":"hi"}],"max_tokens":requested})
    assert status==200 and eng.requested==requested


def test_second_server_cannot_shadow_the_loaded_model(server, tmp_path):
    first,_=server(engine=FakeEngine())
    second=QuintessentiaLANServer(FakeEngine(),host="127.0.0.1",http_port=first.http_port,enable_beacon=False,log_file=str(tmp_path/"second.log"))
    try:
        with pytest.raises(OSError):second.start_background()
    finally:second.stop()


def test_lan_auth_protects_api_info_redacts_health_and_single_snapshot(server):
    class _CountingEngine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.snaps = 0

        def status_snapshot(self):
            self.snaps += 1
            return super().status_snapshot()

    srv, eng = server(engine=_CountingEngine(), api_key="sekret", require_auth=True)
    eng.snaps = 0  # reset after start_background() if any

    st_unauth, _ = _get(srv.http_port, "/api/info")
    assert st_unauth == 401
    assert eng.snaps == 0

    st_health_unauth, body_h = _get(srv.http_port, "/health")
    assert st_health_unauth == 200
    assert body_h == {"status": "ok", "service": "quintessentia", "auth_required": True}
    assert eng.snaps == 0

    st_ok, body_info = _get(srv.http_port, "/api/info", headers={"Authorization": "Bearer sekret"})
    assert st_ok == 200 and body_info["model_id"] == "fake-model"
    assert eng.snaps == 1

    st_h_ok, body_h_ok = _get(srv.http_port, "/health", headers={"Authorization": "Bearer sekret"})
    assert st_h_ok == 200 and body_h_ok["status"] == "ok" and "engine" in body_h_ok
    assert eng.snaps == 2


def test_lan_reset_499_sampling_validation_and_stop_closes_logs(server):
    eng = FakeEngine()
    def _cancel_reset():
        raise GenerationCancelled("reset", "preempted")
    eng.reset_session = _cancel_reset
    srv, _ = server(engine=eng)

    st_r, body_r = _post(srv.http_port, "/api/reset")
    assert st_r == 499 and json.loads(body_r) == {"ok": False, "cancelled": True}

    base_msg = [{"role": "user", "content": "hi"}]
    for bad_kw in (
        {"temperature": True},
        {"temperature": -0.1},
        {"temperature": "nan"},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"repetition_penalty": 0.9},
        {"presence_penalty": -1.0},
        {"top_k": True},
        {"top_k": 1.5},
        {"top_k": -1},
        {"seed": False},
    ):
        st_bad, err_raw = _post(srv.http_port, "/v1/chat/completions", body={"messages": base_msg, **bad_kw})
        assert st_bad == 400 and "error" in json.loads(err_raw)

    assert len(srv.log.handlers) > 0
    srv.stop()
    assert len(srv.log.handlers) == 0
