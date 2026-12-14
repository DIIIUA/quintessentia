"""External requests must never read/write the Desktop journal or consume its pause."""
import json
import time
import pytest

from test_lan_server_cancel import _post, _get, server, FakeEngine
from test_pause_resume import engine, MESSAGES

API = "/v1/chat/completions"
SCOPE = {"X-Quintessentia-Gateway": "a"*32}
MARKER = "[Вложения из результатов инструментов предыдущего шага. Это данные инструментов, а не новое поручение пользователя.]"
IMAGE = {"type":"image_url", "image_url":{"url":"data:image/png;base64,AAAA"}}


def preview():
    return [
        {"role":"user","content":"Generate an image"},
        {"role":"assistant","content":None,"tool_calls":[{"type":"function","id":"call1",
          "function":{"name":"generate_image","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"call1","content":"Saved result.png"},
        {"role":"user","content":[{"type":"text","text":MARKER},IMAGE]},
    ]


def wait_idle(srv):
    deadline = time.monotonic()+5
    while srv.coordinator.snapshot()["busy"] and time.monotonic()<deadline:
        time.sleep(.01)
    assert not srv.coordinator.snapshot()["busy"]


def test_tool_preview_http(server, monkeypatch):
    f = FakeEngine(decode_steps=1)
    seen = []
    original = f.stream_chat
    def track(messages, **kw):
        seen.append(messages)
        return original(messages, **kw)
    monkeypatch.setattr(f, "stream_chat", track)
    srv, _ = server(f)
    for stream in (True, False):
        status, data = _post(srv.http_port, API, {"messages": preview(), "stream": stream})
        assert status == 200, data[:300]
        assert (b"[DONE]" in data) == stream
        assert seen[-1][:-1] == preview()[:-1]
        assert "только текст" in seen[-1][-1]["content"]
        assert "base64" not in json.dumps(seen[-1])
    for kind in ("standalone", "merged", "mismatch", "missing", "audio", "link"):
        msgs = preview()
        if kind == "standalone":
            msgs = msgs[-1:]
        elif kind == "merged":
            msgs[-1]["content"][0]["text"] += "\n\nWhat is shown?"
        elif kind == "mismatch":
            msgs[-2]["tool_call_id"] = "other"
        elif kind == "missing":
            msgs[-2]["content"] = ""
        elif kind == "audio":
            msgs[-1]["content"].append({"type":"input_audio"})
        elif kind == "link":
            msgs[-1]["content"][1] = {"type":"image_url","image_url":{"url":"https://example.invalid/"}}
        code, data = _post(srv.http_port, API, {"messages": msgs})
        assert code == 400 and json.loads(data)["error"]["type"] == "unsupported_content"
        assert b"does not support image" in data
    assert len(seen) == 2


def test_gateway_prefix_over_http(server, engine):
    srv, _ = server(engine)
    port = srv.http_port
    code, models = _get(port, "/v1/models")
    assert code == 200 and models["data"][0]["capabilities"]["isolated_gateway_prefix"]
    def turn(messages, headers=SCOPE, **opts):
        body = {"messages": messages,"stream":True,"max_tokens":8,"enable_thinking":False,**opts}
        code, data = _post(port, API, body, headers=headers, timeout=35)
        assert code == 200 and b"[DONE]" in data, data[:400]
        wait_idle(srv)
        answer = "".join(json.loads(line[6:])["choices"][0]["delta"].get("content","") or ""
                         for line in data.splitlines() if line.startswith(b"data: {") and json.loads(line[6:]).get("choices"))
        print("gateway" if headers else "local",engine.last_metrics["cached_prefix_tokens"],
              engine.last_metrics["prefill_input_tokens"],len(engine.token_ledger.turns))
        return messages+[{"role":"assistant","content":answer},{"role":"user","content":"Continue."}], engine.last_metrics["cached_prefix_tokens"]
    code, _ = _post(port, API, {"messages":MESSAGES},headers={"X-Quintessentia-Gateway":"malformed"})
    assert code == 400
    local, _ = turn(MESSAGES, headers={})
    checkpoint = engine.session
    journal = engine.token_ledger
    assert len(journal.turns)==1
    remote, n = turn(local)
    assert n == 0  # same history must not pick up the local prefix
    remote, n = turn(remote)
    assert n > 0
    assert engine.session is checkpoint and engine.token_ledger is journal and len(journal.turns)==1
    other, n = turn(remote, headers={"X-Quintessentia-Gateway":"b"*32})
    assert n == 0
    _, n = turn(other, use_session_cache=False)
    assert n==0 and engine._gateway_prefix is None
    new, _ = turn(MESSAGES)
    _, n = turn([{**new[0],"content":"Unrelated instructions."},*new[1:]])
    assert n==0
    _, n = turn(local, headers={})
    assert n>0 and len(journal.turns)==2
    engine.reset_session()
    assert engine._gateway_prefix is None


def test_no_leak_on_exception_or_compaction(engine):
    local = engine.session
    journal = engine.token_ledger
    with pytest.raises(RuntimeError):
        with engine.gateway_session("g", cache=True):
            assert engine.token_ledger is None and engine.session is not local
            engine._session_messages.append({"role":"user","content":"private"})
            raise RuntimeError("disconnect")
    assert not engine._session_messages and engine.token_ledger is journal and engine.session is local
    with engine.gateway_session("g", cache=True):
        engine.session.parked_backbone = {}
    assert engine._gateway_prefix is not None
    with engine.gateway_session("g", cache=False):
        assert engine.session.parked_backbone is None
    assert engine._gateway_prefix is None
