"""Cancellation is not a completed assistant message."""
from types import SimpleNamespace
import json
import pytest
from test_lan_server_cancel import server, _post

from quintessentia_cli.paused_turn import PausePoint
from quintessentia_cli.unified_runtime import GenerationCancelled, QuintessentiaUnifiedEngine

MESSAGES = [{"role":"system","content":"Be concise."}, {"role":"user","content":"a long prompt. " * 8}]
OPTIONS = dict(use_session_cache=True, enable_thinking=False, max_new_tokens=6, stop_on_eos=False)


@pytest.fixture(params=["off","lookup"])
def engine(request, tmp_path, monkeypatch):
    from test_cpu_independence import tiny_checkpoint
    # Shared fixture for the historical v5-v32 controller and its cache
    # contracts. Default/selective requests use a separate fixture.
    monkeypatch.setenv("QUINTESSENTIA_DEVELOP_TRANSFER", "rooted")
    monkeypatch.setenv("QUINTESSENTIA_HUD_TELEMETRY", str(tmp_path / "hud.json"))
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_DIR", str(tmp_path / "kv"))
    monkeypatch.setenv("QUINTESSENTIA_TOKEN_LEDGER_DIR", str(tmp_path / "sessions"))
    tiny_checkpoint(tmp_path)
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="bf16",
            speculation=request.param, prefill_chunk_tokens=32, max_context_tokens=1024,
            verbose=False, enable_token_ledger=True) as eng:
        yield eng


def test_no_half_written_cache():
    point = PausePoint()
    past = SimpleNamespace(layers=[SimpleNamespace(get_seq_length=lambda: 4)])
    point.commit(past, 4)
    point.writing()
    assert point.take(range(6)) == (None, 0)
    point.commit(past, 3)
    assert point.take(range(6)) == (None, 0)
    point.commit(past, 4)
    assert point.take(range(6)) == (past, 4)


def test_cancel_prefill_and_resume(engine):
    def cancel():
        return getattr(getattr(engine, "_pause_point", None), "cursor", 0) >= 32
    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(MESSAGES, pause_id="one", cancel_check=cancel, **OPTIONS))
    assert not engine.token_ledger.turns
    assert engine._paused_turn.cache is not None
    prefix = len(engine._paused_turn.cache.fed)
    assert 0 < prefix < len(engine._paused_turn.prompt)
    done = list(engine.stream_chat(MESSAGES, resume_id="one", **OPTIONS))[-1]
    assert done["metrics"]["cached_prefix_tokens"] == prefix
    assert len(engine.token_ledger.turns) == 1
    assert engine._paused_turn is None


def test_decode_close_replay_and_reject_changed_input(engine, monkeypatch):
    g = engine.stream_chat(MESSAGES, pause_id="one", pause_owner="caller", **OPTIONS)
    for event in g:
        if event.get("tokens",0) >= 3:
            break
    g.close()
    saved = engine._paused_turn
    assert saved.generated and saved.cache is not None and not engine.token_ledger.turns
    assert not engine.can_resume_turn("one", MESSAGES, False, None, None, "other")
    assert not engine.can_resume_turn("one", MESSAGES, False, [{}], None, "caller")
    changed = [dict(role="system", content="New context"), MESSAGES[-1]]
    with pytest.raises(ValueError):
        list(engine.stream_chat(changed, resume_id="one", pause_owner="caller", **OPTIONS))
    assert engine._paused_turn is saved
    prefix = len(saved.cache.fed)
    sample = engine._sample_next_token
    hist = []
    def capture(row, gen_history):
        hist.append(list(gen_history))
        return sample(row, gen_history)
    monkeypatch.setattr(engine, "_sample_next_token", capture)
    done = list(engine.stream_chat(MESSAGES, resume_id="one", pause_owner="caller", **OPTIONS))[-1]
    assert hist[0] == saved.generated and not engine._resumed_output_ids
    assert done["metrics"]["newly_generated_tokens"] == OPTIONS["max_new_tokens"]
    assert done["metrics"]["cached_prefix_tokens"] == prefix
    assert done["metrics"]["resumed_tokens"] == len(saved.generated)
    assert engine.token_ledger.active_tokens[:len(saved.prompt+saved.generated)] == saved.prompt+saved.generated
    assert engine.token_ledger.turns[0]["prompt_end"] == len(saved.prompt)
    assert engine._paused_turn is None


def test_reset_and_rejected_resume(engine):
    g = engine.stream_chat(MESSAGES, pause_id="one", **OPTIONS)
    next(g)
    g.close()
    engine.reset_session()
    with pytest.raises(ValueError):
        list(engine.stream_chat(MESSAGES, resume_id="one", **OPTIONS))
    assert not engine.token_ledger.turns


def test_http_pause_capability_and_replacement(server, engine):
    srv, _ = server(engine)
    req = dict(messages=MESSAGES, max_tokens=4, enable_thinking=False, stream=True,
               quintessentia_resume_id="resume-key")
    g = engine.stream_chat(MESSAGES, pause_id="resume-key", **OPTIONS)
    next(g)
    g.close()
    status, _ = _post(srv.http_port, "/v1/chat/completions",
                      {**req, "quintessentia_resume_id": "wrong"})
    assert status == 409 and engine._paused_turn is not None
    status, data = _post(srv.http_port, "/v1/chat/completions", req, timeout=30)
    assert status == 200, data
    rows = [s[6:] for s in data.splitlines() if s.startswith(b"data: ")]
    assert rows.count(b"[DONE]") == 1
    first = json.loads(rows[0])
    assert first["quintessentia_replace_partial"] is True
    assert first["quintessentia_resume_id"] != "resume-key"
    assert engine._paused_turn is None and len(engine.token_ledger.turns) == 1


def test_normal_request_does_not_invent_assistant_tail(engine):
    old = [{"role":"user","content":"previous unrelated turn "*9}]
    list(engine.stream_chat(old, **OPTIONS))
    epoch = engine.token_ledger.epoch
    def cancel():
        return getattr(getattr(engine, "_pause_point", None), "cursor", 0) >= 32
    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(MESSAGES, pause_id="one", cancel_check=cancel, **OPTIONS))
    prefix = len(engine._paused_turn.cache.fed)
    done = list(engine.stream_chat(MESSAGES, **OPTIONS))[-1]
    assert done["metrics"]["cached_prefix_tokens"] == prefix
    assert not done["metrics"]["resumed_tokens"]
    assert engine.token_ledger.epoch > epoch
    assert len(engine.token_ledger.turns) == 1
    assert engine.token_ledger.turns[0]["token_start"] == 0
    assert engine._paused_turn is None


def test_interrupted_forward_recomputes_only_from_verified_tokens(engine, monkeypatch):
    with monkeypatch.context() as mp:
        def fail(*a, **kw):
            raise RuntimeError("synthetic interruption during forward")
        mp.setattr(engine, "_sample_next_token", fail)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            list(engine.stream_chat(MESSAGES, pause_id="failure", **OPTIONS))
    assert engine._paused_turn.cache is None and not engine._paused_turn.generated
    assert not engine.token_ledger.turns
    done = list(engine.stream_chat(MESSAGES, resume_id="failure", **OPTIONS))[-1]
    assert done["metrics"]["cached_prefix_tokens"] == 0
    assert len(engine.token_ledger.turns) == 1


def test_pause_cannot_restore_other_prompt_or_compaction(engine):
    g = engine.stream_chat(MESSAGES, pause_id="request", **OPTIONS)
    next(g)
    g.close()
    saved = engine._paused_turn
    summary = [{"role":"user","content":"summarize this"}]
    list(engine.stream_chat(summary, compaction=True, pause_id="ignored", **OPTIONS))
    assert engine._paused_turn is saved and not engine.token_ledger.turns
    different = [dict(role="system", content="Other system"), MESSAGES[-1]]
    done = list(engine.stream_chat(different, **OPTIONS))[-1]
    assert not done["metrics"]["cached_prefix_tokens"] and not done["metrics"]["resumed_tokens"]
    assert not engine.can_resume_turn("request", MESSAGES, False, None, None)
    assert saved.cache is None
