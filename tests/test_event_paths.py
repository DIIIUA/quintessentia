"""An order certificate is independent of the requested answer."""
import torch
import pytest
from quintessentia_cli.event_relation import evaluate
from quintessentia_cli.event_read import parse
from quintessentia_cli.event_paths import cover, encode
from test_conditional_read import configure
from test_pause_resume import engine, OPTIONS

BASE = ("Participants: A, B, C. No ties. In round X, A finished before B. "
        "In round X, C finished before B. ")
ASK = "Who must be last in round X? Answer in one word."


def paths(text, revoked=()):
    task = parse(text)
    reading = evaluate(task.people, task.facts, task.query, revoked=revoked)
    return set(cover(task.people, reading.support))


def test_same_event_different_demands():
    for query in ("Who must be last", "Who must be first", "Can C be before A",
                  "Must C be before A", "Must B be last", "Can A be first"):
        assert paths(BASE + ASK.replace("Who must be last", query)) == {
            tuple("ACB"), tuple("CAB")}


def test_reopen_only_after_withdrawal_of_last_origin():
    text = BASE + "In round X, C finished before B. In round Y, B finished before C. " + ASK
    assert paths(text) == paths(text, (1,)) == paths(BASE + ASK)
    assert tuple("ABC") in paths(text, (1,2))
    assert not paths(text.replace("round Y", "round X"))


def test_no_partial_readings_or_special_tokens(engine):
    t = engine.tokenizer
    assert not encode(t, "abc", 2)
    assert not encode(t, t.eos_token, 100)
    assert encode(t, "abc", 3)


def test_paths_before_word_with_separate_kv_and_return(engine, monkeypatch):
    configure(engine)
    engine.speculator = None
    engine._review_develop_transfer = engine._event_develop_transfer = True
    engine._transition_develop_transfer = engine._successor_develop_transfer = True
    opts = dict(OPTIONS, relation_mode="develop", use_session_cache=False, temperature=0.)
    forced = engine.tokenizer("ok.abc", add_special_tokens=False).input_ids
    native = engine.engine._forward_step
    steps = []
    def track(tokens, **kwargs):
        local = getattr(engine.engine, "_develop_source_history", None)
        steps.append((local is not None, tokens.tolist()[0], kwargs.get("cache_position")))
        return native(tokens, **kwargs)
    monkeypatch.setattr(engine.engine, "_forward_step", track)

    def run(enabled, text=BASE+ASK):
        engine._path_develop_transfer = enabled
        seen = []
        steps.clear()
        def sample(row, gen_history):
            seen.append(row.detach().clone())
            return forced[len(gen_history)]
        monkeypatch.setattr(engine, "_sample_next_token", sample)
        record = list(engine.stream_chat([dict(role="user", content=text)], **opts))[-1]
        assert getattr(engine.engine, "_develop_source_history", None) is None
        reads = {}
        for flag, ids, pos in steps:
            out = reads.setdefault(flag, [])
            if pos is not None:
                assert pos.tolist() == list(range(len(out), len(out) + len(ids)))
            out.extend(ids)
        return seen, reads, record["metrics"]["relations"]["history"]

    before, normal, _ = run(False)
    now, inputs, h = run(True)
    assert h["operator"] == "path_centre_v15", h["source_return"]
    stats = h["source_return"]["conditional"]
    assert stats["path_used"] and stats["paths"] == 2 and stats["phase"] == "returned"
    assert normal[False] == inputs[False] and True not in normal
    assert len(inputs[True]) == stats["positions"]
    assert stats["path_positions"] > engine.prefill_chunk_tokens
    assert stats["projected"] == 0 and len(now) == len(before) == 6
    assert [i for i,(x,y) in enumerate(zip(before, now)) if not torch.equal(x,y)] == [0,1,2]
    _, _, foreign = run(True, BASE.replace("round X, C", "round Y, C") + ASK)
    assert foreign["source_return"]["conditional"]["projected"] > 0
    repeat, inputs2, _ = run(True)
    assert inputs == inputs2 and all(torch.equal(x,y) for x,y in zip(now,repeat))
    _, off, _ = run(True, BASE + "In round X, B finished before A. " + ASK)
    assert True not in off


@pytest.mark.parametrize("endpoint", [False, True])
def test_withdraw_while_extending_private_cache(engine, monkeypatch, endpoint):
    from quintessentia_cli.event_read import PathRead
    from quintessentia_cli.runtime_config import GenerationCancelled
    configure(engine)
    engine.speculator = None
    engine._review_develop_transfer = engine._event_develop_transfer = True
    engine._transition_develop_transfer = engine._successor_develop_transfer = True
    engine._path_develop_transfer = True
    engine._endpoint_develop_transfer = endpoint
    opts = dict(OPTIONS, relation_mode="develop", use_session_cache=False, temperature=0.)
    question = "Can A be before C in round X? Answer in one word." if endpoint else ASK
    rows = [dict(role="user", content=BASE + question)]
    native = PathRead.project
    touched = []

    def interrupt(view, start, x):
        # The primary read already finished its user span. Cancel only
        # after at least one private chunk has populated the extra KV.
        if view.path_positions and view.path_ids:
            assert (view.endpoint is not None) == endpoint
            touched.append(view)
            raise GenerationCancelled("prefill", "private extension")
        return native(view, start, x)

    with monkeypatch.context() as ctx:
        ctx.setattr(PathRead, "project", interrupt)
        with pytest.raises(GenerationCancelled, match="private extension"):
            list(engine.stream_chat(rows, **opts))
    assert len(touched) == 1
    view = touched[0]
    assert view.phase == "disposed" and not view.path_ids
    assert view.endpoint is None
    assert view.local is view.cache is engine.engine._develop_source_history is None
    assert getattr(engine.engine, "_auxiliary_depth", 0) == 0
    result = list(engine.stream_chat(rows, **opts))[-1]
    expected = "endpoint_centre_v19" if endpoint else "path_centre_v15"
    assert result["metrics"]["relations"]["history"]["operator"] == expected


@pytest.mark.parametrize("endpoint", [False, True])
def test_decline_under_budget_before_private_read(engine, monkeypatch, endpoint):
    import quintessentia_cli.event_read as api
    configure(engine)
    engine.speculator = None
    engine._review_develop_transfer = engine._event_develop_transfer = True
    engine._transition_develop_transfer = engine._successor_develop_transfer = True
    engine._path_develop_transfer = True
    engine._endpoint_develop_transfer = endpoint
    opts = dict(OPTIONS, relation_mode="develop", use_session_cache=False, temperature=0.)
    question = "Can A be before C in round X? Answer in one word." if endpoint else ASK
    rows = [dict(role="user", content=BASE + question)]
    native = api.attach

    def limited(history, tokenizer, messages, prompt, *, path_room, **modes):
        assert modes["endpoint"] == engine._endpoint_develop_transfer
        assert not any(on for name, on in modes.items() if name != "endpoint")
        assert path_room == engine.plan.max_context_tokens - len(prompt) - opts["max_new_tokens"]
        return native(history, tokenizer, messages, prompt, path_room=1, **modes)

    monkeypatch.setattr(api, "attach", limited)
    result = list(engine.stream_chat(rows, **opts))[-1]["metrics"]["relations"]["history"]
    assert result["operator"] == "successor_centre_v14"
    assert "conditional" not in result["source_return"]
