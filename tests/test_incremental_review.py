"""Exercise the model-owned, private extension of a frozen prompt boundary."""
from types import SimpleNamespace
import json
import pytest
import torch

from test_open_review import review, cache, unpack
from quintessentia_cli.incremental_review import IncrementalReview
from quintessentia_cli.unified_runtime import GenerationCancelled, QuintessentiaUnifiedEngine


def machine(**kwargs):
    u = review().u
    return IncrementalReview(u, [7, 8, 9], kwargs.get("limit", 4096), 32, False,
                             "incremental", lambda phase: None)


def native(r, state, record, tokens=(65, 66, 0)):
    try:
        r.capture(state)
        for x in tokens:
            record.append(x)
            yield {"kind": "tokens", "new_ids": [x]}
        yield {"kind": "final_state", "all_ids": r.prompt_ids + list(tokens), "past": state}
    finally:
        record.append("closed")


def install_forward(r, stages):
    seen = []
    logits = iter(token for s in stages for token in r._encode(s) + [0])

    def forward(ids, past_key_values, cache_position, **kw):
        past = past_key_values
        n = past.get_seq_length()
        assert n >= len(r.prompt_ids)
        assert cache_position.tolist() == list(range(n, n + ids.shape[1]))
        assert r.root.get_seq_length() == len(r.prompt_ids)
        # Keep references to distinct fork objects for this test only.
        seen.append((past, n, ids[0].tolist()))
        x = ids.float().view(1, 1, -1, 1).expand(1, 1, -1, 4)
        past.update(x, x, 0)
        y = torch.zeros(1, 256)
        if kw["prefill_end"] and len(r.metrics["stages"]) < len(stages):
            y[0, next(logits)] = 4
        return y, past

    r.u.engine._forward_step = forward
    return seen


@pytest.mark.parametrize("first", ["X", "guess", "same"])
def test_continuous_working_state_and_clean_session(first):
    r = machine()
    recorded = []
    states = [first, "updated", "public"]
    seen = install_forward(r, states)
    root = cache()
    x0 = root.layers[0].keys.clone()
    reset = []
    r.u.speculator = SimpleNamespace(reset=lambda: reset.append(1))
    output, final = unpack(r.stream(native(r, root, recorded), True))
    assert recorded == [65, "closed"] and reset == [1]
    assert output == r._encode("public") + [0]
    assert final["all_ids"] == r.prompt_ids + output
    assert root.get_seq_length() == 3 and torch.equal(x0, root.layers[0].keys)
    private, public = seen[0][0], final["past"]
    assert public is not private and len({id(s[0]) for s in seen}) == 2
    working = [x for s, _, ids in seen if s is private for x in ids]
    assert working == sum([tail + r._encode(s) for (_, tail), s in zip(r.tails, states)], [])
    assert [x for s, _, ids in seen if s is public for x in ids] == r._encode("public")
    assert public.get_seq_length() == final["consumed_tokens"] == 9
    assert r.metrics["private_positions"] == len(working)
    assert r.metrics["commit_positions"] == 6 and r.metrics["prefix_replays"] == 0
    assert r.metrics["used"] and r.metrics["first_choice_changed"]
    assert r.root is None and "updated" not in json.dumps(r.metrics)


@pytest.mark.parametrize("failure", ["context", "cancel", "oom", "invalid", "truncated"])
def test_failed_private_step_does_not_edit_the_original(failure):
    r = machine(limit=4 if failure == "context" else 4096)
    recorded = []
    root = cache()
    install_forward(r, ["first", "<tool_call>" if failure == "invalid" else "new", "z"*40])
    forward = r.u.engine._forward_step

    def fail(*a, **kw):
        if r.metrics["stages"]:
            if failure == "cancel":
                raise GenerationCancelled("decode")
            if failure == "oom":
                raise torch.OutOfMemoryError()
        return forward(*a, **kw)
    r.u.engine._forward_step = fail
    events = r.stream(native(r, root, recorded), True)
    if failure == "cancel":
        with pytest.raises(GenerationCancelled):
            next(events)
        assert recorded == [65, "closed"]
    else:
        ids, state = unpack(events)
        assert ids == [65, 66, 0] and state["past"] is root
        assert recorded == [65, 66, 0, "closed"]
    assert not r.metrics["used"]
    assert root.get_seq_length() == 3 and r.root is None
    assert getattr(r.u.engine, "_auxiliary_depth", 0) == 0


def test_rejected_commit_and_interruption_before_second_public_token():
    r = machine()
    install_forward(r, ["left", "right", "accepted"])
    stream = r.stream(native(r, cache(), []), False)
    assert next(stream)["new_ids"] == [ord("a")]
    assert r.u._pause_point.past is None

    def cancel(phase):
        raise GenerationCancelled(phase)
    r.check = cancel
    with pytest.raises(GenerationCancelled):
        next(stream)
    assert r.root is None and r.metrics["commit_positions"] == 0


@pytest.mark.parametrize("speculation", ["off", "lookup"])
def test_real_model_prefix_once_and_no_private_ledger(tmp_path, monkeypatch, speculation):
    from test_cpu_independence import tiny_checkpoint
    monkeypatch.delenv("QUINTESSENTIA_DEVELOP_TRANSFER", raising=False)
    monkeypatch.setenv("QUINTESSENTIA_OPEN_REVIEW", "incremental")
    for key in ("HUD_TELEMETRY", "KV_DISK_DIR", "TOKEN_LEDGER_DIR"):
        monkeypatch.setenv("QUINTESSENTIA_" + key, str(tmp_path/key))
    tiny_checkpoint(tmp_path)
    torch.set_num_threads(1)
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="bf16", speculation=speculation,
            prefill_chunk_tokens=32, max_context_tokens=2048, verbose=False, enable_token_ledger=True) as u:
        u.tokenizer.chat_template = ("{% for m in messages %}{{m.role}}: {{m.content}}\n{% endfor %}"
                                     "{% if add_generation_prompt %}assistant: {% endif %}")
        enc = lambda s: list(u.tokenizer.encode(s, add_special_tokens=False))
        eos = next(iter(u._effective_eos_token_ids()))
        forward = u.engine._forward_step
        phases = iter(t for s in ("premise", "change", "done") for t in enc(s)+[eos])
        main = []
        extra = []
        def controlled(ids, *args, **kw):
            y, past = forward(ids, *args, **kw)
            r = u._open_review
            if getattr(u.engine, "_auxiliary_depth", 0):
                extra.extend(kw["cache_position"].tolist())
            if (r is not None and getattr(u.engine, "_auxiliary_depth", 0)
                    and kw.get("prefill_end") and len(r.metrics["stages"]) < 3):
                y = torch.zeros_like(y)
                y[0, next(phases)] = 1
            elif not getattr(u.engine, "_auxiliary_depth", 0):
                main.extend(ids[0].tolist())
            return y, past
        monkeypatch.setattr(u.engine, "_forward_step", controlled)
        monkeypatch.setattr(u, "_sample_next_token", lambda *_: enc("D")[0])
        ledger = []
        commit = u.token_ledger.record_turn
        def save(**kw):
            ledger.append(kw)
            return commit(**kw)
        monkeypatch.setattr(u.token_ledger, "record_turn", save)
        messages = [{"role": "user", "content": "Test the linked conditions."}]
        events = list(u.stream_chat(messages, relation_mode="develop", max_new_tokens=24,
                      enable_thinking=False, use_session_cache=True, temperature=0.))
        out = events[-1]
        r = out["metrics"]["relations"]["open_review"]
        assert r["used"] and r["status"] == "answered", r
        assert out["answer_text"] == "done" and u._open_review is None
        assert ledger[-1]["all_token_ids"] == u.session.fed + u.session.unfed_tail
        assert ledger[-1]["all_token_ids"] == main[:out["metrics"]["prompt_tokens"]] + enc("done") + [eos]
        boundary = out["metrics"]["prompt_tokens"]
        assert len(main) == boundary
        assert extra == (
            list(range(boundary, boundary + r["private_positions"]))
            + list(range(boundary, boundary + len(enc("done"))))
        )
        assert next(phases, None) is None


def test_middle_choice_changes_later_logits_but_not_the_next_request(tmp_path, monkeypatch):
    """Change one private ID at equal length, measure *before* controlling the next ID."""
    from test_cpu_independence import tiny_checkpoint

    monkeypatch.delenv("QUINTESSENTIA_DEVELOP_TRANSFER", raising=False)
    monkeypatch.setenv("QUINTESSENTIA_OPEN_REVIEW", "incremental")
    for key in ("HUD_TELEMETRY", "KV_DISK_DIR", "TOKEN_LEDGER_DIR"):
        monkeypatch.setenv("QUINTESSENTIA_" + key, str(tmp_path / key))
    tiny_checkpoint(tmp_path)
    torch.set_num_threads(1)
    with QuintessentiaUnifiedEngine(
        tmp_path, device="cpu", weight_format="bf16", speculation="off",
        prefill_chunk_tokens=64, max_context_tokens=2048, verbose=False,
        enable_token_ledger=False,
    ) as u:
        u.tokenizer.chat_template = (
            "{% for m in messages %}{{m.role}}: {{m.content}}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant: {% endif %}"
        )
        eos = next(iter(u._effective_eos_token_ids()))
        forward = u.engine._forward_step
        observations = []
        for relation, revision in [("X", "A"), ("Y", "A"), ("X", "B"), ("X", "A")]:
            u.reset_session()
            recorded = {}
            forced = iter(t for s in (relation, revision, "Z")
                          for t in list(u.tokenizer.encode(s, add_special_tokens=False)) + [eos])

            def controlled(ids, *args, **kw):
                y, past = forward(ids, *args, **kw)
                if not getattr(u.engine, "_auxiliary_depth", 0):
                    if y is not None:
                        recorded["root"] = y.detach().clone()
                elif kw.get("prefill_end"):
                    stage = len(u._open_review.metrics["stages"])
                    recorded.setdefault(stage, y.detach().clone())
                    y = torch.zeros_like(y)
                    y[0, next(forced)] = 1
                return y, past

            monkeypatch.setattr(u.engine, "_forward_step", controlled)
            monkeypatch.setattr(u, "_sample_next_token", lambda *_: 42)
            events = list(u.stream_chat(
                [{"role": "user", "content": "Same question."}], relation_mode="develop",
                max_new_tokens=12, enable_thinking=False, use_session_cache=False, temperature=0.,
            ))
            assert events[-1]["answer_text"] == "Z"
            assert events[-1]["metrics"]["relations"]["open_review"]["used"]
            assert set(recorded) == {"root", 0, 1, 2}
            observations.append(recorded)

        baseline, changed_relation, changed_revision, repeat = observations
        for key in baseline:
            assert torch.equal(baseline[key], repeat[key])
        for key in ("root", 0):
            assert torch.equal(baseline[key], changed_relation[key])
            assert torch.equal(baseline[key], changed_revision[key])
        assert not torch.equal(baseline[1], changed_relation[1])
        assert torch.equal(baseline[1], changed_revision[1])
        assert not torch.equal(baseline[2], changed_revision[2])
        assert not torch.equal(baseline[2], changed_relation[2])


@pytest.mark.parametrize("mode,thinking,temp", [
    ("original", False, 0.0), ("develop", True, 0.0), ("develop", False, 0.6),
])
def test_incremental_is_opt_in_and_plain_greedy_only(tmp_path, monkeypatch, mode, thinking, temp):
    from test_cpu_independence import tiny_checkpoint

    monkeypatch.delenv("QUINTESSENTIA_DEVELOP_TRANSFER", raising=False)
    monkeypatch.setenv("QUINTESSENTIA_OPEN_REVIEW", "incremental")
    for key in ("HUD_TELEMETRY", "KV_DISK_DIR", "TOKEN_LEDGER_DIR"):
        monkeypatch.setenv("QUINTESSENTIA_" + key, str(tmp_path / key))
    tiny_checkpoint(tmp_path)
    torch.set_num_threads(1)
    with QuintessentiaUnifiedEngine(
        tmp_path, device="cpu", weight_format="bf16", speculation="off",
        prefill_chunk_tokens=64, max_context_tokens=2048, verbose=False,
        enable_token_ledger=False,
    ) as u:
        u.tokenizer.chat_template = (
            "{% for m in messages %}{{m.role}}: {{m.content}}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant: {% endif %}"
        )
        monkeypatch.setattr(IncrementalReview, "__init__",
                            lambda *a, **kw: pytest.fail("unexpected private branch"))
        events = list(u.stream_chat(
            [{"role": "user", "content": "Hello."}], relation_mode=mode,
            max_new_tokens=4, enable_thinking=thinking, use_session_cache=False, temperature=temp,
        ))
        assert events[-1]["type"] == "done"
        relations = events[-1]["metrics"]["relations"]
        if mode == "original":
            assert "open_review" not in relations
        else:
            assert relations["open_review"] == {
                "policy": "incremental", "status": "ineligible", "changed": False,
            }
            assert not relations["sampler_override"]
        assert u._open_review is None
