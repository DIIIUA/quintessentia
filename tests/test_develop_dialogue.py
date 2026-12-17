from dataclasses import replace

import pytest
import torch

from quintessentia_cli.develop_root import UserSpan, locate_user
from quintessentia_cli.tool_calling import apply_chat_template_with_tools
from src.develop_history import DevelopHistory
from test_pause_resume import OPTIONS, engine


def chat():
    return [dict(role="system", content="Answer briefly."),
            dict(role="user", content="code=red; area=west. Which?"),
            dict(role="assistant", content="code=blue; area=east"),
            dict(role="user", content="code=blue. Which?")]


def locate(tok, rows, **kw):
    text = apply_chat_template_with_tools(tok, rows, enable_thinking=False)
    ids = tok(text).input_ids
    opts = dict(thinking=False, tools=None, choice=None)
    return ids, locate_user(tok, rows, ids, **opts, **kw)


def test_exact_address_returns_one_constraint_without_erasing_other_sources(engine):
    tok = engine.tokenizer
    rows = chat()
    for field, expected in (("code", "code=red"), ("area", "area=west")):
        rows[-1]["content"] = f"What is the {field}?"
        ids, span = locate(tok, rows)
        assert len(span.inherited) == len(span.dialogue.inherited) == 2
        (a,b), = span.addressed_ranges()
        assert tok.decode(ids[a:b]) == expected
        assert not replace(span, inherited=span.inherited[:1]).addressed_ranges()
        _, reused = locate(tok, rows+[dict(role="tool",content="code=black")],
                           previous=span, cached=span.end)
        assert reused.addressed_ranges() == ((a,b),)
    rows[-1]["content"] = "Continue."
    _, span = locate(tok, rows)
    assert span.addressed_ranges() == span.inherited and len(span.inherited) == 2
    rows[-1]["content"] = "What is the missing?"
    assert not locate(tok, rows)[1].addressed_ranges()


@pytest.mark.parametrize("coupled", [False, True])
def test_same_prompt_different_scope_of_numerical_evidence(engine, coupled):
    engine._shared_develop_transfer = True
    engine._coupled_develop_transfer = coupled
    rows = chat()
    rows[-1]["content"] = "What is the code?"
    event = list(engine.stream_chat(rows, relation_mode="develop", **OPTIONS))[-1]
    h = event["metrics"]["relations"]["history"]
    diag = h["dialogue"]
    assert diag["inherited"] == 2 and diag["mapping"] == "verified"
    assert diag["inherited_positions"] == len("code=red") + (0 if coupled else len("area=west"))
    if coupled:
        assert diag["addressed"] and diag["constraint_sources"] == 1
    else:
        assert "addressed" not in diag


def test_physical_source_not_assistant_or_tools(engine):
    tok = engine.tokenizer
    rows = chat()
    # Even identical bytes in a different role cannot stand in for the source.
    rows[2]["content"] = rows[1]["content"]
    ids, span = locate(tok, rows)
    assert span.dialogue.link == "revision" and span.dialogue.review == (2,)
    (a, b), = span.inherited
    assert tok.decode(ids[a:b]) == "area=west"
    assert b < span.start and tok.decode(ids[span.start:span.end]) == rows[-1]["content"]
    assert tok.decode(ids[:a]) == tok.decode(ids).split("area=west", 1)[0]
    later = rows + [dict(role="assistant", content="A"), dict(role="tool", content="area=east")]
    _, updated = locate(tok, later, cached=span.end, previous=span)
    assert updated.inherited == span.inherited
    assert updated.dialogue.observations == (5,) and updated.dialogue.hypotheses == (2, 4)
    damaged = ids.copy()
    damaged[a] += 1
    safe = locate_user(tok, rows, damaged, thinking=False, tools=None, choice=None)
    assert safe == span and not safe.inherited
    assert not locate(tok, rows, dialogue=False)[1].inherited
    assert not locate(tok, rows[2:], previous=span, cached=span.end)[1].inherited


def test_omitted_reasoning_requires_a_verified_old_prefix(engine):
    tok = engine.tokenizer
    rows = chat()
    _, prior = locate(tok, rows[:2])
    ids, span = locate(tok, rows)
    ids[prior.end+1:prior.end+1] = [123, 124]
    opts = dict(thinking=False, tools=None, choice=None, cached=prior.end)
    assert not locate_user(tok, rows, ids, **opts).inherited
    actual = locate_user(tok, rows, ids, previous=prior, **opts)
    assert actual.inherited == span.inherited and actual.start == span.start+2
    ids[prior.start] += 1
    assert not locate_user(tok, rows, ids, previous=prior, **opts).inherited


def put(h, values, n=None):
    v = torch.tensor(values)
    h.strength[0, :len(v)] = v.abs()
    h.stage.zero_()
    h.stage[0, :len(v), 0] = v.sign()
    h.commit(len(v) if n is None else n)


@pytest.mark.parametrize("prior,current,expected", [
    ([3, -1], [7, -1], .5), ([-3, 1], [7, -1], .75),
    ([-3, 1], [-7, 1], -.5), ([0, 0], [7, -1], .75),
    ([3, -1], [0, 0], 0.), ([9, -1], [3, -1], .5),
])
def test_inherited_bound_is_separate_ordered_and_pause_safe(prior, current, expected):
    span = UserSpan(5, 7, b"x", inherited=((1, 2), (3, 4)))
    def start(prefix=None):
        return DevelopHistory(1, 8, "cpu", prefix=prefix, park=True, rooted=True,
                              user_span=span, strategy_start=5)
    full = start()
    put(full, [100, prior[0], 100, prior[1], 100, -999], 5)
    assert full.order.support.item() == 0
    put(full, current)
    assert full.reference.item() == expected and full.prior_positions == 2
    assert full.root.item() == sum(current) / (sum(map(abs, current)) or 1)
    saved = full.snapshot(7)
    for cut in range(8):
        other = start(saved[:cut])
        if cut < 5:
            put(other, [100, prior[0], 100, prior[1], 100][cut:])
        if cut < 7:
            put(other, current[max(0, cut-5):])
        put(other, [100, 999], 1)
        assert other.prior_positions == 2 and other.root_positions == 2
        for a, b in zip(other.prior.tensors(), full.prior.tensors()):
            assert torch.equal(a, b)
        assert torch.equal(other.root, full.root)
        assert other.reference.item() == expected
    with pytest.raises(ValueError, match="inherited"):
        DevelopHistory(1, 8, "cpu", rooted=True, user_span=replace(span, inherited=((1, 6),)))


def test_accepted_slice_inside_a_long_premise():
    span = UserSpan(6, 8, b"x", inherited=((1, 5),))
    opts = dict(user_span=span, strategy_start=6, park=True, rooted=True)
    h = DevelopHistory(1, 8, "cpu", **opts)
    put(h, [99, 7, -1, 999], 3)
    resumed = DevelopHistory(1, 8, "cpu", prefix=h.snapshot(3), **opts)
    for obj in (h, resumed):
        put(obj, [-2, -1, 99])
        put(obj, [1, 1])
        assert obj.prior_positions == 4 and obj.reference.item() == pytest.approx(3/11)


def test_stream_chat_honours_role_change_and_user_reset(engine):
    rows = chat()
    def run(msgs, cache=True):
        event = list(engine.stream_chat(msgs, relation_mode="develop",
                     **dict(OPTIONS, use_session_cache=cache)))[-1]
        return event["metrics"]["relations"]["history"]
    cold = run(rows)
    assert cold["dialogue"]["mapping"] == "verified"
    assert cold["dialogue"]["inherited_positions"] == len("area=west")
    assert cold["dialogue"]["review"] == 1
    assert cold["user_return"]["user_positions"] == len(rows[-1]["content"])
    new = run(rows + [dict(role="assistant", content="Use my rule"),
                      dict(role="user", content="New task. Write a song.")])
    assert new["dialogue"]["link"] == "reset"
    assert new["dialogue"]["inherited_positions"] == new["dialogue"]["limited_contacts"] == 0
    engine.reset_session()
    assert run(rows[-1:])["dialogue"]["inherited"] == 0


def test_follow_up_uses_the_verified_cached_positions(engine, monkeypatch):
    opts = dict(OPTIONS, relation_mode="develop", max_new_tokens=2)
    msg = dict(role="user", content="A before B. C before B. Who was first?")
    answer = iter(engine.tokenizer("OK", add_special_tokens=False).input_ids)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_sample_next_token", lambda *a, **kw: next(answer))
        first = list(engine.stream_chat([msg], **opts))[-1]
    assert first["answer_text"] == "OK"
    seq = [msg, dict(role="assistant", content="OK"), dict(role="user", content="And last?")]
    warm = list(engine.stream_chat(seq, **opts))[-1]["metrics"]
    assert warm["cached_prefix_tokens"] > 0
    engine.reset_session()
    cold = list(engine.stream_chat(seq, **opts))[-1]["metrics"]
    for m in (warm, cold):
        d = m["relations"]["history"]["dialogue"]
        assert d["inherited"] == 2 and d["mapping"] == "verified"
        assert d["inherited_positions"] == len("A before B") + len("C before B")
