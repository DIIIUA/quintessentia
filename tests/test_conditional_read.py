"""A temporary restriction may change the next choice, never rewrite history."""
import pytest
import torch

from quintessentia_cli.conditional_read import Requirement, presentation
from test_linked_sources import records
from test_pause_resume import engine, OPTIONS
from test_source_scope import Letters


@pytest.mark.parametrize("value,eligible,end,states", [
    ("go", "go", 2, ("both", "complete", "complete")),
    ("gone", "gone", 4, ("complete", "complete", "complete")),
    ("X", "go", 1, ("outside", "outside", "outside")),
])
def test_distinct_requirements(value, eligible, end, states):
    r = Requirement(Letters(), "key", {"gone", "go"}, {eligible}, "plain")
    for i, ch in enumerate(value):
        assert r.advance(ord(ch)) == (i+1 < end)
    assert r.closed == end and r.status == states
    assert not r.ids and not r.advance(0)


def test_ambiguous_assignment_and_unexpected_presentation():
    for form, more in [("plain", False), ("assignment", True), ("unspecified", True)]:
        r = Requirement(Letters(), "key", {"key", "out"}, {"key"}, form)
        assert [r.advance(ord(c)) for c in "key"] == [True, True, more]
    r = Requirement(Letters(), "key", {"abc", "go"}, {"abc"}, "assignment")
    assert r.advance(ord("a"))
    assert r.status == ("open", "open", "outside")
    assert presentation([dict(role="system",content="Return only the value.")]) == "plain"


def configure(eng):
    for key in ("rooted", "shared", "coupled", "linked", "scoped", "conditional"):
        setattr(eng, f"_{key}_develop_transfer", True)


def test_committed_branch_rejoins_global_at_boundary(engine, monkeypatch):
    configure(engine)
    engine.speculator = None
    opts = dict(OPTIONS, relation_mode="develop", temperature=0., use_session_cache=False)
    ids = engine.tokenizer("west and east", add_special_tokens=False).input_ids
    def trial(active):
        engine._conditional_develop_transfer = active
        values = []
        def force(row, gen_history):
            values.append(row.detach().clone())
            return ids[len(gen_history)]
        monkeypatch.setattr(engine, "_sample_next_token", force)
        out = list(engine.stream_chat(records(), **opts))[-1]
        assert engine.engine._develop_source_history is None
        return values, out["metrics"]["relations"]["history"]
    ref, _ = trial(False)
    now, h = trial(True)
    assert h["operator"] == "conditional_centre_v10", h["source_return"]
    result = h["source_return"]["conditional"]
    assert result["closed_after"] == 4 and result["phase"] == "returned"
    assert result["projected"] > 0
    assert len(now) == len(ref) == 6
    assert all(not torch.equal(x, y) for x,y in zip(now[:4], ref[:4]))
    assert all(torch.equal(x, y) for x,y in zip(now[4:], ref[4:]))


def test_no_conditional_session(engine):
    configure(engine)
    out = list(engine.stream_chat(records(), relation_mode="develop", **OPTIONS))[-1]
    h = out["metrics"]["relations"]["history"]
    assert h["operator"] == "scoped_centre_v9"
    assert "conditional" not in h["source_return"]


def test_conditional_projection_is_local_and_position_preserving():
    from quintessentia_cli.conditional_read import ConditionalRead
    v = ConditionalRead(None, ((2, 5), (8, 10)))
    x = torch.arange(24).view(1, 12, 2)
    expected = x.clone()
    expected[:, 2:5] = 0
    expected[:, 8:10] = 0
    actual = torch.cat([v.project(i, x[:, i:i+3]) for i in range(0, 12, 3)], 1)
    assert torch.equal(x, torch.arange(24).view(1, 12, 2))
    assert torch.equal(actual, expected)
    assert v.projected == 5


@pytest.mark.parametrize("reason", ["managed_cache", "insufficient_budget", "internal_cache", "per_layer_input"])
def test_unavailable_secondary_state_cannot_claim_a_read(reason):
    from types import SimpleNamespace as NS
    from quintessentia_cli.conditional_read import ConditionalRead
    inner = NS()
    if reason == "internal_cache":
        inner._setup_cache = lambda: None
    if reason == "per_layer_input":
        inner.hidden_size_per_layer_input = 1
    history = NS(shared=NS(), state=torch.ones(2))
    e = NS(device=torch.device("cuda"), model=NS(model=inner))
    v = ConditionalRead(None, ())
    v.room, v.extra = 10, 4
    v.prepare(NS(engine=e, _develop_history=history), reason=="managed_cache")
    assert v.phase == reason and v.calls == 0 and v.local is v.cache is None


def test_early_close_and_new_question(engine):
    configure(engine)
    engine.speculator = None
    opts = dict(OPTIONS, relation_mode="develop", temperature=0., use_session_cache=False)
    pending = engine.stream_chat(records(), **opts)
    for part in pending:
        if part.get("tokens", 0):
            break
    v = engine._develop_history.conditional
    assert v.calls > 0
    pending.close()
    assert v.phase == "disposed" and v.local is v.cache is None
    assert engine.engine._develop_source_history is None
    ambiguous = records(rule="Use only the user record.")
    result = list(engine.stream_chat(ambiguous, **opts))[-1]
    h = result["metrics"]["relations"]["history"]
    assert h["operator"] == "scoped_centre_v9"
    assert "conditional" not in h["source_return"]


@pytest.mark.parametrize("fatal", [True, False])
def test_local_failure_preserves_runtime_contract(engine, monkeypatch, fatal):
    from quintessentia_cli.conditional_read import ConditionalRead
    from quintessentia_cli.runtime_config import GenerationCancelled
    configure(engine)
    engine.speculator = None
    opts = dict(OPTIONS, relation_mode="develop", temperature=0., use_session_cache=False)
    views = []
    def interrupted(view, start, x):
        views.append(view)
        if not fatal:
            raise GenerationCancelled("prefill", "interrupt local read")
        raise RuntimeError("interrupt local read")
    with monkeypatch.context() as ctx:
        ctx.setattr(ConditionalRead, "project", interrupted)
        with pytest.raises(RuntimeError if fatal else GenerationCancelled, match="interrupt local read"):
            list(engine.stream_chat(records(), **opts))
    assert len(views) == 1
    v = views[0]
    assert v.phase == "disposed" and v.local is None and v.cache is None
    assert engine.engine._develop_source_history is None
    assert getattr(engine.engine, "_auxiliary_depth", 0) == 0
    if fatal:
        # Even a temporary forward may have put the ring in an unsafe state.
        assert engine.engine._failed
        with pytest.raises(RuntimeError, match="Model is closed or failed"):
            list(engine.stream_chat(records(), **opts))
        return
    assert not getattr(engine.engine, "_failed", False)
    now = list(engine.stream_chat(records(), **opts))[-1]
    assert now["metrics"]["relations"]["history"]["operator"] == "conditional_centre_v10"


def test_incomplete_character_and_decode_failure_release():
    class Split:
        def decode(self, ids, **kwargs):
            if len(ids) == 1:
                return "\ufffd"
            raise UnicodeError()
    r = Requirement(Split(), "x", {"ж", "я"}, {"я"}, "unspecified")
    assert r.advance(1) and r.status == ("pending",)*3
    assert not r.advance(2) and r.status == ("unknown",)*3
    assert r.closed == 2 and not r.ids
