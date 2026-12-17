"""Separate closing the spelling from closing the task. No sampling mask."""
import pytest
import torch

from quintessentia_cli.source_review import Review, forks
from quintessentia_cli.conditional_read import Requirement
from test_conditional_read import configure
from test_pause_resume import engine, OPTIONS
from test_source_scope import Letters
from test_linked_sources import records


def stepwise(text, selected="Oak", other="Oak Court", limit=200):
    values = {selected, other}
    rows = records(earlier=other)
    r = Review("key", selected, values, rows, limit)
    literal = Requirement(Letters(), "key", values, {selected}, "assignment")
    trace = []
    for token in map(ord, text):
        if not r.advance(literal, token):
            break
        trace.append("local" if r.controls else "global")
    return r, literal, trace


@pytest.mark.parametrize("selected,other,action", [
    ("Oak", "Oak Court", "end"), ("Oak Court", "Oak", "extend"),
    ("Oak Court", "Oak Hill", "diverge"),
])
def test_direction_is_relative_to_the_question(selected, other, action):
    lead = "Regarding key Oak"
    v, d, trace = stepwise(lead, selected, other)
    assert trace == ["global"]*(len(lead)-1)+["local"]
    assert v.actions == (action,) and v.pivot == len(lead)
    assert d.status == ("outside",)*3
    assert "Oak" not in str(v.stats())
    assert forks(selected, [selected, selected]) == {}


@pytest.mark.parametrize("lead", [
    "Regarding port Oak", "Regarding port key Oak", "The keyword is Oak",
    "The key and key Oak", "The key. Oak", "Oak", "The key is not Oak",
    "The key=Oak", "Earlier key\nOak", "The key otherwise abc-Oak",
    "The key: Oak", "Earlier key? Oak", "A key if Oak", "Earlier Oak then key Oak",
])
def test_unbound_or_different_question_does_not_reopen(lead):
    r, _, _ = stepwise(lead)
    assert r.pivot is None


def test_lifetime_is_not_one_token_or_a_fixed_number_of_steps():
    lead = "Regarding key Oak"
    a, _, trace = stepwise(lead+" Crossing", "Oak Crossing", "Oak Crown")
    assert a.last == "spent" and a.pivot == len(lead)
    # Both completions admit space, C and r. The next 'o' still agrees.
    assert a.decisions == 5
    assert trace.count("local") == 5
    assert not a.ids and a.entry is None
    b, _, _ = stepwise(lead, limit=5)
    assert b.last=="budget" and b.pivot is None and not b.ids


def test_no_revival_when_literal_already_satisfied():
    v, direct, _ = stepwise("Oak then key Oak")
    assert direct.status == ("both", "complete", "outside")
    assert v.last == "literal_end" and v.pivot is None


def test_prefix_used_before_first_departure_is_preserved():
    v, _, _ = stepwise("key is Oak")
    assert v.actions == ("end",)


def test_reviewed_read_changes_only_the_discriminating_position(engine, monkeypatch):
    configure(engine)
    engine.speculator = None
    opts = dict(OPTIONS, relation_mode="develop", temperature=0., use_session_cache=False)
    msg = records(earlier="west cape", later="east")
    def run(text, enabled):
        engine._review_develop_transfer = enabled
        tokens = engine.tokenizer(text, add_special_tokens=False).input_ids
        seen = []
        def sample(row, gen_history):
            seen.append(row.detach().clone())
            return tokens[len(gen_history)]
        monkeypatch.setattr(engine, "_sample_next_token", sample)
        out = list(engine.stream_chat(msg, **dict(opts,max_new_tokens=len(tokens))))[-1]
        assert len(tokens) == len(text) == len(seen)
        assert engine.engine._develop_source_history is None
        return seen, out["metrics"]["relations"]["history"]
    for lead, fires in (("The key is west",True), ("The port is west",False), ("Done. The key is west",False)):
        text = lead+".ab"
        baseline, h0 = run(text, False)
        x, h = run(text, True)
        assert h0["operator"] == "conditional_centre_v10"
        assert h["operator"] == "review_centre_v11"
        info = h["source_return"]["conditional"]["review"]
        assert info["contact_after"] == (len(lead) if fires else None)
        assert [j for j,(u,v) in enumerate(zip(x,baseline)) if not torch.equal(u,v)] == ([len(lead)] if fires else [])


def test_pending_review_blocks_graph_capture():
    from types import SimpleNamespace as NS
    from src.dense_cudagraph_runner import RollingDenseGraphs
    h = NS(scope=NS(status="outside"), conditional=NS(phase="active"))
    runner = NS(unified=NS(_develop_history=h))
    assert RollingDenseGraphs.ensure(runner, None, 2, 3, 4, False) == (None, None)


@pytest.mark.parametrize("lead,allowed", [
    ("The user's bridge is ", True), ("The assistant's bridge is ", False),
    ("The bridge in the assistant record is ", False),
    ("В записи пользователя bridge указан как ", True),
    ("В записи ассистента bridge указан как ", False),
    ("The system says the bridge is ", False),
    ("The assistant and user call the bridge ", False),
    ("The bridge is ", True),
])
def test_stated_speaker_is_a_constraint_on_the_contact(lead, allowed):
    vals={"Cedar Point", "Cedar Point North"}
    msgs=[{"role":"user","content":"bridge=Cedar Point"},
          {"role":"assistant","content":"bridge=Cedar Point North"},
          {"role":"user","content":"What is the bridge?"}]
    for ambiguous in (False, True):
        if ambiguous:
            msgs.insert(0, {"role":"user","content":"bridge=Cedar Point North"})
        review=Review("bridge", "Cedar Point", vals, msgs, 256, {"user"})
        direct=Requirement(Letters(), "bridge", vals, {"Cedar Point"}, "unspecified")
        for c in lead+"Cedar Point":
            if not review.advance(direct, ord(c)):
                break
        assert (review.pivot is not None) == (allowed and (not ambiguous or lead=="The bridge is "))
        if review.pivot is None:
            assert review.last == "speaker_unresolved" and not review.ids
