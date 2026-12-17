"""The question chooses a relation, preserving every possible occupant."""
from dataclasses import replace

import pytest

from quintessentia_cli.event_paths import cover
from quintessentia_cli.event_projection import project
from quintessentia_cli.event_read import parse
from quintessentia_cli.event_relation import Fact, Query, evaluate
from test_pause_resume import engine, OPTIONS
from test_witness_read import setup_runtime, EVENT, Q


def test_projection_keeps_order_inside_paths_and_returns_to_each_source():
    people = ("A", "B", "C")
    facts = (Fact(0,"J","A","C"), Fact(1,"J","B","C"), Fact(2,"J","B","C"),
             Fact(3,"L","B","A"))
    q = Query("J", "last", "C", modality="must")

    def get(query, revoked):
        rd = evaluate(people, facts, query, revoked=revoked)
        paths = cover(people, rd.support)
        focus = project(people, rd.support, paths, query)
        reverse = project(people, rd.support[::-1], paths[::-1], query)
        assert focus.render(False) == reverse.render(False)
        for name, ii in focus.groups:
            assert all(paths[i][-1] == name for i in ii)
        return focus

    full = get(q, ())
    assert full.groups == (("C", (0, 1)),)
    assert full.support == (("A","C",(0,)), ("B","C",(1,2)))
    assert get(q, (1,)).groups == full.groups
    open_view = get(q, (1,2))
    assert open_view.occupants == ("B", "C")
    assert get(replace(q, modality="can"), (1,2)) == open_view
    assert get(q, ()).groups == full.groups


def test_indirect_order_is_represented_in_both_readings_without_exposing_the_answer():
    people = ("P","Q","R")
    support = (("P","Q",(1,)), ("Q","R",(2,)))
    paths = cover(people, support)
    q = Query("J", "before", "R", "P", "can")
    first = project(people, support, paths, q)
    second = project(people, support, paths, replace(q, subject="P", other="R", modality="must"))
    assert first == second and first.occupants == ("P",)
    assert first.participants == ("P","R")
    assert all(word not in first.render(False).lower() for word in ("must","can","yes","no"))
    assert project(people, support, (("P","R","Q"),), q) is None
    assert project(people, support, (("P","R","R"),), q) is None
    assert project(people, support, paths, replace(q, modality="which")) is None
    assert project(people, support, (), q) is None


def test_missing_endpoint_declines_and_duplicate_witness_does_not_vote():
    q = Query("J", "first", "B", modality="can")
    p = ("A", "B", "C")
    edges = (("A","C",(1,)), ("B","C",(2,)))
    paths = cover(p, edges)
    assert project(p, edges, paths[:1], q) is None
    left = project(p, edges, paths, q)
    right = project(p, edges, paths + paths[:1], q)
    assert left.occupants == ("A","B")
    assert left.render(True) == right.render(True)
    assert left.groups != right.groups


@pytest.mark.parametrize("question", [Q, Q.replace("Must","Can")])
def test_local_view_returns_and_preserves_main_read(engine, monkeypatch, question):
    setup_runtime(engine)
    engine._retain_develop_transfer = True
    forced = engine.tokenizer("ok.abc",add_special_tokens=False).input_ids
    opts = dict(OPTIONS, relation_mode="develop", use_session_cache=False, temperature=0.)
    def run(active):
        engine._endpoint_develop_transfer = active
        traces = []
        def fixed(row, gen_history):
            h = engine._develop_history
            v = h.conditional
            traces.append((v.endpoint, row.detach().clone()))
            return forced[len(traces)-1]
        monkeypatch.setattr(engine, "_sample_next_token", fixed)
        answer = list(engine.stream_chat([dict(role="user",content=EVENT+question)], **opts))[-1]
        return traces,answer["metrics"]["relations"]["history"]
    ref, old = run(False)
    now, stats = run(True)
    assert stats["operator"] == "endpoint_centre_v19" and old["operator"] == "retained_centre_v17"
    local = stats["source_return"]["conditional"]
    assert local["endpoint"] == dict(used=True, occupants=2)
    assert "witness" not in local and now[0][0].occupants == ("A","C")
    assert not ref[0][1].equal(now[0][1])
    assert now[-1][0] is None and ref[-1][1].equal(now[-1][1])
    repeat, _ = run(False)
    assert all(x[1].equal(y[1]) for x,y in zip(ref,repeat))
