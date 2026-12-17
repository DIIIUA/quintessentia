from dataclasses import replace

import pytest
import torch

from quintessentia_cli import common_read, directed_read, grounded_read as gr
from quintessentia_cli.event_paths import cover
from quintessentia_cli.event_read import parse
from quintessentia_cli.event_relation import evaluate
from quintessentia_cli.runtime_config import GenerationCancelled
from src.source_attention import restrict_rows
from test_adjacent_read import run
from test_contact_read import Letters
from test_pause_resume import engine
from test_witness_read import EVENT, Q, setup_runtime


BASE = "Participants: A, B, C, D. No ties. "
FACTS = ("In round X, A before B. Again, In round X, A before B. "
         "In round Y, D before B. In round X, C before B. ")
ASK = "Can B be first in round X? Answer in one word."


def prepare(question=ASK, facts=FACTS, ru=False):
    task = parse(BASE + facts + question)
    k = evaluate(task.people, task.facts, task.query)
    paths = cover(task.people, k.support)
    tok = Letters()
    start = 32
    old = common_read.assemble(tok, task.people, k.support, paths, task.query, start, 9000, ru)
    ids, view, link = old
    link = directed_read.bind(tok, old, task.query, start, ru) or link
    spans = tuple((i*3+1, i*3+3) for i in range(len(task.facts)))
    return tok, task, spans, ids, view, link, start, 9000, ru


def test_multiple_obstacles_with_duplicate_and_foreign_event():
    args = prepare()
    _, conn = gr.bind(*args)
    assert conn.focus == (1,)
    assert not conn.grounds[1].witnesses
    assert conn.grounds[1].obstacles == (("A", "B", (0, 1)), ("C", "B", (3,)))
    assert all(bool(x.witnesses) != bool(x.obstacles) for x in conn.grounds)
    mask = next(keys for a, b, keys in conn.local(0, conn.end) if a == conn.rows[1][0])
    assert [x in mask for x in conn.facts] == [False, True, True, False]
    for keep in ("In round X, A before B. ", "In round X, C before B. "):
        other = gr.bind(*prepare(facts=keep))[1]
        assert other.grounds[1].obstacles
    opened = gr.bind(*prepare(facts="In round X, B before A. In round Y, C before B. "))[1]
    assert opened.grounds[1].witnesses and not opened.grounds[1].obstacles


def test_indirect_before_keeps_both_paths():
    prefix = "In round X, A before C. In round X, A before D. "
    facts = prefix + "In round X, C before B. In round X, D before B. "
    question = "Must B be before A in round X? Answer in one word."
    link = gr.bind(*prepare(question, facts))[1]
    assert {e[2][0] for e in link.grounds[1].obstacles} == set(range(4))
    assert link.focus == (0,)
    assert gr.bind(*prepare(question, prefix))[1].grounds[1].witnesses


def test_verified_addresses_and_no_partial_prefix():
    tok, task, spans, ids, view, link, start, room, ru = prepare()
    def attempt(**changes):
        kwargs = dict(tokenizer=tok, task=task, spans=spans, ids=ids, view=view,
                      link=link, start=start, room=room, russian=ru)
        return gr.bind(**dict(kwargs, **changes))
    whole, contact = attempt()
    assert attempt(room=len(whole)-1) is None
    assert attempt(room=len(whole)) == (whole, contact)
    assert attempt(start=start+1) is None
    assert attempt(spans=spans[::-1]) is None
    assert attempt(view=replace(view, event="Y")) is None
    assert attempt(view=replace(view, support=view.support[:1])) is None
    assert attempt(view=replace(view, groups=view.groups[:1])) is None
    assert attempt(task=replace(task, facts=task.facts[::-1])) is None
    assert whole[contact.previous.check[0]-start:] == ids[link.check[0]-start:]
    assert whole[:link.check[0]-start] == ids[:link.check[0]-start]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bool, torch.float32])
@pytest.mark.parametrize("query,focus", [
    (ASK, (1,)),
    (ASK.replace("Can", "Must"), (0, 2, 3)),
    ("Who must be last in round X? Answer in one word.", (0, 1, 2, 3)),
    ("Can A be before C in round X? Answer in one word.", (0,)),
])
def test_restrictions_follow_actual_query_across_chunks(device, dtype, query, focus):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    _, conn = gr.bind(*prepare(query, ru=True))
    assert conn.focus == focus
    n = conn.end
    hidden = torch.zeros((1,n,1), device=device)
    allowed = torch.ones((1,1,n,n), dtype=torch.bool, device=device).tril()
    allowed[..., 0] = False
    mask = allowed.clone() if dtype == torch.bool else torch.zeros_like(
        allowed, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)
    before = mask.clone()
    full = restrict_rows(mask, hidden, 0, conn.edits(0,n))
    partial = before.clone()
    for a in range(0,n,13):
        b = min(n,a+13)
        edits = conn.edits(a,b-a)
        if edits:
            partial[..., a:b, :b] = restrict_rows(mask[..., a:b, :b], hidden[:,a:b], a, edits)
    assert torch.equal(full,partial) and torch.equal(mask,before)
    keep = (full if dtype == torch.bool else full == 0)
    assert not (keep & ~allowed).any()
    x,y = conn.previous.check
    visible = keep[0,0].cpu()
    for i,(a,b) in enumerate(conn.rows):
        assert bool(visible[x:y,a:b].all()) == (i in focus)
        assert bool(visible[x:y,a:b].any()) == (i in focus)
        assert (a,b) in conn.other
        for j,(lo,hi) in enumerate(conn.previous.lower.targets):
            assert bool(visible[a:b,lo:hi].all()) == (j in conn.grounds[i].witnesses)


def test_operation_and_release(engine, monkeypatch):
    setup_runtime(engine)
    engine._adjacent_develop_transfer = engine._contact_develop_transfer = True
    engine._common_develop_transfer = engine._directed_develop_transfer = True
    engine._grounded_develop_transfer = True
    out = run(engine, EVENT+Q)
    assert out["operator"] == "grounded_centre_v24"
    assert out["source_return"]["conditional"]["grounds"] == dict(used=True, hypotheses=2)
    with monkeypatch.context() as m:
        from quintessentia_cli import event_read
        attach = event_read.attach
        def limit(history, tokenizer, messages, prompt, *, path_room, **modes):
            assert modes["grounded"] and modes["directed"] and path_room > 1
            return attach(history, tokenizer, messages, prompt, path_room=1, **modes)
        m.setattr(event_read, "attach", limit)
        short = run(engine)
        assert short["operator"] == "successor_centre_v14"
        assert "conditional" not in short["source_return"]
    with monkeypatch.context() as m:
        m.setattr(gr, "bind", lambda *args: None)
        assert run(engine)["operator"] == "directed_centre_v23"
    def stop(*args):
        raise GenerationCancelled("stop")
    with monkeypatch.context() as m:
        m.setattr(gr.Grounded, "local", stop)
        with pytest.raises(GenerationCancelled):
            run(engine)
    assert not engine.engine._develop_source_history
    assert run(engine, EVENT+"Can B be first in round X? Answer in one word.")["operator"] == "grounded_centre_v24"
    engine._grounded_develop_transfer = False
    assert run(engine, EVENT+"Can B be first in round X? Answer in one word.")["operator"] == "common_centre_v22"
