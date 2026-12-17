from dataclasses import replace
from itertools import combinations, permutations

import pytest
import torch
from quintessentia_cli import common_read
from quintessentia_cli.common_action import Case, partition, place_cell
from quintessentia_cli.event_contact import inspect
from quintessentia_cli.event_paths import cover
from quintessentia_cli.event_relation import Query
from quintessentia_cli.runtime_config import GenerationCancelled
from src.source_attention import restrict_rows
from test_contact_read import Letters
from test_adjacent_read import run
from test_pause_resume import engine
from test_witness_read import EVENT, Q, setup_runtime


def test_an_action_per_history_is_not_a_common_action():
    rows = [Case(i, 'opaque', values) for i, values in enumerate(('ab','bc','ca'))]
    assert not partition([])
    for two in combinations(rows, 2):
        assert partition(two)[0].common
    for perm in permutations(rows):
        cell, = partition(perm)
        assert cell.possible == frozenset('abc')
        assert not cell.common
        assert set(cell.evidence('a')[0]) == {0, 2}
        assert cell.evidence('a')[1] == (1,)
    with pytest.raises(ValueError):
        partition(rows + rows)
    different = rows[:2] + [replace(rows[2], observed='visible')]
    assert [x.common for x in partition(different)] == [set('b'), set('ac')]
    assert not partition([Case(0, 1, ())])[0].possible
    assert partition(rows[:2] + [Case(5, 'opaque', 'ab')])[0].common == {'b'}


def build(subject=None, room=3000):
    people = tuple('ABCD')
    support = (('A','D',(1,)),)
    q = Query('S', 'first', subject, None, 'which' if subject is None else 'must')
    return common_read.assemble(Letters(), people, support, cover(people, support), q, 7, room, False)


def test_same_paths_different_observation_and_restriction():
    ids, v, link = build()
    assert len(link.parents) == 3 and len(link.evidence) == 1
    assert build(room=len(ids)-1) is None
    assert build(room=len(ids))[0] == ids
    assert build('D')[1].occupants == v.occupants
    assert not build('D')[2].evidence
    assert len(build('B')[2].parents)==2
    with pytest.raises(ValueError):
        replace(link, evidence=())
    with pytest.raises(ValueError):
        replace(link, evidence=(link.check,))
    pop = tuple("ABCD")
    q = Query("S", "first")
    support = (("A","D",(1,)),)
    proof = inspect(pop,support,cover(pop,support),q)
    assert place_cell(proof.projection,q).possible == set('ABC')
    assert not place_cell(proof.projection,q).common
    assert common_read.basis(replace(proof,changes=()),q) is None
    assert common_read.basis(replace(proof,images=('A',)),q) is None


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_return_scope_on_either_side_of_cut(device):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA')
    _,_,link = build()
    n=link.end
    allow=torch.ones((1,1,n,n),device=device,dtype=torch.bool).tril()
    allow[...,0]=False
    a,b=link.evidence[0]
    k,t=link.check
    for cut in {a, a+1, b, k+1, n}:
        got=allow.clone()
        for start,stop in ((0,cut),(cut,n)):
            edits=link.edits(start,stop-start)
            if edits:
                got[...,start:stop,:stop]=restrict_rows(allow[...,start:stop,:stop],
                            torch.empty((1,stop-start,1),device=device),start,edits)
        assert not got[...,0].any()
        for lo,hi in link.lower.sources+link.lower.targets:
            assert not got[...,a:b,lo:hi].any()
        for lo,hi in link.comparisons:
            assert got[...,a:b,lo:hi].all() and not got[...,k:t,lo:hi].any()
        assert got[...,k:t,a:b].all()
        assert link.evidence[0] in link.other


def test_common_action_is_local(engine,monkeypatch):
    setup_runtime(engine)
    engine._adjacent_develop_transfer=engine._contact_develop_transfer=True
    engine._common_develop_transfer=True
    out=run(engine)
    assert out['operator']=='common_centre_v22'
    common = out['source_return']['conditional']['common_action']
    assert common['used'] and common['scope'] in {'identity','set'}
    with monkeypatch.context() as m:
        m.setattr(common_read,'assemble',lambda *args:None)
        assert run(engine)['operator']=='contact_centre_v21'
    def stop(*args):
        raise GenerationCancelled("stop local observation")
    with monkeypatch.context() as m:
        m.setattr(common_read.CommonReturn,'edits',stop)
        with pytest.raises(GenerationCancelled):
            run(engine)
    assert not engine.engine._develop_source_history
    again = run(engine, EVENT+"Who must be last in round X? Answer in one word.")
    assert again['operator']=='common_centre_v22'
    assert again['source_return']['conditional']['common_action']['scope']=='identity'
    engine._common_develop_transfer=False
    assert run(engine)['operator']=='contact_centre_v21'


def test_reopen_from_actual_occurrences_without_assuming_exhaustive_rows():
    from quintessentia_cli.event_relation import Fact, evaluate
    people = tuple('ABCD')
    q = Query('E', 'first')
    f = Fact(7, 'E', 'A', 'B')
    g = Fact(8, 'E', 'B', 'C')
    h = Fact(9, 'E', 'A', 'D')
    # An occurrence in another event and a repeated condition are distinct.
    facts = (f, g, h, replace(g, origin=10), replace(h, origin=11, event='F'))

    def reopen(withdrawn):
        reading = evaluate(people, facts, q, revoked=withdrawn)
        support = reading.support
        _, view, binding = common_read.assemble(
            Letters(), people, support, cover(people, support), q, 0, 4096, False)
        cell = place_cell(view, q)
        assert cell.possible == set(reading.possible)
        assert bool(cell.common) == (not binding.evidence)
        return cell, view

    original, view = reopen([8, 9, 10])
    assert original.possible == set('ACD')
    both, _ = reopen([9])
    assert both.possible == set('AD')
    # The historical sample may contain no D-first witness with B before
    # C. Existence must be proved again, even if all former rows disagree.
    remaining, fresh = reopen([9, 10])
    assert remaining.possible == both.possible
    assert tuple('DABC') in fresh.paths
    assert all(row.index('B') < row.index('C') for row in fresh.paths)
    assert reopen([])[0].common == {'A'}
    assert reopen([9])[0].possible == set('AD')
    assert reopen([9, 8, 10])[1] == view


@pytest.mark.parametrize("russian", [False, True])
@pytest.mark.parametrize("mode", ["which", "must", "can"])
def test_question_sets_scope_before_the_choice(russian, mode):
    roster = tuple("ABCD")
    ask_name = mode == "which"
    q = Query("X", "first", None if ask_name else "B", None, mode)
    tok = Letters()
    for edges in (("AD",), ("AD", "CD", "BC"), ("AD", "BC", "AB")):
        support = tuple((a,b,(j,)) for j,(a,b) in enumerate(edges))
        ids, v, link = common_read.assemble(
            tok, roster, support, cover(roster, support), q, 0, 4096, russian)
        assert link.identification == ask_name
        text = tok.decode(ids)
        cell = place_cell(v, q)
        assert bool(link.evidence) == (ask_name and not cell.common)
        assert bool(link.comparisons) == (not cell.common)
        if link.evidence:
            assert len(v.paths) in (2,6)
            assert common_read.distinction(russian, paths=len(v.paths)) in text
            assert (common_read.distinction(russian) in text) == (len(v.paths)==2)
        else:
            assert common_read.distinction(russian) not in text
            assert common_read.distinction(russian, paths=6) not in text
        span = link.check
        hidden = {k for a,b,keys in link.edits(span[0], span[1]-span[0]) for k in keys}
        assert all((r in hidden) == ask_name for r in link.comparisons)
        assert not set(link.evidence).intersection(hidden)
        if not ask_name and link.comparisons:
            with pytest.raises(ValueError):
                replace(link, identification=True)
