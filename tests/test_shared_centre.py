"""Disjoint spans, causality and branch isolation of the experimental operator."""
import pytest
import torch

from quintessentia_cli.develop_root import UserSpan as Span
from src.develop_history import DevelopHistory
from src.shared_centre import depth, proposals, improvement, observe
from src.strategy_observer import StrategyObserver
from test_pause_resume import MESSAGES, OPTIONS


def user(start, end):
    return Span(start, end, b"test")


def rows(*values):
    return torch.tensor([values], dtype=torch.float32)


A, B, D = [.5, .5, 0.], [1., 0., 0.], [1., 1.25, 1.]


def run(history, moves, accept=None):
    history.begin(moves[0])
    ys = []
    for index, native in enumerate(moves[2:]):
        d, value = history.step(index, moves[index], moves[index+1],
                                torch.zeros_like(native), native)
        assert torch.equal(d, native)
        ys.append(value)
    history.commit(moves[0].size(1) if accept is None else accept)
    return torch.stack(ys)


def fresh(layers, n, **kwargs):
    return DevelopHistory(layers, n, "cpu", park=True, rooted=True, shared=True, **kwargs)


def test_identical_local_gains_different_relation_changes_next_action():
    # Keep even the current block and its inputs fixed at the next step.
    # At t=0 each individual forecast has gain 1 in both histories.
    a, b, d = rows(A), rows(B), rows(D)
    for old, expected in [(a, [.3125, .0625]), (b, [0., 0.])]:
        pair = proposals(old, b)
        assert [improvement(d, p).item() for p in pair[:2]] == [1., 1.]
        assert observe(d, pair).tolist() == [[*expected, 4.]]
    joint, copy = (fresh(1, 2, user_span=user(0, 1)) for _ in range(2))
    for h, old in [(joint, a), (copy, b)]:
        assert torch.equal(run(h, [old, b, d])[0], d)  # cold
    assert joint.root.item() == 1 and copy.root.item() == 0
    changed, same = (run(h, [a, b, d])[0] for h in (joint, copy))
    assert not torch.equal(changed, same)
    assert torch.equal(same, d)
    # An earlier supported relation cannot turn a duplicate into a second source.
    assert torch.equal(run(joint, [b, b, d])[0], d)


def test_same_individual_scores_two_distinct_valid_pairs_opposite_conditions():
    # Each directed read individually improves over abstention by 0.25.
    # The residual left by the first forecast has opposite alignment with
    # the novel component of the second. No duplicated source in either pair.
    b, d = rows(B), rows([.625, .125, -.059375])
    positive, negative = (fresh(1, 1, user_span=user(0, 1)) for _ in range(2))
    for h, a in [(positive, rows(A)), (negative, rows([.8, 0., .4]))]:
        for local in proposals(a, b)[:2]:
            assert improvement(d, local).item() == pytest.approx(.25)
        run(h, [a,b,d])
    assert positive.root.item() == pytest.approx(.5)
    assert negative.root.item() == pytest.approx(-.185546875)
    # Now even the incoming pair is identical. A harmful contribution
    # fails the native guard. A helpful one can change the same open row.
    assert not torch.equal(run(positive,[rows(A), b, d])[0], d)
    assert torch.equal(run(negative,[rows(A), b, d])[0], d)
    assert positive.transfer.item() != negative.transfer.item()


def test_zero_covariance_and_unobserved_contact_are_distinct():
    a,b = rows(A), rows(B)
    d = rows([1., 0., .25])
    assert observe(d, proposals(a,b)).tolist() == [[0., .0625, 4.]]
    assert observe(d, proposals(b,b)).tolist() == [[0., 0., 4.]]
    h = fresh(1, 2, user_span=user(0, 2))
    run(h,[rows(A,A),rows(B,B),torch.cat((d,rows(D)),1)])
    assert h.order.support.item() == 2
    assert h.transfer.count_nonzero().item() == 0


def test_agreement_can_lead_to_either_source_or_both_and_changes_forecast():
    # P=(1,0,0), Q=(.25,.25,0) for the A,B pair. At the collinear
    # contacts the two predictions coincide. No transverse correction there.
    h = fresh(1, 7, user_span=user(0, 7))
    h.observer = StrategyObserver(7)
    h.observer.bind(1, "cpu")
    older, newer = [0., 1., .5], [1., -1., .5]
    sequence = [D, older, D, newer, D, D, D]
    run(h, [rows(B,A,B,A,B,A,B), rows(*([B]*7)), rows(*sequence)])
    c = h.stats()["by_block"]["2"]["continuations"]["1"]
    assert c["after"] == "both" and c["samples"] == 4
    assert c["frequencies"] == dict(neither=0., older_only=.25, newer_only=.25, both=.5)
    assert h.order.transitions.sum().item() == 6  # each observed event counted once
    assert h.observer.report(0,0)["frames"][0]["joint"] == [
        dict(block=2, energy=0., outcome="both")]
    restored = fresh(1, 7, prefix=h.snapshot(7), user_span=user(0, 7))
    assert restored.stats()["by_block"]["2"]["continuations"]["1"] == c


def test_reordering_predecessors_changes_action_even_at_fixed_pooled_fit():
    # The only change is which condition preceded each earlier innovation.
    # Current forecasts, last agreement, and pooled scores are identical.
    agree, neither = D, [-1., -1., 0.]
    high, low = [1., .2, .5], [1., .05, .5]
    hs = [fresh(1, 6, user_span=user(0, 6)) for _ in range(2)]
    for h, ab in zip(hs, [(agree, neither), (neither, agree)]):
        run(h, [rows(B,A,B,A,B),rows(*([B]*5)),rows(ab[0],high,ab[1],low,agree)])
    assert torch.equal(hs[0].order.total, hs[1].order.total)
    assert torch.equal(hs[0].order.energy, hs[1].order.energy)
    results = [run(h,[rows(A),rows(B),rows(D)]) for h in hs]
    assert [h.transfer[0, 0].item() for h in hs] == pytest.approx([.8, .2])
    assert not torch.equal(*results)


def test_unobserved_does_not_link_nonadjacent_events():
    h = fresh(1, 3, user_span=user(0, 3))
    run(h,[rows(B,[0.,0.,0.],B), rows(B,B,B), rows(D,D,D)])
    c = h.stats()["by_block"]["2"]["continuations"]["1"]
    assert c == dict(after="both",samples=0,frequencies=None)


def test_order_and_magnitude_with_independent_euclidean_reference():
    gen = torch.Generator().manual_seed(142)
    a,b,d = torch.randn(3,1,83,8,generator=gen).double().unbind(0)
    p,q,r,known = proposals(a,b)
    assert known.all()
    expected = q - (q*b).sum(-1, True)/(b*b).sum(-1, True)*b
    torch.testing.assert_close(r, expected)
    assert not torch.equal(proposals(b,a)[2], r)
    loss = lambda f: (d-f).square().sum(-1)
    scores = observe(d, (p,q,r,known))
    for w in [-1., -.25, .75, 1.]:
        held_out = loss(p)-loss(p + w*expected)
        torch.testing.assert_close(2*w*scores[:,0]-w*w*scores[:,1], held_out.flatten())
    scaled = observe(3*d, proposals(3*a,3*b))
    torch.testing.assert_close(scaled[:,:2], 9*scores[:,:2])
    torch.testing.assert_close(scaled[:,2], scores[:,2])


def test_current_action_never_uses_its_own_outcome_as_prior():
    a,b,d = rows(A,A), rows(B,B), rows(D, D)
    for second in (D, [-3.,-4.,0.]):
        h = fresh(1, 2, user_span=user(0, 2))
        result = run(h, [a,b,rows(D,second)])
        assert h.transfer[0].tolist() == [0., 1.]
        assert torch.equal(result[0,0,0], d[0,0])
        assert torch.equal(result[0,0,1], torch.tensor(second)) == (second != D)
        assert h.order.support.item() == 2


def test_nested_span_is_a_new_question_and_changes_the_same_hidden_row():
    # At the first contact two moves reduce to the newer one (a repeat).
    # At the SECOND contact of block 5 the two span forecasts are A and B.
    h = fresh(3, 2, user_span=user(0, 1))
    m = [rows(a) for a in (A,A,B,B,D)]
    run(h, m)
    assert h.root[2].tolist() == [0.,1.]
    assert h.order.support[2].tolist() == [0,1]
    muted = fresh(3, 2, prefix=h.snapshot(1), user_span=user(0, 1))
    muted.root[2,1] = 0  # ablate exactly the common centre in the control
    actual, baseline = run(h, m), run(muted, m)
    assert torch.equal(actual[:-1], baseline[:-1])
    assert not torch.equal(actual[-1], baseline[-1])
    assert torch.equal(baseline[-1], rows(D))
    assert h.stats()["by_block"]["4"]["joint_actions"] == {"2": 1}


def test_prefix_replay_chunking_rejected_tail_and_scope_reset():
    layers, n = 11, 13
    gen = torch.Generator().manual_seed(277)
    moves = torch.randn(layers+2, 1, n, 16, generator=gen)
    span = user(0, 7)
    h = fresh(layers, n, user_span=span)
    h.observer = StrategyObserver(n, level=2)
    h.observer.bind(layers, "cpu")
    before = run(h, moves[:,:,:7], accept=7)
    prefix = h.snapshot(7)
    with pytest.raises(ValueError):
        DevelopHistory(layers,n,"cpu",prefix=prefix,rooted=True)
    bad = prefix.clone()
    bad[2,3,0] = 3
    with pytest.raises(ValueError,match="Invalid shared"):
        fresh(layers,n,prefix=bad,user_span=span)
    restored = fresh(layers,n,prefix=prefix,user_span=span)
    assert torch.equal(h.root,restored.root)
    for a,b in zip(h.order.tensors(),restored.order.tensors()):
        assert torch.equal(a,b)
    part = run(h, moves[:,:,7:], accept=3)
    control = run(restored, moves[:,:,7:10])
    torch.testing.assert_close(part[:,:,:3], control, rtol=0, atol=0)
    assert torch.equal(h.snapshot(10),restored.snapshot(10))
    assert h.observer.cursor == 10
    step = fresh(layers,n,user_span=span)
    sequential = torch.cat([run(step,moves[:,:,i:i+1]) for i in range(10)], dim=2)
    assert torch.equal(torch.cat([before, control], dim=2),sequential)
    assert torch.equal(step.snapshot(10),h.snapshot(10))
    reset = fresh(layers,n,prefix=h.snapshot(10),strategy_start=10,user_span=user(10,13))
    assert reset.order.support.sum().item() == 0
    assert torch.equal(run(reset,moves[:,:,10:]),
                       run(fresh(layers, n, user_span=user(0,3)),moves[:,:,10:]))
    assert not reset.shared.forest


@pytest.mark.parametrize("width", [1,2,3,4,5,9,17,30])
def test_depth_matches_each_adjacent_fold(width):
    h = fresh(width,1,user_span=user(0,1))
    run(h,torch.randn(width+2,1,1,5))
    assert h.shared.width == max(depth(i) for i in range(width))
    assert h.snapshot(1).shape == (1,width,1+17*h.shared.width)


@pytest.mark.parametrize("mode, operator", [("shared", "shared_centre_v6"),
                                           ("coupled", "coupled_centre_v7")])
def test_server_setting_pause_new_turn_and_original(tmp_path, monkeypatch, mode, operator):
    from test_cpu_independence import tiny_checkpoint
    from quintessentia_cli.unified_runtime import GenerationCancelled, QuintessentiaUnifiedEngine
    monkeypatch.setenv("QUINTESSENTIA_DEVELOP_TRANSFER", mode)
    monkeypatch.setenv("QUINTESSENTIA_HUD_TELEMETRY", str(tmp_path / "hud.json"))
    monkeypatch.setenv("QUINTESSENTIA_KV_DISK_DIR", str(tmp_path / "kv"))
    monkeypatch.setenv("QUINTESSENTIA_TOKEN_LEDGER_DIR", str(tmp_path / "ledger"))
    tiny_checkpoint(tmp_path)
    with QuintessentiaUnifiedEngine(tmp_path, device="cpu", weight_format="bf16",
            speculation="off", prefill_chunk_tokens=32, max_context_tokens=1024,
            verbose=False, enable_token_ledger=True) as engine:
        assert engine.relation_mode == "original"
        def stop():
            return getattr(getattr(engine, "_pause_point", None), "cursor", 0) >= 32
        def run_chat(mode, **opts):
            return list(engine.stream_chat(MESSAGES, relation_mode=mode, **opts, **OPTIONS))[-1]
        before = run_chat("original")
        with pytest.raises(GenerationCancelled):
            run_chat("develop", pause_id="shared", cancel_check=stop)
        cached = len(engine._paused_turn.cache.fed)
        assert cached >= 32
        continued = run_chat("develop", resume_id="shared", analysis_window=4)
        assert continued["metrics"]["cached_prefix_tokens"] == cached
        history = continued["metrics"]["relations"]["history"]
        assert history["operator"] == operator
        assert not history["fused_bf16_available"]
        engine.reset_session()
        assert continued["answer_text"] == run_chat("develop")["answer_text"]
        after = run_chat("original")
        assert after["metrics"]["cached_prefix_tokens"] == 0
        assert before["answer_text"] == after["answer_text"]
