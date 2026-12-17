"""Control the previous evidence without changing any current input or weight."""
import pytest
import torch

from src.develop_history import DevelopHistory, choose_rule, compare_moves, restore_votes
from src.develop_state import DevelopState
from test_pause_resume import engine, MESSAGES, OPTIONS
from quintessentia_cli.unified_runtime import GenerationCancelled


def sample(moves):
    y = torch.tensor([moves], dtype=torch.float32)
    a = torch.tensor([1., 0.]).expand_as(y)
    b = torch.tensor([1., 1.]).expand_as(y)
    return a, b, torch.zeros_like(y), y


def run(h, moves, keep=None):
    tensors = sample(moves)
    h.begin(tensors[-1])
    _, result = h.step(0, *tensors)
    h.commit(len(moves) if keep is None else keep)
    return result


def test_held_out_evidence_changes_next_move_then_can_be_revoked():
    # p=(1,1), q=(.5,0). A perfect match has no transverse correction.
    p, q, test = (1.,1.), (.5,0.), (.5,.1)
    first = DevelopHistory(1, 8, "cpu", park=True)
    second = DevelopHistory(1, 8, "cpu", park=True)
    run(first, [q, q])
    run(second, [p, p])
    before = first.snapshot(2)
    left, right = run(first, [test]), run(second, [test])
    assert not torch.equal(left, right)
    assert torch.equal(right, sample([test])[-1])
    assert torch.allclose(((left-right)*right).sum(), torch.tensor(0.), atol=1e-7)
    run(first, [p,p,p,p])
    assert torch.equal(run(first, [test]), right)
    assert torch.equal(before, first.snapshot(8)[:2])
    assert first.cursor == 8


def test_policy_compares_a_local_rule_to_advice_about_that_rule():
    # A peer favors q. The local predictor favors p. Peer trust is positive,
    # local trust negative. Change *only* previously measured second-order evidence.
    lower = torch.tensor([[1,1,0]], dtype=torch.int32)
    def apply(past, movement):
        return compare_moves(*sample([movement]), torch.tensor(past, dtype=torch.int32), lower)
    # An absent local reading cannot stand in for an actual preference for p.
    a, b = [-1,-1,0], [-1,-1,1]
    assert torch.equal(apply(a, (.5,.1))[1], sample([(.5,.1)])[-1])
    _, result, evidence, effects = apply(b, (.5,.1))
    assert not torch.equal(result, sample([(.5,.1)])[-1])
    # The same measured difference in squared errors reaches every depth.
    d = torch.tensor([.5, .1]).double()
    gap = ((d-1)**2).sum() - ((d-torch.tensor([.5,0.]))**2).sum()
    torch.testing.assert_close(evidence, gap.expand(1,3), rtol=0, atol=1e-14)
    # Levels 1 and 2 keep the local direction. Level 3 reverses it.
    assert effects.tolist() == [[True, True, True, False, False, True]]
    # A contrary outcome makes the same transfer lose its authority.
    _, _, contrary, _ = apply(b, (1.,1.))
    assert contrary.tolist() == [[-1.25,-1.25,-1.25]]
    revoked = (torch.tensor(b)+contrary[0]).tolist()
    assert torch.equal(apply(revoked, (.5,.1))[1], apply(a, (.5,.1))[1])
    # Current outcomes never choose their own rule.
    for future in (-1,0,1):
        assert choose_rule(torch.tensor([future]), torch.tensor(b), lower)[0].item()


def test_orthogonal_energy_cannot_erase_a_decisive_vote():
    # p=(1,1,0), q=(.5,0,0). Adding a large orthogonal component
    # preserves q's advantage of 1/4 over predicting no movement
    # and 1.25 over p.
    # Subtracting FP32 squared losses used to turn this into a tie.
    old = torch.tensor([[[1., 0., 0.]]])
    last = torch.tensor([[[1., 1., 0.]]])
    past = torch.zeros(3, dtype=torch.int32)
    lower = torch.zeros((1, 3), dtype=torch.int32)
    for energy in (0., 100_000.):
        actual = torch.tensor([[[.5, 0., energy]]])
        _, _, evidence, _ = compare_moves(old, last, old*0, actual, past, lower)
        assert evidence.tolist() == [[1.25, 0, 0]]


def test_chunking_rejected_suffix_and_branch_replay_are_causal():
    moves = [(.5,.1),(1.,.7),(.5,.2),(.4,.1),(.6,0.),(1.,1.),(0.,0.)]
    whole = DevelopHistory(1, 8, "cpu", park=True)
    expected = run(whole, moves)
    split = DevelopHistory(1, 4, "cpu", park=True)
    # A draft proposed the opposite suffix, which the verifier rejected.
    head = run(split, moves[:2]+[(1.,1.)]*2, keep=2)
    assert torch.equal(split.snapshot(2), whole.snapshot(7)[:2])
    tail = torch.cat([run(split, [row]) for row in moves[2:]], 1)
    assert torch.equal(torch.cat([head[:,:2], tail],1), expected)
    assert torch.equal(split.snapshot(7), whole.snapshot(7))
    restored = DevelopHistory(1, 8, "cpu", prefix=whole.snapshot(7)[:2], park=True)
    assert torch.equal(run(restored, moves[2:]), expected[:,2:])
    assert torch.equal(restored.state, whole.state)
    with pytest.raises(ValueError):
        restored.snapshot(6)


def test_scale_permutation_and_absent_information():
    xs = sample([(.5,.1),(.7,.3),(1.,1.)])
    state = torch.tensor([1,1,1], dtype=torch.int32)
    lower = torch.zeros(3,3,dtype=torch.int32)
    _, a, votes, _ = compare_moves(*xs, state, lower)
    _, b, rotated, _ = compare_moves(*(x.flip(-1)*2 for x in xs), state, lower)
    # The action is covariant, and the margin has units of squared motion.
    assert torch.equal(4*votes, rotated)
    torch.testing.assert_close(a.flip(-1)*2, b)
    for old in [xs[0]*0, xs[0]*float('nan')]:
        _, b, votes, _ = compare_moves(old,*xs[1:],state,lower)
        assert torch.equal(b,xs[-1]) and not votes.any()


def test_real_decoder_before_head_across_new_participants_and_clean_restart():
    from transformers import LlamaConfig, AutoModelForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22)
        model = AutoModelForCausalLM.from_config(LlamaConfig(
            vocab_size=259, hidden_size=64, intermediate_size=128, num_hidden_layers=10,
            num_attention_heads=2, num_key_value_heads=2)).eval()
        prompt = torch.randint(1,255,(1,256))
        probe = torch.tensor([[257,258]])
    @torch.no_grad()
    def execute(ids, prefix=None):
        state = DevelopState(model)
        state.enable_history(256, "cpu", park=True, prefix=prefix)
        state.install()
        readings = []
        handle = model.lm_head.register_forward_pre_hook(lambda m,a: readings.append(a[0].clone()))
        try:
            out = model(input_ids=ids).logits
            h = state.history
            h.commit(ids.shape[1])
            return h.snapshot(h.cursor), readings[0], out
        finally:
            handle.remove()
            state.close()
    evidence, _, _ = execute(prompt)
    _, support = restore_votes(evidence, 8)
    assert support[:,0].sum() and support[:,1].sum()
    _, original, logits = execute(probe)
    _, learned, changed = execute(probe, evidence)
    assert not torch.equal(original, learned)
    assert not torch.equal(logits, changed)
    assert torch.equal(execute(probe)[1], original)


def test_nonuniform_tree_is_independent_of_chunk_boundaries_and_restores_every_depth():
    # Eight eligible blocks, repeated forecasts in opposing directions.
    # Preserve the whole causal cone across arbitrary prefill cuts.
    gen = torch.Generator().manual_seed(120)
    moves = torch.where(torch.randint(0, 2, (8, 63, 1), generator=gen).bool(),
                        torch.tensor([.5, .1]), torch.tensor([1., .7]))

    def process(h, start, end):
        rows = []
        for index, seq in enumerate(moves):
            x = sample(seq[start:end].tolist())
            if not index:
                h.begin(x[-1])
            rows.append(h.step(index, *x)[1])
        h.commit(end-start)
        return torch.cat(rows)

    full = DevelopHistory(8, 63, "cpu", park=True)
    result = process(full, 0, 63)
    split = DevelopHistory(8, 40, "cpu", park=True)
    first = process(split, 0, 7)
    second = process(split, 7, 23)
    restored = DevelopHistory(8, 40, "cpu", prefix=split.snapshot(23), park=True)
    last = process(restored, 23, 63)
    assert torch.equal(result, torch.cat((first, second, last), dim=1))
    assert torch.equal(restored.snapshot(63), full.snapshot(63))
    assert torch.equal(restored.state, full.state)
    assert torch.equal(restored.support, full.support)
    assert not full.support.triu(1).any()
    assert (full.support[:, 1:] <= full.support[:, :-1]).all()
    assert full.support[:, 3:].sum() > 0
    assert full.stats()["bytes_per_position"] == 80  # 8 blocks × (2 sign bytes + 8 magnitude)


def test_outside_opinion_and_next_review_can_reverse_the_same_action():
    # Each extra reading can resolve the very same lower-level dispute.
    history = torch.tensor([-1, -1, -1, -1, -1])
    peers = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.int32)
    for actual in (-1, 0, 1):
        base, rows, _ = choose_rule(torch.tensor([actual]), history, peers)
        changed, _, _ = choose_rule(torch.tensor([actual]), -history, -peers)
        assert not base and changed
        assert rows[0, -1] == actual
        for level in range(1, 5):
            intervention = history.clone()
            intervention[level] = 1
            selected, _, _ = choose_rule(torch.tensor([actual]), intervention, peers)
            assert selected
    tie = torch.zeros(5, dtype=torch.int32)
    external = torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.int32)
    assert choose_rule(torch.tensor([0]), tie, external)[0].item()
    external[0, -1] = -1
    # There was no dispute at the first level. Later readings cannot
    # substitute an unobserved opposite choice.
    choice, evidence, _ = choose_rule(torch.tensor([-1]), tie, external)
    assert choice.item() and evidence.tolist() == [[-1, 0, 0, 0, 0]]
    external[0, 0] = -1
    assert not choose_rule(torch.tensor([0]), tie, external)[0].item()


def test_new_question_drops_old_direction_order_and_strength_but_keeps_kv_coordinates():
    outputs = []
    for previous in ([(.5, .1)] * 8, [(1., 1.)] * 8):
        prior = DevelopHistory(1, 8, "cpu", park=True)
        run(prior, previous)
        archive = prior.snapshot(8)
        current = DevelopHistory(1, 8, "cpu", prefix=archive, strategy_start=8, park=True)
        assert current.cursor == 8 and current.restored == 0
        assert not any(x.any() for x in current.order.tensors())
        outputs.append(run(current, [(.5, .1), (1., .7)]))
        assert torch.equal(archive, current.snapshot(10)[:8])
        paused = DevelopHistory(1, 8, "cpu", prefix=current.snapshot(10), strategy_start=8)
        assert paused.restored == 2
        for a, b in zip(current.order.tensors(), paused.order.tensors()):
            assert torch.equal(a, b)
    assert torch.equal(*outputs)


def test_pause_inside_context_replays_only_this_request_then_clears_all_levels():
    old = DevelopHistory(1, 8, "cpu", park=True)
    run(old, [(1., 1.)] * 3)
    replay = DevelopHistory(1, 8, "cpu", prefix=old.snapshot(3), strategy_start=7, park=True)
    run(replay, [(.5, .1)] * 2)
    paused = DevelopHistory(1, 8, "cpu", prefix=replay.snapshot(5), strategy_start=7,
                            replay_from=replay.replay_from, park=True)
    assert paused.restored == 2
    assert torch.equal(paused.state, replay.state)
    with pytest.raises(ValueError, match="boundary"):
        paused.commit(3)
    run(paused, [(1., 1.)] * 2)
    assert paused.cursor == 7
    assert not any(x.any() for x in (*paused.order.tensors(), paused.counts))
    assert torch.equal(run(paused, [(.5, .1)]), run(DevelopHistory(1, 8, "cpu"), [(.5, .1)]))


def test_new_request_resets_both_warm_and_replayed_history(engine, monkeypatch):
    options = dict(OPTIONS, relation_mode="develop", seed=602)
    answer = list(engine.stream_chat(MESSAGES, **options))[-1]["answer_text"]
    messages = MESSAGES + [dict(role="assistant", content=answer),
                           dict(role="user", content="Reverse that rule. " * 4)]
    observed = []
    begin = DevelopHistory.begin
    def capture(h, y):
        if h.cursor == h.strategy_start:
            observed.append((h.cursor, [bool(x.any()) for x in h.order.tensors()]))
        return begin(h, y)
    monkeypatch.setattr(DevelopHistory, "begin", capture)
    for reuse in (True, False):
        options["use_session_cache"] = reuse
        end = list(engine.stream_chat(messages, **options))[-1]["metrics"]
        h = end["relations"]["history"]
        assert (h["cached_positions"] > 0) == reuse
        assert h["cached_positions"] == end["cached_prefix_tokens"]
        assert h["restored_positions"] == 0
        assert 0 < h["strategy_start"] < end["prompt_tokens"] - 1
        assert observed == [(h["strategy_start"], [False]*6)]
        observed.clear()
        engine.reset_session()


def test_second_question_pause_keeps_its_votes_only(engine):
    options = dict(OPTIONS, relation_mode="develop", seed=602)
    answer = list(engine.stream_chat(MESSAGES, **options))[-1]["answer_text"]
    messages = MESSAGES + [dict(role="assistant", content=answer),
                           dict(role="user", content="Reverse that rule. " * 5)]
    def cancel():
        h = getattr(engine, "_develop_history", None)
        return h is not None and h.cursor >= h.strategy_start+32
    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(messages, pause_id="second", cancel_check=cancel, **options))
    cache = engine._paused_turn.cache
    start, cached = cache.develop_start, len(cache.fed)
    assert 0 < start < cached
    end = list(engine.stream_chat(messages, resume_id="second", **options))[-1]["metrics"]
    h = end["relations"]["history"]
    assert h["strategy_start"] == start
    assert h["cached_positions"] == cached
    assert h["restored_positions"] == cached-start


def test_pause_restores_only_verified_history_and_mode(engine):
    options = dict(OPTIONS, relation_mode="develop")
    def after_user_chunk():
        h = getattr(engine, "_develop_history", None)
        return h is not None and h.cursor >= h.strategy_start + 32
    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(MESSAGES, pause_id="step",
             cancel_check=after_user_chunk, **options))
    cache = engine._paused_turn.cache
    prefix = cache.develop_prefix.clone()
    assert len(prefix) == len(cache.fed) == cache.develop_start + 32
    assert engine._develop_history is None
    end = list(engine.stream_chat(MESSAGES,resume_id="step",**options))[-1]
    stats = end["metrics"]["relations"]["history"]
    assert stats["restored_positions"] == 32
    assert stats["committed_positions"] + len(prefix) == len(engine.session.fed)
    assert torch.equal(prefix,engine.session.develop_prefix[:len(prefix)])
    assert engine._develop_history is None
    if engine.session.can_truncate_parked_prefix():
        assert engine.session.truncate_parked_prefix(17)
        assert torch.equal(prefix[:17],engine.session.develop_prefix)
    engine.reset_session()
    assert engine.session.develop_prefix is None
    end = list(engine.stream_chat(MESSAGES,**options))[-1]
    assert end["metrics"]["relations"]["history"]["restored_positions"] == 0


def test_automatic_pause_reuse_cannot_cross_modes(engine):
    with pytest.raises(GenerationCancelled):
        list(engine.stream_chat(MESSAGES, pause_id="dev", relation_mode="develop",
             cancel_check=lambda: getattr(getattr(engine, "_pause_point", None), "cursor", 0) >= 32, **OPTIONS))
    output = list(engine.stream_chat(MESSAGES,relation_mode="original",**OPTIONS))[-1]
    assert output["metrics"]["cached_prefix_tokens"] == 0
    assert engine.session.develop_prefix is None
    assert engine._paused_turn is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n,width", [(1, 63), (4, 4096), (8, 257)])
def test_fused_bf16_matches_reference_and_graph_replay(n, width):
    gen = torch.Generator().manual_seed(813)
    def inputs():
        return [torch.randn((1,n,width), generator=gen).to("cuda",dtype=dt)
                for dt in (torch.float32,torch.float32,torch.bfloat16,torch.bfloat16)]
    values = inputs()
    stream = torch.cuda.Stream()
    h = DevelopHistory(1, n, "cuda", park=True)
    assert h.kernel is not None, h.kernel_error
    h.order.commit_(torch.ones((1,1,1), device="cuda", dtype=torch.int32))
    def body():
        h.begin(values[-1])
        h.lower.fill_(-1)
        return h.step(0,*values)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        d, result = body()
    for _ in range(3):
        for dest, src in zip(values, inputs()):
            dest.copy_(src)
        expected = compare_moves(*values, h.order[0], torch.full_like(h.lower,-1))
        graph.replay()
        torch.testing.assert_close(d, expected[0])
        torch.testing.assert_close(result.float(),expected[1].float(),rtol=.008,atol=1.e-5)
        assert torch.equal(h.stage[0,:,:1], expected[2].sign())
        torch.testing.assert_close(h.strength[0], expected[2][:,0].abs(), rtol=1e-12, atol=1e-12)
        assert torch.equal(h.stage[0,:,1:], expected[3])
        h.commit(1)
    assert h.cursor == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bounded,rooted,n", [(False,False,4), (True,False,4),
                                              (False,True,4), (False,True,128)])
def test_graph_and_tensor_agree_on_verified_history_after_partial_acceptance(bounded,rooted,n):
    # Deterministic BF16 movements with near-ties. Vary the kept prefix of
    # every four-row draft, then restore the snapshot into a fresh reader.
    layers, width = 8, 4096
    gen = torch.Generator(device="cuda").manual_seed(821)
    values = torch.empty((layers+1, 1, n, width), device="cuda", dtype=torch.bfloat16)

    def fill():
        samples = torch.randn(values.shape, device="cuda", generator=gen)
        values.copy_((samples * .01).cumsum(0).bfloat16())

    def execute(h):
        h.begin(values[0])
        old, last = values[0].float(), values[1].float()
        outputs = []
        for i in range(layers):
            delta, result = h.step(i, old, last, values[i], values[i+1])
            outputs.append(result)
            old, last = last, delta
        return torch.cat(outputs)

    fill()
    fused = DevelopHistory(layers, n, "cuda", park=True, bounded_transfer=bounded, rooted=rooted)
    tensor = DevelopHistory(layers, n, "cuda", park=True, bounded_transfer=bounded, rooted=rooted)
    assert fused.kernel is not None, fused.kernel_error
    tensor.kernel = None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            execute(fused)
            execute(tensor)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = execute(fused)
    for tick in range(104 if n == 4 else 5):
        fill()
        if rooted:
            # The replay must read the current root, not a captured host value.
            roots = torch.randint(-3,4,(layers,layers),device="cuda",generator=gen).double()/3
            for h in (tensor, fused):
                h.root.copy_(roots)
        expected = execute(tensor)
        graph.replay()
        assert torch.equal(actual, expected), tick
        if rooted:
            assert torch.equal(fused.trace, tensor.trace), tick
        assert torch.equal(fused.stage, tensor.stage), tick
        assert torch.equal(fused.transfer, tensor.transfer), tick
        keep = tick % n + 1 if n == 4 else (1, 128, 17, 113, 1)[tick]
        fused.commit(keep)
        tensor.commit(keep)
    prefix = fused.snapshot(260)
    if rooted:
        assert torch.equal(fused.contacts,tensor.contacts)
        assert fused.contacts[1].sum() > 0
    assert torch.equal(prefix, tensor.snapshot(260))
    restored = DevelopHistory(layers, n, "cuda", prefix=prefix, bounded_transfer=bounded)
    assert torch.equal(restored.state, tensor.state)
    for restart, fast, reference in zip(restored.order.tensors(), fused.order.tensors(),
                                        tensor.order.tensors()):
        assert torch.equal(restart, reference) and torch.equal(fast, reference)
