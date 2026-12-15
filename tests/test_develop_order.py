"""Direction must survive a change of scale, a chunk cut and a verifier rollback."""
from itertools import product

import torch

from src.develop_history import OrderedVotes, DevelopHistory, choose_rule, compare_moves, restore_order


def direction(events):
    # Independent oracle: count the order of every pair of opposite votes.
    nonzero = [v for v in events if v]
    if not nonzero:
        return 0
    pairs = sum(b for i, a in enumerate(nonzero) for b in nonzero[i+1:] if b != a)
    return sum(nonzero) or pairs or nonzero[-1]


def test_every_short_sequence_and_chunk_cut_including_equal_endpoints():
    walks = list(product((-1, 0, 1), repeat=7))
    v = torch.tensor(walks, dtype=torch.int32).T.contiguous()
    result = OrderedVotes.zeros((len(walks),), "cpu").through(v)
    for n in range(1, 8):
        expected = torch.tensor([direction(row[:n]) for row in walks])
        assert torch.equal(result[n-1].read().sign(), expected.sign())
        left = OrderedVotes.zeros((len(walks),), "cpu")
        right = OrderedVotes.zeros((len(walks),), "cpu")
        left.commit_(v[:n])
        right.commit_(v[n:])
        left.append_(right)
        for a, b in zip(left.tensors(), result[-1].tensors()):
            assert torch.equal(a, b)
    # Both end with +, have equal totals and equal support. Last sign alone fails.
    assert direction([1,1,-1,-1,-1,1]) < 0 < direction([-1,-1,1,1,-1,1])


def test_first_row_without_evidence_and_temporal_direction_after_restore():
    def run(h, moves, keep):
        y = torch.tensor([moves], dtype=torch.float32)
        a = torch.tensor([1.,0.]).expand_as(y)
        b = torch.ones_like(a)
        h.begin(y)
        out = h.step(0,a,b,torch.zeros_like(y),y)[1]
        h.commit(keep)
        return out
    p, q, neutral, probe = [1.,1.], [.5,0.], [0.,0.], [.5,.375]
    def replay(seq):
        h = DevelopHistory(1, 5, "cpu", park=True)
        run(h, seq+[q, q], len(seq))
        prefix = h.snapshot(len(seq))
        restored = DevelopHistory(1, 5, "cpu", park=True, prefix=prefix)
        assert h.state.item() == 0
        direction = 1 if seq[0] == p else -1
        assert restored.stats()["by_block"]["2"]["ordered_ties"] == {"1": direction}
        out = run(h, [probe], 1)
        assert torch.equal(out, run(restored, [probe], 1))
        return out
    assert not torch.equal(replay([p,neutral,q]), replay([q,neutral,p]))
    cold = DevelopHistory(1, 1, "cpu")
    # This move benefits from the forward forecast, but the first row
    # cannot select that forecast on its own evidence.
    sample = [[1.,.7]]
    assert torch.equal(run(cold, sample, 1), torch.tensor([sample]))
    assert not torch.equal(run(cold, sample, 1), torch.tensor([sample]))


def test_direction_at_every_depth_changes_the_same_hidden_row():
    a = torch.tensor([[[1.,0.]]])
    b = torch.ones_like(a)
    y = torch.tensor([[[.5,.375]]])
    for depth in range(1,31):
        # Opposing readings at all lower levels. Only the order at the
        # outermost level changes. Its choice must return to this row.
        lower = torch.ones((1, depth), dtype=torch.int32)
        lower[0,-1] = 0
        results = []
        for sign in (-1, 1):
            votes = -torch.ones((2,depth), dtype=torch.int32)
            votes[:,-1] = torch.tensor([-sign,sign])
            h = OrderedVotes.zeros((depth,), "cpu")
            h.commit_(votes)
            _, z, evidence, flags = compare_moves(a,b,a*0,y,h,lower)
            assert flags[0,0].item() == (sign > 0)
            assert evidence[0].tolist() == [.5]*depth
            results.append(z)
        assert not torch.equal(*results)


def test_order_among_earlier_blocks_reaches_next_block():
    a = torch.tensor([[[1.,0.]]])
    b = torch.ones_like(a)
    p, q = b, a*.5
    out = []
    for first, second in ((p,q),(q,p)):
        h = DevelopHistory(3,1,"cpu")
        h.begin(a)
        h.step(0,a,b,a*0,first)
        h.step(1,a,b,a*0,second)
        assert h.peers.total[0,0] == 0 and h.peers.support[0,0] == 2
        out.append(h.step(2,a,b,a*0,torch.tensor([[[.5,.375]]]))[1])
        assert h.stage[2,0,1] == 0  # no local evidence, no invented dispute
    assert not torch.equal(*out)


def test_swapping_the_forecasts_swaps_only_their_direction():
    for depth in (1,2,3,7,15,30):
        gen = torch.Generator().manual_seed(14+depth)
        votes = torch.randint(-1,2,(31,depth),generator=gen,dtype=torch.int32)
        peers = torch.randint(-1,2,(64,depth),generator=gen,dtype=torch.int32)
        actual = torch.randint(-1,2,(64,),generator=gen,dtype=torch.int32)
        # Force a balanced local prefix, with direction supplied by order.
        votes[:,0] = 0
        votes[:2,0] = torch.tensor([1,-1])
        def apply(sign):
            v, p = votes.clone(), peers.clone()
            v[:,0] *= sign
            p[:,0] *= sign
            h = OrderedVotes.zeros((depth,), "cpu")
            h.commit_(v)
            return choose_rule(sign*actual, h, p)
        left, first, _ = apply(1)
        right, second, _ = apply(-1)
        assert torch.equal(left, ~right)
        assert torch.equal(first[:,0], -second[:,0])
        assert torch.equal(first[:,1:], second[:,1:])


def test_order_restores_across_bounded_unpacking_and_large_ranks():
    # 30 blocks force multiple bounded unpacking passes. Byte 7 holds
    # levels 29 and 30; 3 encodes -1. Truncation must remove the last vote.
    prefix = torch.zeros((601,30,16), dtype=torch.uint8)
    # First 28 levels agree on the sign, then two more votes at 29 and 30.
    prefix[0,29,:7], prefix[-1,29,:7] = 255, 85
    prefix[0,29,7], prefix[-1,29,7] = 15, 5
    prefix[[0,-1],29,8:] = torch.tensor([.375], dtype=torch.float64).view(torch.uint8)
    assert restore_order(prefix,30).read()[29,29] > 0
    assert restore_order(prefix[:-1],30).read()[29,29] < 0
    h = OrderedVotes.zeros((1,), "cpu")
    v = torch.ones((100_000,1), dtype=torch.int32)
    h.commit_(v)
    assert h.moment.item() == 5_000_050_000
    h.commit_(-v)
    assert h.total.item() == 0 and h.read().item() < 0


def test_single_peer_does_not_generate_disagreement_or_flip_with_upper_noise():
    for depth in (2, 3, 30):
        history = torch.zeros(depth, dtype=torch.int32)
        history[1:] = -1
        outside = torch.ones((1,depth), dtype=torch.int32)
        for sign in (1,-1):
            outside[0,0] = sign
            choice, votes, _ = choose_rule(torch.tensor([-1]), history, outside)
            assert choice.item() == (sign > 0)
            assert votes[0,0].item() == -1 and not votes[0,1:].any()


def test_changing_only_the_interleaving_changes_direction_even_with_same_last_vote():
    # Same sign counts and same last sign, opposite ordered pair majorities.
    outcomes = []
    for sequence in ([1,1,-1,-1,-1,1], [-1,-1,1,1,-1,1]):
        past = OrderedVotes.zeros((1,), "cpu")
        past.commit_(torch.tensor(sequence)[:,None])
        answer, _, _ = choose_rule(torch.tensor([0]), past, torch.zeros((1,1)))
        outcomes.append(answer.item())
    assert outcomes == [False, True]
