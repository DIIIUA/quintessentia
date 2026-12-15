"""Paired interventions on signed evidence, independent of the sampler."""
import pytest
import torch

from src.develop_history import DevelopHistory, OrderedVotes, compare_moves, restore_order


FORWARD = [1., 1.]               # reverse minus forward improvement = -1.25
WEAK = [1., .373046875]         # +1/256 (320 times smaller)
REVERSE = [.5, 0.]              # +1.25
PROBE = [.5, .375]              # +0.5


def inputs(rows, device="cpu"):
    y = torch.tensor([rows], device=device)
    a = torch.tensor([1.,0.], device=device).expand_as(y).contiguous()
    return a, torch.ones_like(a), torch.zeros_like(y), y


def execute(history, rows, keep):
    values = inputs(rows)
    history.begin(values[-1])
    result = history.step(0,*values)[1]
    history.commit(keep)
    return result


@pytest.mark.parametrize("swap",[False,True])
def test_320_to_one_and_equal_strength_control_with_rejected_tail(swap):
    for second, expected in ((WEAK,-1.25+1/256), (REVERSE,0.)):
        h = DevelopHistory(1, 4, "cpu", park=True)
        rows = [FORWARD,second]
        if swap:
            rows.reverse()
        execute(h, rows+[REVERSE,REVERSE], 2)
        assert h.state.item() == expected and h.support.item() == 2
        assert h.order.moment.item() == (
            (1.25 if second == REVERSE else 1/256) * (1 if swap else 2)
            - 1.25 * (2 if swap else 1))
        prefix = h.snapshot(2)
        fresh = DevelopHistory(1,2,"cpu",prefix=prefix,park=True)
        for x,y in zip(fresh.order.tensors(),h.order.tensors()):
            assert torch.equal(x,y)
        assert restore_order(prefix[:1],1).total.item() == (
            (1.25 if second == REVERSE else 1/256) if swap else -1.25)
        out = execute(fresh,[PROBE],1)
        assert torch.equal(out,execute(h,[PROBE],1))
        assert torch.equal(out,torch.tensor([[PROBE]])) == (second == WEAK or swap)


def test_magnitude_is_preserved_on_every_transfer_and_return():
    for depth in range(1,31):
        peers = torch.ones((1,depth), dtype=torch.float64)
        peers[0,-1] = 0
        results = []
        for change in (-1,1):
            votes = -torch.ones((2,depth), dtype=torch.float64)
            # Same two signs in the same order, only the magnitudes differ.
            votes[:,-1] = torch.tensor([-1.25,1/256] if change<0 else [-1/256,1.25])
            history = OrderedVotes.zeros((depth,), "cpu")
            history.commit_(votes)
            _,z,margin,flags = compare_moves(*inputs([PROBE]),history,peers)
            assert margin[0].tolist() == [.5]*depth
            assert flags[0,0].item() == (change>0)
            results.append(z)
        assert not torch.equal(*results)
        # Inverting the alternatives at each disagreement flips the
        # direction at each transfer, without normalizing the strength.
        local = torch.ones(depth,dtype=torch.float64)
        _,_,margin,_ = compare_moves(*inputs([WEAK]),local,-peers)
        assert margin[0].tolist() == [(-1)**i/256 for i in range(depth)]


def test_peer_transfer_uses_margins_instead_of_counting_blocks():
    for rows in ([FORWARD, WEAK],[WEAK, FORWARD]):
        h = DevelopHistory(3,1,"cpu",park=True)
        h.begin(inputs([PROBE])[-1])
        for i,movement in enumerate(rows):
            h.step(i,*inputs([movement]))
        assert h.peers.total[0,0].item() == -1.25+1/256
        assert h.peers.support[0,0].item() == 2
        assert torch.equal(h.step(2,*inputs([PROBE]))[1], torch.tensor([[PROBE]]))
        h.commit(1)
        assert torch.equal(restore_order(h.snapshot(1),3).total,h.state)


def test_uncompressed_reference_against_every_parked_level():
    gen = torch.Generator().manual_seed(90)
    blocks, n = 30, 575
    h = DevelopHistory(blocks,n,"cpu",park=True)
    h.begin(torch.zeros((1,n,2)))
    direct = torch.zeros((n,blocks,blocks),dtype=torch.float64)
    for k in range(blocks):
        rows = torch.randn((1,n,2),generator=gen)
        a,b,x,_ = inputs([PROBE]*n)
        margin = compare_moves(a,b,x,rows,h.order[k,:k+1],h.peers[:,:k+1].read())[2]
        direct[:,k,:k+1] = margin
        h.step(k,a,b,x,rows)
    assert (direct[:,:,1:] != 0).any()
    h.commit(n-1)
    prefix = h.snapshot(n-1)
    assert prefix.numel() == (n-1)*480
    for limit in (1, 292, n-1):
        restored = restore_order(prefix[:limit],blocks)
        reference = OrderedVotes.zeros((blocks,blocks),"cpu")
        reference.commit_(direct[:limit])
        for x,y in zip(restored.tensors(),reference.tensors()):
            assert torch.equal(x,y)


def test_legacy_or_invalid_strength_does_not_become_a_unit_vote():
    with pytest.raises(ValueError,match="weighted Develop prefix"):
        DevelopHistory(1,1,"cpu",prefix=torch.tensor([[[1]]],dtype=torch.uint8))
    for bad in (float("inf"), float("nan"), -.125, 0.):
        prefix = torch.zeros((1,1,9),dtype=torch.uint8)
        prefix[0,0,0] = 1
        prefix[0,0,1:] = torch.tensor([bad],dtype=torch.float64).view(torch.uint8)
        with pytest.raises(ValueError,match="strength"):
            restore_order(prefix,1)
