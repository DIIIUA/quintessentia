import pytest
import torch
from src.binary_halving_q1 import BinaryHalvingQ1Linear, halve_weight_to_q1_tree, _pack_sign_bits_u8
from src.plane_topology import PlaneCut, compare_prefill


@pytest.mark.parametrize("side", [2, 4, 6, 16, 32])
def test_only_the_selected_plane_and_no_shared_diagonal(side):
    signs = torch.rand((40, 48), generator=torch.Generator().manual_seed(8)) > .5
    packed = _pack_sign_bits_u8(signs)[None]
    cut = PlaneCut(0, 1, 5, side)
    coords = set()
    for t in range(4):
        rows, cols = cut._coordinates(t, "cpu")
        assert rows.numel() == side * side // 4
        coords.update(zip(rows.tolist(), cols.tolist()))
    assert len(coords) == side * side
    original = signs[1:1+side, 5:5+side].float() * 2 - 1
    assert torch.equal(cut.assemble(packed, (3, 1, 2, 0)), original)


@pytest.mark.parametrize("fwht", [False, True])
def test_delivery_and_rewiring_are_different_operations(fwht):
    g = torch.Generator().manual_seed(753)
    w = torch.randn((64, 128), generator=g)
    layer = BinaryHalvingQ1Linear(128, 64, *halve_weight_to_q1_tree(w, use_fwht=fwht))
    assert (layer.packed_pkt is not None) == fwht
    snapshot = layer.packed_lo.clone()
    exact = PlaneCut(4, 3, 57, 16)
    swap = PlaneCut(4, 3, 57, 16, (2,0,3,1))
    base = layer.reconstruct_weight(5)
    assert torch.equal(layer.reconstruct_weight(5, plane_cut=exact), base)
    changed = layer.reconstruct_weight(5, plane_cut=swap)
    assert torch.equal(layer.reconstruct_weight(5, row_range=(3,19), plane_cut=swap), changed[3:19])
    assert torch.equal(layer.reconstruct_weight(5, row_range=(9,16)), base[9:16])
    with pytest.raises(ValueError):
        layer.reconstruct_weight(5, row_range=(3,18), plane_cut=swap)
    assert not torch.equal(changed, base)
    assert torch.equal(changed[:3], base[:3]) and torch.equal(changed[19:], base[19:])
    rewired = _pack_sign_bits_u8(swap.assemble(snapshot) > 0)[None]
    inv = PlaneCut(0, 0, 0, 16, swap.inverse().destinations)
    assert torch.equal(inv.assemble(rewired), exact.assemble(snapshot))
    with pytest.raises(ValueError):
        layer.reconstruct_weight(4, plane_cut=swap)
    with pytest.raises(ValueError):
        layer.reconstruct_weight(8, plane_cut=PlaneCut(2, 52, 1, 16))
    x = torch.randn((8,128), generator=g)
    assert compare_prefill(layer, x, None, (swap,), cubes=5) == (None, ())
    control = torch.nn.functional.linear(x, base)
    assert compare_prefill(layer, x, control, (exact,swap), cubes=5)[0] is None
    # A positive control for detecting a better path, not a quality claim.
    modified = torch.nn.functional.linear(x, changed)
    assert compare_prefill(layer, x, modified, (exact,swap), cubes=5)[0] == swap
    _, losses = compare_prefill(layer, x, modified, (exact,swap), cubes=5, block_rows=7)
    assert losses[0] == losses[1] and losses[2] < losses[0]
    assert torch.equal(snapshot, layer.packed_lo)
    assert torch.equal(base, layer.reconstruct_weight(5))


def test_invalid_plane_commands():
    with pytest.raises(ValueError):
        PlaneCut(0, 0, 0, 15)
    with pytest.raises(ValueError):
        PlaneCut(2, 1, 0, 2, (1,1,3,0))
