"""Explicit experiments on *one square of one bit plane* in a Q1 tree.

Reading the four triangles in another order is exact. Giving an existing
triangle another destination changes the operator. Only the caller of the
research reconstruction API can do that. No mutable model or global cache.
"""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

IDENTITY = (0, 1, 2, 3)


@dataclass(frozen=True)
class PlaneCut:
    plane: int
    row: int
    column: int
    side: int
    destinations: tuple[int, int, int, int] = IDENTITY

    def __post_init__(self):
        if any(type(i) is not int or i < 0 for i in (self.plane, self.row, self.column, self.side)):
            raise ValueError("Plane and coordinates must be nonnegative integers")
        if not self.side or self.side % 2:
            raise ValueError("A square with four equal discrete triangles needs an even side")
        if (not isinstance(self.destinations, tuple) or sorted(self.destinations) != list(IDENTITY)
                or any(type(i) is not int for i in self.destinations)):
            raise ValueError("Destinations must be a permutation of the four triangles")

    def validate(self, planes, rows, columns):
        if self.plane >= planes or self.row + self.side > rows or self.column + self.side > columns:
            raise ValueError("Cut outside the selected Q1 planes")

    def _coordinates(self, triangle, device):
        if triangle not in IDENTITY:
            raise ValueError("Unknown triangle")
        # One diagonal closed, the other open. Quarter turns distribute both
        # diagonals exactly once. No padding, duplicates or unassigned bits.
        y, x = torch.triu_indices(self.side // 2, self.side - 1, device=device)
        keep = y + x < self.side - 1
        y, x = y[keep], x[keep]
        for _ in range(triangle):
            y, x = x, self.side - 1 - y
        return y + self.row, x + self.column

    def read_triangle(self, planes, triangle):
        """Gather signs directly from selected LSB-first packed bytes, including strided packets."""
        if planes.dtype != torch.uint8 or planes.ndim != 3:
            raise ValueError("Expected [planes, rows, packed columns] uint8")
        self.validate(planes.shape[0], planes.shape[1], planes.shape[2] * 8)
        y, x = self._coordinates(triangle, planes.device)
        b = planes[self.plane, y, x // 8]
        return ((b >> (x % 8).to(torch.uint8)) & 1).float().mul_(2).sub_(1)

    def assemble(self, planes, order=IDENTITY):
        if sorted(order) != list(IDENTITY):
            raise ValueError("Each triangle must be delivered exactly once")
        out = torch.empty((self.side, self.side), device=planes.device, dtype=torch.float32)
        for src in order:
            y, x = self._coordinates(self.destinations[src], planes.device)
            out[y - self.row, x - self.column] = self.read_triangle(planes, src)
        return out

    def inverse(self):
        return PlaneCut(self.plane, self.row, self.column, self.side,
                        tuple(self.destinations.index(i) for i in IDENTITY))


@torch.no_grad()
def compare_prefill(layer, hidden, reference, candidates, *, cubes, block_rows=64):
    """Select a *proposal* on prefill only. Compare later on unseen tokens.

    reference must be the original bias-free projection. No reference means
    UNKNOWN. Ties keep the unmodified operator. This does not install a cut.
    """
    if reference is None or hidden.numel() == 0:
        return None, ()
    if (hidden.ndim != 2 or hidden.shape[-1] != layer.in_features or
            reference.shape != (hidden.shape[0], layer.out_features)):
        raise ValueError("Need aligned prefill rows and an independent original projection")
    if block_rows <= 0 or not 1 <= cubes <= layer.packed_lo.shape[0]:
        raise ValueError("Expected a positive row budget and an available depth")
    x = hidden.float()
    def errors(start, stop, cut=None):
        weight = layer.reconstruct_weight(cubes=cubes, plane_cut=cut, row_range=(start, stop))
        return (reference[:,start:stop].float() - F.linear(x, weight)).square().mean(dim=0)

    # One bounded pass, keeping one error per output row. A candidate changes
    # only the rows crossing its square, including under blockwise FWHT.
    rows = torch.cat([errors(i, min(i+block_rows, layer.out_features))
                      for i in range(0, layer.out_features, block_rows)])
    winner, best = None, rows.double().mean().item()
    if not math.isfinite(best):
        raise ValueError("Non-finite reference error")
    losses = [best]
    for cut in candidates:
        cut.validate(cubes, layer.out_features, layer.in_features)
        start, stop = cut.row, cut.row + cut.side
        variant = rows.clone()
        if cut.destinations != IDENTITY:
            variant[start:stop] = errors(start, stop, cut)
        loss = variant.double().mean().item()
        if not math.isfinite(loss):
            raise ValueError("Non-finite projection comparison")
        losses.append(loss)
        if loss < best:
            winner, best = cut, loss
    return winner, tuple(losses)
