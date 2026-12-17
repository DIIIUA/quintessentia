"""Read-only views of committed generation events. No model or sampler references."""
from __future__ import annotations

from .mirror_contacts import directed_contact


def contour(values, first_block):
    """Oriented zero crossings on real adjacent blocks of one review level."""
    result = {}
    for i, (left, right) in enumerate(zip(values, values[1:]), first_block):
        if left < 0 < right or right < 0 < left:
            result[i] = (abs(left)/(abs(left)+abs(right)), 1 if right > 0 else -1)
    return result


def movement(previous, current):
    """Only compare the same directed edge. Never invent motion across a gap."""
    common = previous.keys() & current.keys()
    return dict(
        crossings=[[k, x, side] for k,(x,side) in current.items()],
        vectors=[[k, current[k][0]-previous[k][0]] for k in sorted(common)
                 if current[k][1] == previous[k][1]],
        reversed=sorted(k for k in common if current[k][1] != previous[k][1]),
        appeared=sorted(current.keys()-previous.keys()),
        vanished=sorted(previous.keys()-current.keys()))


class StrategyObserver:
    """Observe two scales. Output groups and fed KV positions are different clocks.

    The caller supplies scalar counts and verified movements only. Expensive
    projections run on a bounded copy after generation, never in CUDA capture.
    """
    def __init__(self, window, level=1):
        if type(window) is not int or not 1 <= window <= 512 or type(level) is not int or level < 1:
            raise ValueError("analysis_window must be 1..512 and analysis_level a positive integer")
        self.window, self.level = window, level
        self.groups = self.generated = self.replayed = self.mismatches = 0
        self.buffer = None
        self.cursor = self.rows = 0

    def bind(self, layers, device):
        import torch
        if self.level > layers:
            raise ValueError("analysis_level exceeds Develop depth")
        self.buffer = torch.empty((self.window, layers-self.level+1), device=device, dtype=torch.float64)
        self.relations = None

    def emitted(self, count, replay, observed_total):
        if replay:
            self.replayed += count
        else:
            self.generated += count
            self.groups += int(count > 0)
        self.mismatches += int(self.generated+self.replayed != observed_total)

    def accepted(self, position, signed):
        # Read a view, store an independent copy. Never retain scratch,
        # rejected rows, or references to a graph's output buffers.
        k = self.level-1
        if signed.ndim == 4:
            if k >= signed.size(2):
                raise ValueError("analysis_level exceeds shared centre depth")
            # Keep individual observations even for a collinear pair.
            # A contour is just one view of the signed covariance.
            if self.relations is None:
                self.relations = self.buffer.new_empty((*self.buffer.shape, 2))
            relations = signed[-self.window:, k:, k, 1:].detach()
            signed = signed[..., 0]
        tail = signed[-self.window:, k:, k].detach()
        self.cursor = position+len(signed)
        start = (self.cursor-len(tail)) % self.window
        cut = min(len(tail), self.window-start)
        self.buffer[start:start+cut].copy_(tail[:cut])
        if cut < len(tail):
            self.buffer[:len(tail)-cut].copy_(tail[cut:])
        if self.relations is not None:
            self.relations[start:start+cut].copy_(relations[:cut])
            if cut < len(tail):
                self.relations[:len(tail)-cut].copy_(relations[cut:])
        self.rows = min(self.rows+len(signed), self.window)

    def report(self, total, restored):
        # Forward accumulation and return from the emitted boundary.
        counts = dict(generated=self.generated, replayed=self.replayed, groups=self.groups,
                      residual=total-restored-self.generated, boundary_errors=self.mismatches,
                      replay_residual=restored-self.replayed)
        frames = []
        if self.rows:
            rows = self.buffer.cpu()
            relations = self.relations.cpu() if self.relations is not None else None
            last, edges = None, {}
            for pos in range(self.cursor-self.rows, self.cursor):
                values = rows[pos % self.window].tolist()
                current = contour(values, self.level+1)
                item = dict(position=pos, values=values, **movement(edges, current))
                if relations is not None:
                    from .shared_centre import OUTCOMES
                    item["joint"] = [
                        dict(block=i, energy=energy, outcome=OUTCOMES[int(code)-1])
                        for i,(energy, code) in enumerate(relations[pos % self.window].tolist(), self.level+1)
                        if code]
                if last is None:
                    item["appeared"] = []  # left boundary of the window is unknown
                else:
                    contact = directed_contact(last, values)
                    item.update(alpha=contact.alpha, cosine=contact.cosine,
                                residual_norm=contact.residual_norm,
                                delta=[v-u for u,v in zip(last, values)])
                frames.append(item)
                last, edges = values, current
        return dict(tokens=counts, level=self.level, first_block=self.level+1,
                    positions_seen=self.cursor, frames=frames)
