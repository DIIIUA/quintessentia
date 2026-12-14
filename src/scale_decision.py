"""Shared topology for a choice, transfer of a choice and review of transfer.

The caller owns the units, alternatives, memory and commit boundary. A positive
observation favors the second alternative. On the next scale the alternatives
are the local and peer readings themselves. Each level sees the same directed
comparison. Only a disagreement can distinguish the readings.
"""
from __future__ import annotations


def _select(condition, yes, no):
    return yes if condition else no


def _sealed(past, current):
    return past


def compare_scales(observation, history, peers, *, prior=_sealed, select=_select,
                   fallback=False):
    """Return the decision, observations to commit, and readings at each depth.

    Scalars use an already sealed history. For a chunk of tensor observations,
    prior adds only earlier rows. No device synchronization is required.
    Missing evidence can retain a local default without adding a synthetic vote.
    """
    depth = len(history)
    if not depth or len(peers) < depth - 1:
        raise ValueError("Each transferable level needs a peer reading")
    evidence, pairs = [], []
    for i in range(depth):
        evidence.append(observation)
        count = prior(history[i], observation)
        local = count > 0
        if i == 0 and fallback:
            local = select(count == 0, True, local)
        if i == depth - 1:
            break
        peer = select(peers[i] != 0, peers[i] > 0, local)
        pairs.append((local, peer))
        observation = select(local == peer, 0, select(peer, observation, -observation))
    # Resolve the nested alternatives in the opposite direction. The
    # highest measured level has no invented peer beyond the supplied data.
    decision = local
    for own, other in reversed(pairs):
        decision = select(decision, other, own)
    return decision, evidence, pairs
