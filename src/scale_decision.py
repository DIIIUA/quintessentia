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
                   fallback=False, abstain=False):
    """Return the decision, observations to commit, and readings at each depth.

    Scalars use an already sealed history. For a chunk of tensor observations,
    prior adds only earlier rows. No device synchronization is required.
    The scheduler can keep its explicit baseline. In Develop, a missing
    local reading cannot compete with the only informed participant.
    """
    depth = len(history)
    if not depth or len(peers) < depth - 1:
        raise ValueError("Each transferable level needs a peer reading")
    evidence, chain = [], []
    # Keep the image of each possible choice through all preceding pairs.
    # A collapsed pair cannot be reopened by an unrelated higher reading.
    left, right = False, True
    for i in range(depth):
        evidence.append(observation)
        count = prior(history[i], observation)
        own = count > 0
        if i == 0 and fallback:
            own = select(count == 0, True, own)
        other = select(peers[i] != 0, peers[i] > 0, own) if i < len(peers) else own
        if abstain:
            # A single reading supplies the action but no comparison about
            # the origin of the action. Keep this true at *every* depth.
            own = select(count != 0, own, other)
        if i:
            left, right = select(own, right, left), select(other, right, left)
        else:
            left, right = own, other
        # Where a local participant has no distinction, use the outside
        # reading. A completely empty level cannot displace an earlier choice.
        candidate = select(count != 0, left, right)
        known = (count != 0) | ((peers[i] != 0) if i < len(peers) else False)
        if i:
            candidate = select(known, candidate, decision)
            left = select(known, left, decision)
            right = select(known, right, decision)
        decision = candidate
        chain.append((own, other, decision))
        if i + 1 < depth:
            # Preserve the caller's units, including fractional margins.
            # Only the orientation may change on a disagreement.
            observation = select(own == other, 0, select(other, observation, -observation))
    return decision, evidence, chain
