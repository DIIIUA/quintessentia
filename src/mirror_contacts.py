"""Directed contacts with explicit participants and measured temporal hinges.

This module implements the specified contact, not a solver for an unknown
future. A contact can reconstruct its target because the residual is retained.
No rule for combining Outcome and ObservedBehavior into Strategy is assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple


Vector = Tuple[float, ...]
ROLE_NAMES = ("outcome_prev", "behavior_prev", "behavior_next", "outcome_next")


def _vector(value: Sequence[float]) -> Vector:
    out = tuple(float(v) for v in value)
    if not out or not all(math.isfinite(v) for v in out):
        raise ValueError("A contact requires a nonempty finite vector")
    return out


@dataclass(frozen=True)
class DirectedContact:
    source: Vector
    target: Vector
    alpha: float
    residual: Vector
    cosine: Optional[float]
    signed_tie: Optional[float]
    relation: str

    def advance(self) -> Vector:
        """Apply the retained projection AND residual; neither is a gate."""
        return tuple(self.alpha * u + r for u, r in zip(self.source, self.residual))

    @property
    def residual_norm(self) -> float:
        return math.hypot(*self.residual)

    @property
    def norm_ratio(self) -> Optional[float]:
        """Length change, separately from alpha = norm_ratio * cos(angle).

        This is not information loss or necessarily physical temporal growth:
        the source may itself be a forecast, not the previous actual state.
        """
        norm = math.hypot(*self.source)
        return math.hypot(*self.target) / norm if norm else None


def directed_contact(source: Sequence[float], target: Sequence[float]) -> DirectedContact:
    u, v = _vector(source), _vector(target)
    if len(u) != len(v):
        raise ValueError("Contact participants must have the same coordinate space")
    nu, nv = math.hypot(*u), math.hypot(*v)
    # Normalize first: avoid a norm-squared epsilon that changes the contact
    # under rescaling, and avoid overflow/underflow in squared small vectors.
    if nu == 0.0:
        alpha, cosine, tie = 0.0, None, None
        relation = "ZERO_TO_ZERO" if nv == 0.0 else "FROM_ZERO"
    elif nv == 0.0:
        alpha, cosine, tie, relation = 0.0, None, None, "TO_ZERO"
    else:
        dot = math.fsum((a / nu) * (b / nv) for a, b in zip(u, v))
        cosine = max(-1.0, min(1.0, dot))
        alpha = cosine * (nv / nu)
        # Keep the sign. A reversal is a relation, not missing information.
        ns = math.hypot(*(a / nu + b / nv for a, b in zip(u, v)))
        nd = math.hypot(*(a / nu - b / nv for a, b in zip(u, v)))
        tie = (ns - nd) / (ns + nd)
        relation = "FORWARD" if cosine > 0.0 else "REVERSE" if cosine < 0.0 else "ORTHOGONAL"
    residual = tuple(b - alpha * a for a, b in zip(u, v))
    if not math.isfinite(alpha) or not all(math.isfinite(r) for r in residual):
        raise ValueError("Contact is outside the representable numeric range")
    return DirectedContact(u, v, alpha, residual, cosine, tie, relation)


@dataclass(frozen=True)
class RoleFrame:
    """Four named participants; a known zero is distinct from an absent role."""
    roles: Tuple[Optional[Vector], ...]

    def __post_init__(self) -> None:
        if len(self.roles) != 4:
            raise ValueError("A mirror frame has exactly four named roles")
        converted = tuple(None if v is None else _vector(v) for v in self.roles)
        lengths = {len(v) for v in converted if v is not None}
        if len(lengths) > 1:
            raise ValueError("Cross-role contacts require an explicit shared coordinate space")
        object.__setattr__(self, "roles", converted)


@dataclass(frozen=True)
class RoleContacts:
    actual: RoleFrame
    expected: Optional[RoleFrame]
    matrix: Tuple[Tuple[Optional[DirectedContact], ...], ...]

    def advance_roles(self) -> RoleFrame:
        """Apply each measured expectation->fact scar, preserving role identity.

        A role without a prior expectation is admitted as a new fact; its
        diagonal remains absent, rather than a fabricated identity contact.
        """
        return RoleFrame(tuple(
            self.matrix[i][i].advance() if self.matrix[i][i] is not None else value
            for i, value in enumerate(self.actual.roles)
        ))


def measure_role_contacts(actual: RoleFrame, expected: Optional[RoleFrame] = None) -> RoleContacts:
    """12 current directed contacts plus up to 4 measured temporal self contacts.

    ``expected`` must be supplied by the caller with matching role/time meaning;
    this function never relabels the previous frame as a prediction of this one.
    """
    rows = []
    for i, source in enumerate(actual.roles):
        row = []
        for j, target in enumerate(actual.roles):
            origin = expected.roles[i] if i == j and expected is not None else source
            if (i == j and expected is None) or origin is None or target is None:
                row.append(None)
            else:
                row.append(directed_contact(origin, target))
        rows.append(tuple(row))
    return RoleContacts(actual, expected, tuple(rows))


@dataclass(frozen=True)
class CenteredMirrorStep:
    """A center-relative proposal, with evidence kept separate from actuation."""
    state: str
    center: Optional[Vector]
    proposed_center: Optional[Vector]
    readings: Tuple[Optional[DirectedContact], ...]
    role_contacts: RoleContacts
    advanced_roles: RoleFrame
    seam: Optional[DirectedContact]
    action: str

    def toward_center(self) -> Tuple[Optional[DirectedContact], ...]:
        """All known roles read into the SAME center, without summing the roles.

        The right-hand legs run backwards only when the future has been
        observed. A missing participant stays missing.
        """
        return self.readings[:2] + tuple(
            None if leg is None else directed_contact(leg.target, leg.source)
            for leg in self.readings[2:])

    def horizontal(self):
        """Forward and reverse paths through the center, one row per role type.

        These are oriented readings of a row, not extra stages or a prescribed
        number of passes. No crossing of outcome and behavior on a row.
        """
        inward = self.toward_center()
        return {
            name: {
                "forward": (self.readings[left], self.readings[right]),
                "reverse": (inward[right], None if self.readings[left] is None else
                            directed_contact(self.center, self.readings[left].source)),
            } for name, left, right in (("outcome", 0, 3), ("behavior", 1, 2))
        }


def centered_mirror_step(
    center: Optional[Sequence[float]],
    actual: RoleFrame,
    *,
    expected: Optional[RoleFrame] = None,
    expected_center: Optional[Sequence[float]] = None,
    roundoff: float = 1e-12,
    split_reason: Optional[str] = None,
) -> CenteredMirrorStep:
    """Experimental center-relative interpretation supplied on 2026-11-30.

    Past roles read *toward* the existing center; future candidates read *from*
    it. They are never added to each other. Reversal remains an explicit
    relation; angle alone cannot reject a path (KA-R07). A supported branch
    split must be supplied by the caller, not inferred from a negative cosine.
    EQUAL uses only a stated numerical roundoff, not an empirically fitted
    threshold. These are operational semantics of this experiment, not a proof
    that the source documents uniquely imply a particular L4 classification.

    A temporal scar reconstructs the already observed center, not a prediction
    of an unknown future. Applying it does NOT mean adding it to that center a
    second time. Model computation of an unknown outcome is still required.
    """
    if not math.isfinite(roundoff) or roundoff < 0:
        raise ValueError("roundoff must be finite and nonnegative")
    if split_reason is not None and not split_reason.strip():
        raise ValueError("A split requires its supporting reason")
    contacts = measure_role_contacts(actual, expected)
    s = None if center is None else _vector(center)
    readings = tuple(
        None if s is None or value is None else
        directed_contact(value, s) if i < 2 else directed_contact(s, value)
        for i, value in enumerate(actual.roles)
    )
    seam = (directed_contact(expected_center, s)
            if expected_center is not None and s is not None else None)
    if any(c is None for c in readings):
        state = "UNKNOWN"
    elif split_reason is not None:
        state = "SPLIT"
    else:
        measured = tuple(c for c in readings if c is not None)
        temporal = tuple(contacts.matrix[i][i] for i in range(4))
        measured += tuple(c for c in temporal if c is not None)
        if seam is not None:
            measured += (seam,)
        stable = all(
            c.relation in ("FORWARD", "ZERO_TO_ZERO")
            and c.residual_norm <= roundoff * math.hypot(*c.target)
            for c in measured
        )
        state = "EQUAL" if stable else "TENSION"
    apply_scar = state == "TENSION" and seam is not None
    return CenteredMirrorStep(
        state, s, seam.advance() if apply_scar else s, readings, contacts,
        contacts.advance_roles() if state == "TENSION" else actual,
        seam, "residual_reconstruction" if apply_scar else "preserve_center",
    )
