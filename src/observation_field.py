"""Local, immutable observations for an open set of possible continuations.

An expectation is stored separately from an observed result. Neither a resource
policy nor a desired answer may change the facts supplied to this archive.
This is an operational record of relations, not a solver for a physical theory.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Mapping
from src.mirror_contacts import directed_contact

Facts = tuple[tuple[str, float], ...]


def _facts(values: Mapping[str, float]) -> Facts:
    result = tuple(sorted((str(key), float(value)) for key, value in values.items()))
    if any(not math.isfinite(value) for _, value in result):
        raise ValueError("Observed facts must be finite; missing evidence must not be fabricated")
    return result


@dataclass(frozen=True)
class ObservedStep:
    sequence: int
    ObservedBehavior: Facts
    Outcome: Facts
    Prediction: Facts
    action: str
    relation_state: str
    preserved_component: Facts
    fresh_difference: Facts
    prediction_error: Facts
    direction: str
    alpha: float | None
    cosine: float | None
    norm_ratio: float | None


class ObservationField:
    """One scale's factual archive; no references to other scales/controllers.

    UNKNOWN means insufficient matching observations, not a numeric zero.
    EQUAL means unchanged observed behavior AND result. SPLIT means disjoint or
    opposed observed behavior; other observed changes remain TENSION. These
    descriptions never choose an actuator policy or prune possible outcomes.
    """

    def __init__(self, max_steps: int = 32) -> None:
        self._steps: deque[ObservedStep] = deque(maxlen=max(2, int(max_steps)))
        self.total_steps = 0

    @property
    def latest(self) -> ObservedStep | None:
        return self._steps[-1] if self._steps else None

    @property
    def archive(self) -> tuple[ObservedStep, ...]:
        return tuple(self._steps)

    def observe(
        self,
        ObservedBehavior: Mapping[str, float],
        Outcome: Mapping[str, float],
        *,
        Prediction: Mapping[str, float] | None = None,
        action: str = "",
        sparse: bool = False,
        verified: Mapping[str, float] | None = None,
    ) -> ObservedStep:
        behavior, outcome, prediction = _facts(ObservedBehavior), _facts(Outcome), _facts(Prediction or {})
        previous = self.latest
        preserved: Facts = ()
        difference: Facts = ()
        prediction_error: Facts = ()
        state = "UNKNOWN"
        contact = None
        if previous is not None and behavior and previous.ObservedBehavior:
            old, new = dict(previous.ObservedBehavior), dict(behavior)
            if sparse or old.keys() == new.keys():
                # Sparse expert measures have a known zero for an absent id.
                # Missing dense sensor fields remain missing observations.
                keys = sorted(old.keys() | new.keys())
                left = [old.get(key, 0.0) for key in keys]
                right = [new.get(key, 0.0) for key in keys]
                contact = directed_contact(left, right)
                preserved = tuple((key, contact.alpha * value) for key, value in zip(keys, left))
                difference = tuple(zip(keys, contact.residual))
                if behavior == previous.ObservedBehavior and outcome == previous.Outcome:
                    state = "EQUAL"
                elif contact.relation != "FORWARD" and left != right:
                    state = "SPLIT"
                else:
                    state = "TENSION"
            prior_prediction = dict(previous.Prediction)
            if sparse and prior_prediction:
                # Router support is known. Lost and newly requested experts
                # are exactly the evidence omitted by an intersection.
                prediction_error = tuple(
                    (key, new.get(key, 0.) - prior_prediction.get(key, 0.))
                    for key in sorted(new.keys() | prior_prediction.keys())
                )
            else:
                prediction_error = tuple((key, new[key] - value) for key, value in prior_prediction.items() if key in new)
        self.total_steps += 1
        if verified is not None:
            # When a draft and its verdict arrive together, match the sealed
            # estimate to this row only. Never borrow the next row's verdict.
            matched = dict(_facts(verified))
            prediction_error = tuple((k, matched[k]-p) for k,p in prediction if k in matched)
        step = ObservedStep(self.total_steps, behavior, outcome, prediction, str(action), state,
                            preserved, difference, prediction_error,
                            contact.relation if contact else "UNKNOWN",
                            contact.alpha if contact else None,
                            contact.cosine if contact else None,
                            contact.norm_ratio if contact else None)
        self._steps.append(step)
        return step

    def stats(self) -> dict:
        latest = self.latest
        return {
            "steps": self.total_steps,
            "retained_steps": len(self._steps),
            "state": latest.relation_state if latest else "UNKNOWN",
            "direction": latest.direction if latest else "UNKNOWN",
            "alpha": latest.alpha if latest else None,
            "cosine": latest.cosine if latest else None,
            "norm_ratio": latest.norm_ratio if latest else None,
            "observed_behavior": dict(latest.ObservedBehavior) if latest else {},
            "outcome": dict(latest.Outcome) if latest else {},
            "prediction": dict(latest.Prediction) if latest else {},
            "prediction_error": dict(latest.prediction_error) if latest else {},
            "action": latest.action if latest else "",
            "facts_are_not_rewritten_by_policy": True,
            "state_basis": "observed_transition_not_fitted_l4_adapter",
        }
