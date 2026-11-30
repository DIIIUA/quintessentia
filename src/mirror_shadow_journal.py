"""Explicit CPU journal for the center-relative shadow experiment."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Optional, Sequence

from src.mirror_contacts import RoleFrame, centered_mirror_step


class MirrorShadowJournal:
    """Record contacts and proposals without selecting/replacing model outputs.

    Every supplied expectation needs its own provenance. A previous observation
    is not silently relabeled as a forecast. Files are created exclusively.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8")
        self._sequence = 0

    def record(
        self, *, center: Optional[Sequence[float]], roles: RoleFrame,
        origin_ref: str, expected: Optional[RoleFrame] = None,
        expected_center: Optional[Sequence[float]] = None,
        expected_origin_ref: Optional[str] = None,
        split_reason: Optional[str] = None,
    ):
        if not origin_ref.strip():
            raise ValueError("Observed state requires provenance")
        if (expected is not None or expected_center is not None) and not expected_origin_ref:
            raise ValueError("Expectation requires a separate origin_ref")
        step = centered_mirror_step(center, roles, expected=expected,
                                    expected_center=expected_center, split_reason=split_reason)
        row = {
            "schema": "quintessentia.mirror-center-shadow.v1",
            "sequence": self._sequence, "time_ns": time.time_ns(),
            "origin_ref": origin_ref, "expected_origin_ref": expected_origin_ref,
            "split_reason": split_reason,
            "mode": "shadow", "model_output_replaced": False,
            "step": asdict(step),
        }
        self._file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self._file.flush()
        self._sequence += 1
        return step

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
