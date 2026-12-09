"""Pareto-front archive for multi-objective architecture search (Guide v2 §5.3).

We maintain a set of *non-dominated* candidates over user-supplied
objective metrics (all minimised). A new candidate is admitted only if no
existing entry dominates it; in turn, any existing entry it dominates is
evicted. The archive is the empirical Pareto front discovered so far.

A candidate ``a`` *dominates* ``b`` if::

    forall k:  a[k] <= b[k]    AND    exists k:  a[k] < b[k]

Each entry can carry a free-form ``payload`` dict (e.g. snapshot of the
exported architecture, parameter values) so the front is directly usable
for downstream selection / BOM export (M6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParetoEntry:
    metrics: dict[str, float]
    payload: dict[str, Any] = field(default_factory=dict)

    def vector(self, objectives: list[str]) -> tuple[float, ...]:
        return tuple(float(self.metrics[k]) for k in objectives)


class ParetoArchive:
    """Online non-dominated set over a fixed list of (minimised) objectives."""

    def __init__(self, objectives: list[str]) -> None:
        if not objectives:
            raise ValueError("objectives list must not be empty")
        self.objectives: list[str] = list(objectives)
        self.entries: list[ParetoEntry] = []

    # ----------------------------------------------------------- domination

    def _dominates(self, a: ParetoEntry, b: ParetoEntry) -> bool:
        va, vb = a.vector(self.objectives), b.vector(self.objectives)
        better_or_equal = all(x <= y for x, y in zip(va, vb, strict=True))
        strictly_better = any(x < y for x, y in zip(va, vb, strict=True))
        return better_or_equal and strictly_better

    # ---------------------------------------------------------------- API

    def update(self, candidate: ParetoEntry) -> bool:
        """Try to insert ``candidate``. Returns True if admitted."""
        missing = [k for k in self.objectives if k not in candidate.metrics]
        if missing:
            raise KeyError(
                f"candidate is missing required objectives: {missing!r}"
            )
        # Reject candidate if any existing entry dominates it.
        for e in self.entries:
            if self._dominates(e, candidate):
                return False
        # Evict entries dominated by the candidate.
        self.entries = [e for e in self.entries
                        if not self._dominates(candidate, e)]
        self.entries.append(candidate)
        return True

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def to_table(self) -> list[dict[str, Any]]:
        """Flatten the front to a list of dicts for printing / serialization."""
        return [
            {**e.metrics, **{f"arch_{k}": v for k, v in e.payload.items()}}
            for e in self.entries
        ]

    def best_by(self, objective: str) -> ParetoEntry | None:
        """Return the entry with the smallest value of ``objective``."""
        if objective not in self.objectives:
            raise KeyError(f"unknown objective {objective!r}")
        if not self.entries:
            return None
        return min(self.entries, key=lambda e: float(e.metrics[objective]))
