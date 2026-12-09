"""TB2 named constraint vector (research plan S5.2).

One authoritative table (:data:`CONSTRAINT_SPECS`) defines, for every
physical constraint axis, the unified normalisation scale, the
composite-score weight key and default, and whether the axis is a
discrete ``hard_only`` check (not differentiable, never part of a
soft/dual update -- handled by export filtering instead).

:class:`ConstraintReport` is the solver-agnostic interface consumed by
stage B (primal-dual training, TB3) and by export-side filtering::

    ConstraintReport(
        raw={name: value},          # certificate units (hinge output)
        normalized={name: value},   # raw / scale, ~[0, 1]
        feasible={name: bool},      # raw <= tolerance
        aggregate=value,            # sum(weight * raw), matches the
    )                               # physics portion of composite_score

Values may be plain floats (scoring path) or ``torch.Tensor``
(training path); the report never converts tensors to floats except
for the boolean feasibility flags.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

_FEAS_TOL = 1.0e-9


# ------------------------------------------------------------ spec table


@dataclass(frozen=True)
class ConstraintSpec:
    name: str
    scale: float            # normalisation denominator (raw / scale)
    default_weight: float   # composite weight when DesignSpec omits it
    hard_only: bool = False  # discrete check; excluded from soft/dual
    description: str = ""


CONSTRAINT_SPECS: dict[str, ConstraintSpec] = {
    s.name: s for s in (
        ConstraintSpec(
            "filter_band", scale=1.5, default_weight=0.8,
            description="LPF corner vs propagated carrier "
                        "(log10 ratio hinge, clipped to 1.5)"),
        ConstraintSpec(
            "dds_clock", scale=1.5, default_weight=0.8,
            description="configured DDS f_clk vs wired clock "
                        "(log10 ratio hinge, clipped to 1.5)"),
        ConstraintSpec(
            "dds_redundant", scale=0.5, default_weight=0.4,
            description="DDS output within 5% of its own clock "
                        "(+0.5 per redundant stage)"),
        ConstraintSpec(
            "dds_nyquist", scale=1.5, default_weight=1.5,
            description="DDS output above 0.95 x Nyquist "
                        "(log10 hinge, clipped to 1.5)"),
        ConstraintSpec(
            "f_pfd", scale=1.5, default_weight=0.8,
            description="PFD rate below the 1 MHz floor "
                        "(log10 hinge, clipped to 1.5)"),
        ConstraintSpec(
            "drive", scale=1.5, default_weight=0.5,
            description="amplifier input above P1dB - 3 dB "
                        "(quadratic hinge, clipped to 1.5)"),
        ConstraintSpec(
            "spur_floor", scale=1.5, default_weight=1.0,
            description="worst spur below the -250 dBc physical floor "
                        "(linear hinge, clipped to 1.5)"),
        ConstraintSpec(
            "datasheet", scale=1.0, default_weight=1.0, hard_only=True,
            description="hard datasheet violations (fail count); "
                        "discrete, handled by export filtering only"),
    )
}


def constraint_names(*, include_hard_only: bool = True) -> list[str]:
    return [
        n for n, s in CONSTRAINT_SPECS.items()
        if include_hard_only or not s.hard_only
    ]


def resolve_weight(name: str, spec: Any = None) -> float:
    """Composite weight for one axis: DesignSpec.weights overrides."""
    cs = CONSTRAINT_SPECS[name]
    weights = getattr(spec, "weights", None) or {}
    return float(weights.get(name, cs.default_weight))


# ------------------------------------------------------------ report


@dataclass
class ConstraintReport:
    raw: dict[str, Any] = field(default_factory=dict)
    normalized: dict[str, Any] = field(default_factory=dict)
    feasible: dict[str, bool] = field(default_factory=dict)
    aggregate: Any = 0.0

    @property
    def all_feasible(self) -> bool:
        return all(self.feasible.values())

    def as_flat_dict(self, prefix: str = "c_") -> dict[str, float]:
        """Per-constraint CSV columns (floats; tensors detached)."""
        out: dict[str, float] = {}
        for name, v in self.raw.items():
            out[f"{prefix}{name}"] = _to_float(v)
        out[f"{prefix}aggregate"] = _to_float(self.aggregate)
        out[f"{prefix}all_feasible"] = float(self.all_feasible)
        return out


def _to_float(v: Any) -> float:
    if hasattr(v, "detach"):
        return float(v.detach())
    return float(v)


def build_report(raw: dict[str, Any], spec: Any = None) -> ConstraintReport:
    """Assemble a :class:`ConstraintReport` from named raw values.

    Unknown names are rejected so typos cannot silently drop a
    constraint from the dual update.
    """
    unknown = set(raw) - set(CONSTRAINT_SPECS)
    if unknown:
        raise KeyError(f"unknown constraint(s): {sorted(unknown)}")

    normalized: dict[str, Any] = {}
    feasible: dict[str, bool] = {}
    aggregate: Any = 0.0
    for name, value in raw.items():
        cs = CONSTRAINT_SPECS[name]
        normalized[name] = value / cs.scale
        feasible[name] = _to_float(value) <= _FEAS_TOL
        aggregate = aggregate + resolve_weight(name, spec) * value
    return ConstraintReport(
        raw=dict(raw), normalized=normalized,
        feasible=feasible, aggregate=aggregate,
    )


# ------------------------------------------------------------ builders


def report_from_graph(
    graph_dict: dict[str, Any],
    *,
    max_spur_dbc: float = math.nan,
    datasheet_fails: int = 0,
    spec: Any = None,
) -> ConstraintReport:
    """Named report for a discrete graph (pre-alignment certificates)."""
    from rfnn.search.physics_consistency import named_graph_constraints
    raw = named_graph_constraints(
        graph_dict, max_spur_dbc=max_spur_dbc,
        datasheet_fails=datasheet_fails,
    )
    return build_report(raw, spec=spec)


def report_from_score(score: Any, spec: Any = None) -> ConstraintReport:
    """Named report from an already-evaluated ``CandidateScore``.

    Reads the legacy ``*_pen`` aggregate fields, which scoring keeps
    for compatibility (plan S5.2), so no re-evaluation happens.
    """
    raw = {
        "filter_band": float(score.filter_band_pen),
        "dds_clock": float(score.dds_clock_pen),
        "dds_redundant": float(score.dds_redundant_pen),
        "dds_nyquist": float(score.dds_nyquist_pen),
        "f_pfd": float(score.f_pfd_pen),
        "drive": float(score.drive_pen),
        "spur_floor": float(score.spur_floor_pen),
        "datasheet": float(int(getattr(score, "datasheet_fails", 0) or 0)),
    }
    return build_report(raw, spec=spec)


__all__ = [
    "CONSTRAINT_SPECS",
    "ConstraintReport",
    "ConstraintSpec",
    "build_report",
    "constraint_names",
    "report_from_graph",
    "report_from_score",
    "resolve_weight",
]
