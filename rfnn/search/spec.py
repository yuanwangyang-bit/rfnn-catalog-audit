"""DesignSpec: user-facing design intent for M11 architecture search.

A :class:`DesignSpec` captures *what* the user wants out of a frequency
synthesizer (carrier frequency, jitter budget, spur ceiling, optional PN
mask) and *how strictly* each objective should be respected (per-objective
weights for the composite scoring penalty).

The :func:`from_dict` / :func:`to_dict` round-trip enables the spec to
travel through the FastAPI ``POST /api/optimize`` body without an extra
schema layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DesignSpec:
    """Top-level architecture-search target.

    Attributes
    ----------
    f_carrier_hz:
        Required output carrier in Hz. The candidate generator filters
        topology families by whether they can plausibly synthesise this
        frequency (e.g. DDS only below ~500 MHz, phased-array only above
        ~1 GHz).
    jitter_seconds_target:
        Acceptable RMS integrated jitter (band defined by
        ``jitter_band_hz``). Candidates whose ``jitter_seconds`` exceeds
        this are *penalised*, not rejected -- the Pareto front still
        sees them so the user can decide.
    max_spur_dbc_target:
        Acceptable worst spur level in dBc. Same hinge-style penalty as
        jitter.
    f_carrier_tolerance:
        Fractional tolerance on the carrier match (default 5 %). A
        candidate whose ``f_actual / f_target`` lies outside
        ``[1 - tol, 1 + tol]`` is treated as out-of-spec and rejected
        before scoring.
    jitter_band_hz:
        Integration band ``(f_low, f_high)`` for the jitter metric;
        defaults to the standard data-converter window (12 kHz - 20 MHz).
    pn_mask_dbc_hz:
        Optional ``{offset_hz: target_dbc_hz}`` spec mask. Each violation
        contributes hinge-style to the composite score. Empty by default
        (only jitter / spur / cost are used).
    max_switching_time_s_target:
        Acceptable frequency-tuning settling time (M14.9). Default is
        ``1e-3`` (1 ms) which is loose enough that the constraint
        doesn't bind unless the user explicitly tightens it -- handy
        for fast-hop applications where a single-step DDS architecture
        beats a long-settle PLL even though both can meet jitter.
        Aggregated across the graph as the *max* of per-node settling
        times (everyone settles in parallel after a tune command).
    weights:
        Per-component scalar weights for the composite score; the Pareto
        archive is unaffected by these but the ranked output uses them
        to break ties.
    time_budget_s:
        Soft wall-clock budget for the search (default 30 s). The
        orchestrator enumerates candidates in priority order and stops
        early once exceeded.
    top_k:
        Number of Pareto-front candidates to return (default 5).
    """

    # M14.14: f_carrier_hz now has a sentinel default (-1.0) so the user
    # can omit it in *range mode* and have ``__post_init__`` auto-fill the
    # band centre.  In single-point mode (no min/max) it remains
    # effectively required: ``__post_init__`` raises if it stays <= 0.
    f_carrier_hz: float = -1.0
    jitter_seconds_target: float = 1.0e-12
    max_spur_dbc_target: float = -80.0
    f_carrier_tolerance: float = 0.05
    jitter_band_hz: tuple[float, float] = (12.0e3, 20.0e6)
    pn_mask_dbc_hz: dict[float, float] = field(default_factory=dict)
    max_switching_time_s_target: float = 1.0e-3
    # M14.14: optional reference-oscillator frequency. ``None`` keeps the
    # legacy heuristic (``_pick_f_xo``) which picks the smallest standard
    # XO whose ratio to the target is <= 24. Setting an explicit value
    # pins the search to a specific reference (e.g. 100 MHz TCXO on
    # hand) so the GUI / generated graphs use that exact reference.
    f_xo_hz: float | None = None
    # M14.14: optional output frequency *range*. When BOTH min/max are
    # set we run in "range mode": the search target is the centre of the
    # range, tolerance is auto-widened to cover the band, and each
    # candidate is re-evaluated at min/centre/max with the worst metric
    # used for ranking. ``None`` (the default) preserves single-point
    # behaviour.
    f_carrier_min_hz: float | None = None
    f_carrier_max_hz: float | None = None
    weights: dict[str, float] = field(default_factory=lambda: {
        "jitter":  1.0,
        # Raised from 0.5 so multilayer motif stacks (extra mixer
        # products) are not free relative to a clean single-loop T6.
        "spur":    0.8,
        # M14.8: bumped from 0.1 → 0.3 so a redundant 5-DDS chain
        # (cost ≈ 0.27) takes a meaningful score hit vs a 1-DDS
        # equivalent (cost ≈ 0.12). Without this, all spec-meeting
        # chains tie at composite ≈ 0.0 and the diverse-top-K filter
        # surfaces 4×DDS / 5×DDS variants instead of the simplest
        # winner.
        "cost":    0.3,
        "carrier": 2.0,
        "mask":    0.5,
        # M14.9: settling-time penalty.  Default 0.3 puts it on the
        # same scale as cost so a 100 µs PLL takes a meaningful hit
        # against a 1 µs DDS when the user asks for 50 µs settling
        # (hinge ≈ 1.0 → composite +0.3) but is silent at the loose
        # 1 ms default target.
        "switching": 0.3,
        # M14.11-fix: physical-realism penalty weights.  A single
        # log10-decade off-band filter contributes ~0.8 to composite,
        # roughly the same as a 1-decade carrier miss with the
        # default carrier weight 2.0.  Redundant DDS uses a softer
        # 0.4 because in some hand-authored chains the duplicate is
        # intentional (e.g. for clock distribution).  ``dds_nyquist``
        # is the heaviest (1.5) because a DDS with f_out > f_clk/2 is
        # categorically not buildable -- no analog tweak can save it.
        # These can all be zeroed via ``DesignSpec.weights`` for
        # ablation runs.
        "filter_band":   0.8,
        "dds_clock":     0.8,
        "dds_redundant": 0.4,
        "dds_nyquist":   1.5,
        # M14 FRDS-PC: extended physics certificates (graph-level).
        "f_pfd":         0.8,
        "drive":         0.5,
        "spur_floor":    1.0,
        "datasheet":     1.0,
        # End-of-score L1 review for ≥2 LoopMotif graphs.  Default 0.3
        # so a mix:lo- common-mode credit can move a cascade past a
        # cost-heavier single-loop without replacing L0 jitter.
        "l1_review":     0.3,
    })
    time_budget_s: float = 30.0
    top_k: int = 5
    # M14 FRDS-PC: scale for leaf ``physical_loss`` during bilevel θ-steps
    # (``mu_violation`` in trainers).  Set to 0.0 for the A1-phys-off
    # ablation; default 0.5 matches the historical M14.12 default.
    lambda_phys: float = 0.5

    # ----------------------------------------------------------- ctor / IO

    def __post_init__(self) -> None:
        # ---- range mode: validate / fill in centre from min+max if needed ----
        has_min = self.f_carrier_min_hz is not None
        has_max = self.f_carrier_max_hz is not None
        if has_min ^ has_max:
            raise ValueError(
                "f_carrier_min_hz and f_carrier_max_hz must be set together "
                "(give both for range mode, or neither for single-point mode)"
            )
        if has_min and has_max:
            fmin = float(self.f_carrier_min_hz)
            fmax = float(self.f_carrier_max_hz)
            if fmin <= 0:
                raise ValueError(f"f_carrier_min_hz must be > 0, got {fmin}")
            if fmax <= fmin:
                raise ValueError(
                    f"f_carrier_max_hz must be > f_carrier_min_hz; "
                    f"got min={fmin}, max={fmax}"
                )
            # If user didn't set f_carrier_hz separately, default it to the
            # band centre.  If they did, it must lie inside the band.
            if self.f_carrier_hz is None or self.f_carrier_hz <= 0:
                self.f_carrier_hz = 0.5 * (fmin + fmax)
            elif not (fmin <= self.f_carrier_hz <= fmax):
                raise ValueError(
                    f"f_carrier_hz={self.f_carrier_hz:g} outside specified "
                    f"range [{fmin:g}, {fmax:g}]"
                )

        if self.f_carrier_hz <= 0:
            raise ValueError(f"f_carrier_hz must be > 0, got {self.f_carrier_hz}")
        if self.jitter_seconds_target <= 0:
            raise ValueError(
                f"jitter_seconds_target must be > 0, got {self.jitter_seconds_target}"
            )
        if not (0.0 < self.f_carrier_tolerance < 1.0):
            raise ValueError(
                f"f_carrier_tolerance must be in (0, 1), got {self.f_carrier_tolerance}"
            )
        f_low, f_high = self.jitter_band_hz
        if f_low <= 0 or f_high <= f_low:
            raise ValueError(
                f"jitter_band_hz must satisfy 0 < f_low < f_high, got {self.jitter_band_hz}"
            )
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.max_switching_time_s_target <= 0:
            raise ValueError(
                "max_switching_time_s_target must be > 0, got "
                f"{self.max_switching_time_s_target}"
            )
        if self.f_xo_hz is not None and self.f_xo_hz <= 0:
            raise ValueError(
                f"f_xo_hz must be > 0 (or None for auto), got {self.f_xo_hz}"
            )
        if self.lambda_phys < 0:
            raise ValueError(
                f"lambda_phys must be >= 0, got {self.lambda_phys}"
            )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "f_carrier_hz":          float(self.f_carrier_hz),
            "jitter_seconds_target": float(self.jitter_seconds_target),
            "max_spur_dbc_target":   float(self.max_spur_dbc_target),
            "f_carrier_tolerance":   float(self.f_carrier_tolerance),
            "jitter_band_hz":        list(self.jitter_band_hz),
            "pn_mask_dbc_hz":        {str(k): float(v)
                                      for k, v in self.pn_mask_dbc_hz.items()},
            "max_switching_time_s_target": float(self.max_switching_time_s_target),
            "weights":               dict(self.weights),
            "time_budget_s":         float(self.time_budget_s),
            "top_k":                 int(self.top_k),
            "lambda_phys":           float(self.lambda_phys),
        }
        if self.f_xo_hz is not None:
            d["f_xo_hz"] = float(self.f_xo_hz)
        if self.f_carrier_min_hz is not None:
            d["f_carrier_min_hz"] = float(self.f_carrier_min_hz)
        if self.f_carrier_max_hz is not None:
            d["f_carrier_max_hz"] = float(self.f_carrier_max_hz)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DesignSpec:
        band = data.get("jitter_band_hz")
        # f_carrier_hz is "required" for single-point but may be omitted when
        # the user supplied a min/max range (then we'll auto-fill the centre).
        raw_carrier = data.get("f_carrier_hz")
        if raw_carrier is None:
            raw_carrier = -1.0  # sentinel; range mode in __post_init__ will fix it
        f_xo = data.get("f_xo_hz")
        f_min = data.get("f_carrier_min_hz")
        f_max = data.get("f_carrier_max_hz")
        return cls(
            f_carrier_hz=float(raw_carrier),
            jitter_seconds_target=float(data.get("jitter_seconds_target", 1.0e-12)),
            max_spur_dbc_target=float(data.get("max_spur_dbc_target", -80.0)),
            f_carrier_tolerance=float(data.get("f_carrier_tolerance", 0.05)),
            jitter_band_hz=tuple(band) if band is not None else (12.0e3, 20.0e6),
            pn_mask_dbc_hz={float(k): float(v)
                            for k, v in (data.get("pn_mask_dbc_hz") or {}).items()},
            max_switching_time_s_target=float(
                data.get("max_switching_time_s_target", 1.0e-3)
            ),
            weights=dict(data.get("weights") or {
                "jitter": 1.0, "spur": 0.8, "cost": 0.1,
                "carrier": 2.0, "mask": 0.5, "switching": 0.3,
                "filter_band": 0.8, "dds_clock": 0.8, "dds_redundant": 0.4,
                "dds_nyquist": 1.5, "f_pfd": 0.8, "drive": 0.5,
                "spur_floor": 1.0, "datasheet": 1.0, "l1_review": 0.3,
            }),
            time_budget_s=float(data.get("time_budget_s", 30.0)),
            top_k=int(data.get("top_k", 5)),
            lambda_phys=float(data.get("lambda_phys", 0.5)),
            f_xo_hz=float(f_xo) if f_xo is not None else None,
            f_carrier_min_hz=float(f_min) if f_min is not None else None,
            f_carrier_max_hz=float(f_max) if f_max is not None else None,
        )

    # ----------------------------------------------------- range / tolerance
    def is_range_mode(self) -> bool:
        """True iff the user specified a frequency range to cover."""
        return (self.f_carrier_min_hz is not None
                and self.f_carrier_max_hz is not None)

    def effective_tolerance(self) -> float:
        """Carrier-match tolerance widened to enclose the range (if any).

        In range mode we want the search to consider any architecture whose
        natural carrier sits *anywhere inside* the user's band as in-spec.
        We therefore inflate ``f_carrier_tolerance`` by the half-range
        fraction so that a candidate landing on either edge of the band
        still passes the tolerance gate.
        """
        if not self.is_range_mode():
            return float(self.f_carrier_tolerance)
        fmin = float(self.f_carrier_min_hz)
        fmax = float(self.f_carrier_max_hz)
        centre = float(self.f_carrier_hz)
        half_frac = max(centre - fmin, fmax - centre) / centre
        return max(float(self.f_carrier_tolerance), half_frac)

    def eval_points_hz(self) -> list[float]:
        """Frequency points used for multi-point evaluation.

        Single-point mode -> ``[f_carrier_hz]`` (back-compat).
        Range mode        -> ``[fmin, centre, fmax]`` (3-point worst-case).
        """
        if not self.is_range_mode():
            return [float(self.f_carrier_hz)]
        return [
            float(self.f_carrier_min_hz),
            float(self.f_carrier_hz),
            float(self.f_carrier_max_hz),
        ]

    def carrier_in_tolerance(self, f_actual_hz: float) -> bool:
        """Return True iff ``f_actual_hz`` lies within the (effective) tolerance.

        In range mode the band itself is in-tolerance, plus the user's
        per-edge ``f_carrier_tolerance`` margin.
        """
        if f_actual_hz <= 0:
            return False
        if self.is_range_mode():
            fmin = float(self.f_carrier_min_hz) * (1.0 - self.f_carrier_tolerance)
            fmax = float(self.f_carrier_max_hz) * (1.0 + self.f_carrier_tolerance)
            return fmin <= f_actual_hz <= fmax
        ratio = f_actual_hz / self.f_carrier_hz
        return (1.0 - self.f_carrier_tolerance) <= ratio <= (1.0 + self.f_carrier_tolerance)
