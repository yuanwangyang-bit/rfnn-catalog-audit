"""Shared hard-evaluation protocol helpers (research plan §2.1).

These predicates were historically defined in ``scripts/benchmark_mwcl.py``;
they are promoted into the library so every search method (gradient or
black-box baseline) and the TA1 gap diagnostics judge candidates with the
*same* spec-hit / engineer-rule / plausibility logic.  The benchmark
scripts now import from here.
"""

from __future__ import annotations

import math
from typing import Any

from rfnn.search.spec import DesignSpec

_PLL_TYPES = frozenset({"ClosedLoopPLL", "OffsetLoopPLL", "LoopMotif"})


def _has_pll_like(graph_dict: dict[str, Any]) -> bool:
    for node in graph_dict.get("nodes", []) or []:
        if node.get("type") in _PLL_TYPES:
            return True
    return False


def _mult_factors(graph_dict: dict[str, Any]) -> list[int]:
    factors: list[int] = []
    for node in graph_dict.get("nodes", []) or []:
        if node.get("type") != "FrequencyMultiplier":
            continue
        params = node.get("params") or {}
        raw = params.get("multiplication_factor", params.get("n_mult", 1))
        try:
            n = int(round(float(raw)))
        except (TypeError, ValueError):
            n = 1
        factors.append(max(1, n))
    return factors


def is_implausible_topology(
    graph_dict: dict[str, Any],
    spec: DesignSpec,
    *,
    baseline: str,
) -> tuple[bool, str]:
    """Heuristic flag for physically dubious open-loop multiplier chains."""
    has_pll = _has_pll_like(graph_dict)
    mults = _mult_factors(graph_dict)

    if mults and not has_pll:
        max_mult = max(mults)
        prod = 1
        for m in mults:
            prod *= m
        if max_mult > 32:
            return True, f"open_loop_mult_N={max_mult}>32"
        if prod > 64:
            return True, f"open_loop_mult_product={prod}>64"
        if len(mults) >= 2 and max_mult >= 16:
            return True, f"stacked_mult_chain={list(mults)}"

        f_xo = float(spec.f_xo_hz or 100e6)
        needed = float(spec.f_carrier_hz) / f_xo
        if prod >= max(needed * 0.75, 48.0) and max_mult >= 32:
            return True, f"mult_only_ratio~{prod:.0f}_need~{needed:.0f}"

    if baseline == "abstract" and mults and max(mults) >= 64:
        return True, f"abstract_extreme_mult_N={max(mults)}"

    return False, ""


def violates_engineer_rules(
    graph_dict: dict[str, Any],
    spec: DesignSpec,
) -> tuple[bool, str]:
    """Practicing-engineer checklist used in Route~A evaluation.

    R1: no open-loop ``FrequencyMultiplier`` with $N>32$ unless a PLL macro
    is present.
    R2: mm-wave targets (fc/fref>32) must not rely on a
    multiplier-only chain without mixer or PLL.
    R3: stacked multipliers with $N\\ge 16$ and no PLL are rejected.
    """
    has_pll = _has_pll_like(graph_dict)
    has_mixer = any(
        n.get("type") == "Mixer" for n in graph_dict.get("nodes", []) or []
    )
    mults = _mult_factors(graph_dict)
    f_xo = float(spec.f_xo_hz or 100e6)
    needed_n = float(spec.f_carrier_hz) / f_xo

    if mults and not has_pll:
        max_mult = max(mults)
        if max_mult > 32:
            return True, "R1_mult_N>32_without_PLL"
        prod = 1
        for m in mults:
            prod *= m
        if len(mults) >= 2 and max_mult >= 16:
            return True, "R3_stacked_mult_without_PLL"
        if needed_n > 32 and not has_mixer and prod >= needed_n * 0.5:
            return True, "R2_mm_wave_mult_only"

    if needed_n > 32 and not has_pll and mults and max(mults) > 32:
        return True, "R1_high_N_open_loop"

    return False, ""


def meets_spec(score: Any, spec: DesignSpec) -> bool:
    """Hard spec-hit predicate on a ``CandidateScore``."""
    if not math.isfinite(score.jitter_seconds):
        return False
    if score.jitter_seconds > float(spec.jitter_seconds_target):
        return False
    if math.isfinite(score.max_spur_dbc):
        if score.max_spur_dbc > float(spec.max_spur_dbc_target):
            return False
    if not spec.carrier_in_tolerance(float(score.f_carrier_actual)):
        return False
    return True


def carrier_oob_severe(score: Any, spec: DesignSpec) -> bool:
    if float(score.f_carrier_actual) <= 0:
        return True
    return not spec.carrier_in_tolerance(float(score.f_carrier_actual))


def is_feasible(score: Any, spec: DesignSpec) -> bool:
    """Feasibility predicate used by TA2 baselines (first-feasible metrics).

    Feasible = meets the spec targets AND passes the engineer rules AND
    has no datasheet failures.  This is deliberately stricter than
    ``meets_spec`` alone (plan §4.3 "硬导出规格命中率" + "工程违规率").
    """
    if not meets_spec(score, spec):
        return False
    graph_dict = getattr(score, "graph_dict", None)
    if graph_dict:
        viol, _ = violates_engineer_rules(graph_dict, spec)
        if viol:
            return False
    if int(getattr(score, "datasheet_fails", 0) or 0) > 0:
        return False
    return True
