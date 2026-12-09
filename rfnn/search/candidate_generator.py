"""Candidate-architecture generator for M11 graph-level search.

Given a :class:`~rfnn.search.spec.DesignSpec`, this module enumerates a
small but useful set of *candidate* :class:`~rfnn.io.flow_graph.FlowGraph`
designs that could plausibly hit the target carrier frequency. We cover
five topology families:

* **Frac-N PLL** -- the classic charge-pump PLL (M1-M5). Sweeps the
  ``(lf_order, mash_order)`` 9-cell super-grid.
* **DDS chain** -- Crystal -> DDS -> clean-up BPF -> RF amp (M9.1).
  Reasonable only when the target frequency is well below ~500 MHz so
  that a sensible DAC clock exists.
* **Heterodyne up-converter** -- XO -> ×N -> BPF (LO branch) +
  DDS (IF branch) -> mixer -> output BPF (M10.2). Sweeps the LO
  multiplier ``N`` and picks ``f_if`` so that ``|N * f_xo - f_if|``
  matches ``f_carrier`` within tolerance.
* **Phased-array element** -- XO -> ×N -> BPF -> phase shifter ->
  SP{N}T -> driver amp (M10.2). Sweeps multiplier and phase-shifter
  resolution.
* **Reference distribution** -- XO -> 1:N buffer -> per-output amps
  (M10.2). Only emitted for sub-GHz targets where the user explicitly
  wants a clock-tree solution.

Each candidate carries enough metadata
(``family / key_knobs / template``) for the orchestrator to score and
rank it without re-inferring topology from the FlowGraph itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rfnn.io.flow_graph import FlowGraph, supernet_to_flow_graph
from rfnn.search.spec import DesignSpec

# ----------------------------------------------------------------- candidate


@dataclass
class Candidate:
    """One candidate architecture produced by :func:`generate_candidates`."""

    family:    str                  # "pll" / "dds_chain" / "heterodyne" / ...
    name:      str                  # human-readable, used as ID in outputs
    graph:     FlowGraph
    key_knobs: dict[str, Any]


# ----------------------------------------------------------------- helpers


def _pll_carrier_pfd(f_carrier_hz: float) -> tuple[float, int]:
    """Pick a (PFD frequency, integer divide ratio) pair for a PLL candidate.

    Heuristic: aim for a PFD around ``f_carrier / 100`` so the divider
    ratio sits in [50, 200] -- a commercial-PLL sweet spot. Snap PFD to
    common discrete values for reproducibility.
    """
    discrete = (10.0e6, 25.0e6, 50.0e6, 100.0e6, 200.0e6)
    target = f_carrier_hz / 100.0
    f_pfd = min(discrete, key=lambda f: abs(f - target))
    n_int = max(int(round(f_carrier_hz / f_pfd)), 4)
    return f_pfd, n_int


def _pll_candidates(spec: DesignSpec) -> list[Candidate]:
    """9 PLL candidates over (lf_order, mash_order) ∈ {2,3,4} × {1,2,3}."""
    if not (1.0e8 <= spec.f_carrier_hz <= 5.0e10):
        return []
    from rfnn.search.supernet import PLLSuperNet
    f_pfd, n_int = _pll_carrier_pfd(spec.f_carrier_hz)
    out: list[Candidate] = []
    for lf_order in (2, 3, 4):
        for mash_order in (1, 2, 3):
            net = PLLSuperNet(
                batch=1,
                f_carrier_hz=spec.f_carrier_hz,
                f_pfd_hz=f_pfd,
                n_int=n_int,
                k_frac=0,
                m_frac=4096,
            )
            graph = supernet_to_flow_graph(
                net, arch=(lf_order, mash_order),
                spec_meta={"source": "auto", "spec": spec.to_dict()},
            )
            out.append(Candidate(
                family="pll",
                name=f"pll_lf{lf_order}_mash{mash_order}",
                graph=graph,
                key_knobs={"lf_order": lf_order, "mash_order": mash_order,
                           "f_pfd_hz": f_pfd, "n_int": n_int},
            ))
    return out


def _dds_candidates(spec: DesignSpec) -> list[Candidate]:
    """DDS chain candidates -- only when f_carrier is well below f_clk_max/2."""
    if spec.f_carrier_hz > 5.0e8:
        return []
    from rfnn.composer import dds_chain_graph
    out: list[Candidate] = []
    # DAC bits sweep gives us "premium / mid / budget" variants that
    # Pareto-trade cost vs PN floor.
    for f_clk_hz, dac_bits in ((4.0e9, 14), (2.0e9, 12), (1.0e9, 10)):
        if spec.f_carrier_hz > 0.4 * f_clk_hz:
            continue
        graph = dds_chain_graph(f_clk_hz=f_clk_hz, f_out_hz=spec.f_carrier_hz)
        # Override DAC bits in the DDS node params after the template ran.
        for n in graph.nodes:
            if n.type == "DDS":
                n.params["dac_bits"] = float(dac_bits)
        out.append(Candidate(
            family="dds_chain",
            name=f"dds_clk{int(f_clk_hz/1e6)}M_dac{dac_bits}b",
            graph=graph,
            key_knobs={"f_clk_hz": f_clk_hz, "dac_bits": dac_bits},
        ))
    return out


def _heterodyne_candidates(spec: DesignSpec) -> list[Candidate]:
    """Heterodyne candidates: for each "nice" IF, pick the LO multiplier N
    that lands ``|N * f_xo - f_if|`` on the target carrier. Up to two
    candidates per IF (low-side and high-side LO).
    """
    if not (5.0e8 <= spec.f_carrier_hz <= 5.0e10):
        return []
    from rfnn.composer import heterodyne_upconverter_graph
    out: list[Candidate] = []
    f_xo = 100.0e6
    # Common IFs for clean DDS operation (DDS f_out_hz must stay in
    # the [1 kHz, 5 GHz] param range; we keep IF below 400 MHz to leave
    # plenty of DAC headroom).
    if_grid = (50.0e6, 100.0e6, 200.0e6, 300.0e6)
    seen_n: set[int] = set()
    for f_if in if_grid:
        for sign in (+1, -1):
            f_lo_target = spec.f_carrier_hz + sign * f_if
            if f_lo_target <= 0:
                continue
            lo_mult_n = max(int(round(f_lo_target / f_xo)), 2)
            if lo_mult_n in seen_n:
                continue
            f_lo = lo_mult_n * f_xo
            f_actual = abs(f_lo - f_if)
            if not spec.carrier_in_tolerance(f_actual):
                continue
            seen_n.add(lo_mult_n)
            graph = heterodyne_upconverter_graph(
                f_xo_hz=f_xo, lo_mult_n=lo_mult_n, f_if_hz=f_if,
            )
            out.append(Candidate(
                family="heterodyne",
                name=f"het_xN{lo_mult_n}_if{int(f_if/1e6)}M",
                graph=graph,
                key_knobs={"lo_mult_n": lo_mult_n, "f_if_hz": f_if,
                           "f_lo_hz": f_lo},
            ))
    return out


def _phased_array_candidates(spec: DesignSpec) -> list[Candidate]:
    """Phased-array T/R element candidates -- microwave / mm-wave only."""
    if not (1.0e9 <= spec.f_carrier_hz <= 1.0e11):
        return []
    from rfnn.composer import phased_array_element_graph
    f_xo = 100.0e6
    # Pick the integer multiplier nearest to the target carrier; clip to
    # the FrequencyMultiplier param range [2, 32]. For higher mm-wave
    # targets we cascade an outer x16 in the multiplier param too (the
    # node's "multiplication_factor" upper bound is 32 -- so we cap at
    # 32 and let the carrier_in_tolerance filter reject misfits).
    n_target = max(int(round(spec.f_carrier_hz / f_xo)), 2)
    n_target = min(n_target, 32)
    f_actual = n_target * f_xo
    if not spec.carrier_in_tolerance(f_actual):
        return []
    out: list[Candidate] = []
    for ps_bits in (4, 6, 8):
        graph = phased_array_element_graph(
            f_xo_hz=f_xo, lo_mult_n=n_target, ps_bits=ps_bits,
        )
        out.append(Candidate(
            family="phased_array",
            name=f"pa_xN{n_target}_ps{ps_bits}b",
            graph=graph,
            key_knobs={"lo_mult_n": n_target, "ps_bits": ps_bits,
                       "sw_throws": 4},
        ))
    return out


def _ref_distribution_candidates(spec: DesignSpec) -> list[Candidate]:
    """Reference-distribution-tree candidates -- only for low-frequency targets."""
    if spec.f_carrier_hz > 1.0e9:
        return []
    from rfnn.composer import reference_distribution_tree_graph
    out: list[Candidate] = []
    for n_out in (2, 4, 8):
        graph = reference_distribution_tree_graph(
            f_xo_hz=spec.f_carrier_hz, num_outputs=n_out,
        )
        out.append(Candidate(
            family="reference_distribution",
            name=f"refdist_{n_out}out",
            graph=graph,
            key_knobs={"num_outputs": n_out},
        ))
    return out


# ----------------------------------------------------------------- public


def generate_candidates(spec: DesignSpec) -> list[Candidate]:
    """Enumerate every candidate FlowGraph that *might* satisfy ``spec``.

    The returned list is intentionally small (~10-30 entries for a given
    spec); the orchestrator then evaluates each via the M10 dispatcher
    and Pareto-filters the results. Pure-DAG families that fail the
    carrier tolerance check are dropped here to save evaluator time;
    PLL candidates are always emitted (their carrier is exact by
    construction).
    """
    out: list[Candidate] = []
    out.extend(_pll_candidates(spec))
    out.extend(_dds_candidates(spec))
    out.extend(_heterodyne_candidates(spec))
    out.extend(_phased_array_candidates(spec))
    out.extend(_ref_distribution_candidates(spec))
    if not out:
        raise ValueError(
            f"no candidate topology family covers f_carrier={spec.f_carrier_hz:.3e} Hz; "
            "try widening f_carrier_tolerance or reconsider the target."
        )
    return out
