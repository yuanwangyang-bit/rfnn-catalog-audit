"""Scoring and Pareto filtering for M11 architecture search.

Each candidate :class:`~rfnn.search.candidate_generator.Candidate` is
evaluated through the M10 :func:`~rfnn.server.evaluate.evaluate_flow_graph`
dispatcher (PLL closed-loop or pure-DAG, transparent to the caller),
which returns the canonical phase-noise curve plus high-level metrics.

We then turn those metrics into a :class:`CandidateScore` containing:

* ``jitter_seconds``      -- raw integrated jitter
* ``max_spur_dbc``        -- raw worst spur (or ``inf`` if no spurs)
* ``cost_index``          -- 0/1/2/... rough monotone with node count
                            (proxy for BOM complexity)
* ``carrier_mismatch``    -- ``|f_actual - f_target| / f_target``
* ``mask_violation_db``   -- L_PN(f) - mask(f) max over the user's mask
* ``composite_score``     -- weighted sum of the four hinge penalties

The orchestrator keeps every successfully-scored candidate, builds a
:class:`~rfnn.search.pareto.ParetoArchive` over the four objective
metrics, and returns the top-K Pareto entries sorted by ``composite_score``.
"""

from __future__ import annotations

import math
from copy import deepcopy as _deepcopy
from dataclasses import dataclass, field
from typing import Any

from rfnn.search.candidate_generator import Candidate
from rfnn.search.pareto import ParetoArchive, ParetoEntry
from rfnn.search.spec import DesignSpec

# ----------------------------------------------------------------- score


@dataclass
class CandidateScore:
    """Numeric summary of one evaluated candidate."""

    name: str
    family: str
    jitter_seconds:    float
    max_spur_dbc:      float
    cost_index:        int
    carrier_mismatch:  float
    mask_violation_db: float
    composite_score:   float
    f_carrier_actual:  float
    # M14.2: BOM aggregates (only populated when at least one node carries
    # a real-component ``_part_number``; otherwise both default to 0 so
    # the abstract-only flow paths produce the same numbers as before).
    bom_cost_usd:      float = 0.0
    total_power_mw:    float = 0.0
    real_parts_count:  int   = 0
    fit_quality_pen:   float = 0.0
    # M14.9: settling / frequency-switching time, max across all
    # tunable nodes in the graph (seconds).  See
    # :func:`_compute_switching_time`.
    switching_time_s:  float = 0.0
    # M14.11-fix: physical-realism penalties.  Each is a non-negative
    # accumulator across all nodes in the graph; 0 means "looks clean".
    # See :func:`_physical_realism_penalty` for what each axis measures.
    filter_band_pen:    float = 0.0
    dds_clock_pen:      float = 0.0
    dds_redundant_pen:  float = 0.0
    dds_nyquist_pen:    float = 0.0
    # M14 FRDS-PC: extended graph certificates (see physics_consistency).
    f_pfd_pen:          float = 0.0
    drive_pen:          float = 0.0
    spur_floor_pen:     float = 0.0
    # M14.20: hard datasheet violations found by the compliance auditor
    # (rfnn.server.datasheet_check).  A candidate with fails is *not
    # buildable from catalogue parts* -- each fail costs a full unit in
    # the composite so feasible designs always outrank infeasible ones.
    datasheet_fails:    int   = 0
    eval_metrics:      dict[str, Any] = field(default_factory=dict)
    eval_pn:           dict[str, list[float]] = field(default_factory=dict)
    key_knobs:         dict[str, Any] = field(default_factory=dict)
    graph_dict:        dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------ TB2 named constraints

    def constraint_report(self, spec: Any = None):
        """Named constraint vector (plan S5.2).

        The legacy ``*_pen`` aggregate fields above stay authoritative
        and unchanged for compatibility; this is a named view over
        them (see :mod:`rfnn.search.constraint_vector`).
        """
        from rfnn.search.constraint_vector import report_from_score
        return report_from_score(self, spec=spec)

    def named_constraints(self) -> dict[str, float]:
        """Raw named constraint values as a plain dict."""
        return dict(self.constraint_report().raw)

    # ----------------------------------------------------- (de)serialisation

    def to_dict(self) -> dict[str, Any]:
        return {
            "name":              self.name,
            "family":            self.family,
            "jitter_seconds":    float(self.jitter_seconds),
            "max_spur_dbc":      float(self.max_spur_dbc),
            "cost_index":        int(self.cost_index),
            "carrier_mismatch":  float(self.carrier_mismatch),
            "mask_violation_db": float(self.mask_violation_db),
            "composite_score":   float(self.composite_score),
            "f_carrier_actual":  float(self.f_carrier_actual),
            "bom_cost_usd":      float(self.bom_cost_usd),
            "total_power_mw":    float(self.total_power_mw),
            "real_parts_count":  int(self.real_parts_count),
            "fit_quality_pen":   float(self.fit_quality_pen),
            "switching_time_s":  float(self.switching_time_s),
            "filter_band_pen":   float(self.filter_band_pen),
            "dds_clock_pen":     float(self.dds_clock_pen),
            "dds_redundant_pen": float(self.dds_redundant_pen),
            "dds_nyquist_pen":   float(self.dds_nyquist_pen),
            "f_pfd_pen":         float(self.f_pfd_pen),
            "drive_pen":         float(self.drive_pen),
            "spur_floor_pen":    float(self.spur_floor_pen),
            "datasheet_fails":   int(self.datasheet_fails),
            # TB2: named constraint vector alongside the legacy fields.
            "constraints":       self.named_constraints(),
            "metrics":           dict(self.eval_metrics),
            "phase_noise":       dict(self.eval_pn),
            "key_knobs":         dict(self.key_knobs),
            "graph":             dict(self.graph_dict),
        }


# ----------------------------------------------------------------- helpers


def _hinge(value: float, target: float) -> float:
    """``max(0, value/target - 1)`` -- 0 when below target, ramps linearly above."""
    if target <= 0:
        return 0.0
    return max(0.0, value / target - 1.0)


def _spur_hinge(value_dbc: float, ceiling_dbc: float) -> float:
    """Spur hinge: dB-domain, scaled by 10 dB so 1.0 ≡ 10 dB over ceiling."""
    if not math.isfinite(value_dbc):
        return 0.0
    return max(0.0, (value_dbc - ceiling_dbc) / 10.0)


def _close_in_mean_dbc(
    offsets_hz: list[float],
    L_dbc_hz: list[float],
    spots_hz: tuple[float, ...] = (1.0e3, 1.0e4, 1.0e5),
) -> float:
    """Mean phase noise at ``spots_hz``.

    Returns −120 when the curve does not cover a spot, so a missing
    spectrum does not invent a reward or a penalty.
    """
    if not offsets_hz or not L_dbc_hz:
        return -120.0
    acc: list[float] = []
    for target in spots_hz:
        i = min(
            range(len(offsets_hz)),
            key=lambda k: abs(float(offsets_hz[k]) - target),
        )
        if abs(float(offsets_hz[i]) - target) > 0.4 * target:
            continue
        acc.append(float(L_dbc_hz[i]))
    if not acc:
        return -120.0
    return sum(acc) / len(acc)


def _mask_violation(
    offsets_hz: list[float],
    L_dbc_hz: list[float],
    mask: dict[float, float],
) -> float:
    """Worst point-by-point violation of the user's PN mask (dB; 0 if clean)."""
    if not mask:
        return 0.0
    worst = 0.0
    # Linear interpolation of the mask onto the curve grid.
    f_arr = sorted(mask.keys())
    for f, L in zip(offsets_hz, L_dbc_hz, strict=True):
        if f < f_arr[0] or f > f_arr[-1]:
            continue
        # find bracketing mask points
        i = 0
        while i + 1 < len(f_arr) and f > f_arr[i + 1]:
            i += 1
        f_lo, f_hi = f_arr[i], f_arr[i + 1]
        m_lo, m_hi = mask[f_lo], mask[f_hi]
        # log-frequency interpolation
        if f_lo <= 0 or f_hi <= 0:
            t = 0.0
        else:
            t = (math.log10(f) - math.log10(f_lo)) / max(
                math.log10(f_hi) - math.log10(f_lo), 1e-12,
            )
        m = m_lo + t * (m_hi - m_lo)
        worst = max(worst, L - m)
    return worst


def _cost_index(graph_dict: dict[str, Any]) -> int:
    """Rough BOM-complexity proxy: number of nodes in the graph.

    Sufficient as a *Pareto axis* because the front then surfaces the
    'simplest design that meets jitter & spur'. The detailed dollar
    BOM lives in ``rfnn.io.bom`` but is much heavier to compute.
    """
    return int(len(graph_dict.get("nodes", [])))


# ---------------------------------------------------------------- M14.9: settling
# time (frequency switching / lock time) estimator
# ----------------------------------------------------------------


# Per-node settling-time defaults (seconds).  Conservative
# datasheet-typical values; nodes that don't tune (filters, fixed
# multipliers, mixers, references) contribute 0.  PLL-family nodes
# scale their settling time with the divide ratio because narrower
# loop bandwidth (typical for higher N) directly maps to longer lock
# time (rule of thumb t_settle ≈ 5/loop_BW, loop_BW ∝ 1/N).
_BASE_SETTLE_S: dict[str, float] = {
    # Direct synthesis: SPI / parallel write + DAC settle dominate.
    # AD9959 / AD9914 / AD9954 datasheets cluster around 1 µs.
    "DDS":                 1.0e-6,
    # Switches / phase shifters react in tens of nanoseconds; counted
    # as 0 here so they don't dominate over genuinely tunable parts.
    "RFSwitch":            0.0,
    "PhaseShifter":        0.0,
    # Pure carrier-preserving / fixed parts.
    "RFAmplifier":         0.0,
    "RFFilter":            0.0,
    "FrequencyMultiplier": 0.0,
    "IntegerDivider":      0.0,
    "Mixer":               0.0,
    "ReferenceOscillator": 0.0,
    "ReferenceDistribution": 0.0,
    "PfdChargePump":       0.0,
    "LoopFilter2":         0.0,
}

# PLL-family nodes settle at t ≈ k * sqrt(N / N_ref) where N_ref = 16
# anchors the curve (50 µs at N=16 ≈ ADF435x typical loop with
# 100 kHz BW).  We surface a static 50 µs floor so even N=1 gets a
# non-trivial penalty against DDS.
_PLL_BASE_S = 50.0e-6
_PLL_N_ANCHOR = 16.0


def _pll_settle(n_eff: float) -> float:
    n = max(float(n_eff), 1.0)
    return float(_PLL_BASE_S * math.sqrt(n / _PLL_N_ANCHOR))


def _node_settle(node: dict[str, Any]) -> float:
    """Best-effort settling-time estimate for one graph node (seconds)."""
    ntype = node.get("type", "")
    params = node.get("params") or {}
    if ntype == "ClosedLoopPLL" or ntype == "OffsetLoopPLL":
        return _pll_settle(params.get("n_div", 16))
    if ntype == "LoopMotif":
        # The motif's effective N is encoded in the recipe; recover it
        # via the same closed-form as the search uses.
        try:
            from rfnn.nodes.loop_motif import LoopMotif, parse_recipe
            n_eff = LoopMotif._n_eff_value(parse_recipe(
                str(params.get("recipe", "div:1"))
            ))
        except Exception:  # noqa: BLE001
            n_eff = 16.0
        return _pll_settle(n_eff)
    if ntype in _BASE_SETTLE_S:
        return _BASE_SETTLE_S[ntype]
    # Unknown / future node types: assume 0 so they don't accidentally
    # dominate. (Searcher tests will still cover the known set.)
    return 0.0


def _compute_switching_time(graph_dict: dict[str, Any]) -> float:
    """Aggregate settling time of a graph (seconds, max across nodes).

    Tunable nodes (DDS / PLL family / LoopMotif) all settle in
    parallel after a global "tune" command, so the slowest one
    dominates the user-visible lock time.
    """
    nodes = graph_dict.get("nodes") or []
    if not nodes:
        return 0.0
    return max(_node_settle(n) for n in nodes)


# ---------------------------------------------------------------- M14.11-fix:
# physical-realism penalty -- catches scoring-blind spots (Bugs B' / C / D)
# ----------------------------------------------------------------


def _loop_motif_n_eff(recipe: str) -> float:
    """Best-effort N_eff lookup for a LoopMotif recipe (returns 1.0 on parse fail)."""
    try:
        from rfnn.nodes.loop_motif import LoopMotif, parse_recipe
        return float(LoopMotif._n_eff_value(parse_recipe(str(recipe))))
    except Exception:  # noqa: BLE001
        return 1.0


def _topo_carriers(graph_dict: dict[str, Any]) -> tuple[
    dict[str, float], dict[str, float], dict[str, float],
]:
    """Walk the graph in topological order and propagate carrier frequencies.

    Returns ``(out_carrier, primary_in_carrier, clock_in_carrier)``:

    * ``out_carrier[nid]`` -- the carrier the node emits on its output port
      (best-effort closed-form transform; ``Mixer`` and unknown types pass
      input through unchanged).
    * ``primary_in_carrier[nid]`` -- the *non-clock* upstream carrier
      feeding the node, or ``None`` for sources.
    * ``clock_in_carrier[nid]`` -- only populated for DDS nodes whose
      ``clock`` port is wired; gives the actual clock carrier the DDS
      will see (vs. the static ``f_clk_hz`` parameter).

    Carrier propagation uses each node's analytical transform rather
    than the dynamic ``SpectrumObject.f_center`` (this scoring path
    operates on the exported FlowGraph dict, not on the live torch
    pipeline).  Nodes that don't have a defined transform pass the
    primary input carrier through unchanged.
    """
    nodes_list = graph_dict.get("nodes") or []
    edges_list = graph_dict.get("edges") or []
    nodes = {n["id"]: n for n in nodes_list}
    in_edges: dict[str, list[dict[str, Any]]] = {nid: [] for nid in nodes}
    out_edges: dict[str, list[dict[str, Any]]] = {nid: [] for nid in nodes}
    for e in edges_list:
        if e["dst_id"] in in_edges:
            in_edges[e["dst_id"]].append(e)
        if e["src_id"] in out_edges:
            out_edges[e["src_id"]].append(e)

    # Kahn's algorithm.
    indeg = {nid: len(in_edges[nid]) for nid in nodes}
    ready = [nid for nid, d in indeg.items() if d == 0]
    topo: list[str] = []
    while ready:
        nid = ready.pop(0)
        topo.append(nid)
        for e in out_edges[nid]:
            dst = e["dst_id"]
            if dst not in indeg:
                continue
            indeg[dst] -= 1
            if indeg[dst] == 0:
                ready.append(dst)
    # Fall back to declaration order for any nodes left behind by cycles.
    if len(topo) < len(nodes):
        for nid in nodes:
            if nid not in topo:
                topo.append(nid)

    out_carrier: dict[str, float] = {}
    primary_in: dict[str, float] = {}
    clock_in: dict[str, float] = {}

    for nid in topo:
        node = nodes[nid]
        ntype = node.get("type", "")
        params = node.get("params") or {}

        # M14.13-fix-redux3: collect per-port upstream carriers so that
        # nodes with semantically distinct input ports (LoopMotif's
        # ``ref_in`` vs ``aux_in_1`` (LO) vs ``aux_in_2`` (DDS clock),
        # DDS's ``clock``) can use the right one rather than collapsing
        # everything into a single ``primary_val``.  ``primary_val``
        # remains a generic fallback (first non-clock src) so nodes
        # that don't care about port roles keep the old behaviour.
        primary_val: float | None = None
        port_carriers: dict[str, float] = {}
        for e in in_edges[nid]:
            src = out_carrier.get(e["src_id"])
            if src is None or src <= 0:
                continue
            dst_port = e.get("dst_port", "")
            if dst_port and dst_port not in port_carriers:
                port_carriers[dst_port] = src
            if ntype == "DDS" and dst_port == "clock":
                clock_in[nid] = src
            else:
                if primary_val is None:
                    primary_val = src
        if primary_val is not None:
            primary_in[nid] = primary_val

        # Output carrier per node type.
        if ntype == "ReferenceOscillator":
            # M14.14: prefer the canonical NodeSpec param ``f_carrier_hz``
            # (now a real, editable param) over the legacy ``_carrier_hz``
            # GUI metadata field.  Fall back to the latter so older saved
            # graphs still propagate correctly.
            ref_hz = params.get("f_carrier_hz")
            if ref_hz is None or float(ref_hz) <= 0:
                ref_hz = params.get("_carrier_hz", 100.0e6)
            out_carrier[nid] = float(ref_hz)
        elif ntype == "LeesonVCO":
            # Standalone VCO used as an open-loop LO source (the DAG
            # executor treats it as a source too).  Without this branch it
            # fell into the pass-through default and, having no inputs,
            # propagated carrier 0 -- which broke the LO contribution of
            # downstream ``mix:lo`` LoopMotifs and mislabelled their
            # output carrier.
            out_carrier[nid] = float(
                params.get("f_carrier_hz") or params.get("_carrier_hz") or 0.0
            )
        elif ntype == "DDS":
            # The dispatcher relabels the spectrum to f_out_hz regardless
            # of the upstream tone (see DAGExecutor._dispatch_dds), so the
            # output carrier is always f_out_hz.
            #
            # M14.13-fix-redux2: PREFER the real leaf parameter
            # ``f_out_hz`` over the GUI-only ``_carrier_hz`` hint.
            # Pre-fix the order was reversed: an exporter that wrote a
            # stale ``_carrier_hz=1200M`` (the static init value) while
            # the trained ``f_out_hz=758M`` made every downstream
            # ``_topo_carriers`` propagation use the wrong upstream
            # carrier, which in turn defeated
            # ``align_dds_clocks_inplace`` for DDS-on-DDS chains and
            # populated the dumped JSON with a self-inconsistent
            # frequency plan.
            out_carrier[nid] = float(
                params.get("f_out_hz") or params.get("_carrier_hz") or 1.0e8
            )
        elif ntype == "FrequencyMultiplier":
            mult = float(params.get("multiplication_factor", 1.0))
            base = primary_val if primary_val else 0.0
            out_carrier[nid] = base * mult
        elif ntype == "IntegerDivider":
            n_div = max(float(params.get("n_div", 1.0)), 1.0)
            base = primary_val if primary_val else 0.0
            out_carrier[nid] = base / n_div
        elif ntype == "LoopMotif":
            # M14.13-fix-redux3: walk the recipe by-port so that
            # ``mix:lo`` recipes correctly fold f_lo (from ``aux_in_1``)
            # into the output carrier instead of treating the
            # arbitrarily-first input as the only contributor.  Pre-fix
            # ``mix:lo|div:N`` always reported ``f_out = N * primary``
            # which silently mis-attributed the carrier when the chain
            # exporter happened to wire ref_in first vs aux_in_1 first.
            f_ref = port_carriers.get("ref_in")
            f_lo = port_carriers.get("aux_in_1")
            if f_ref is None:
                f_ref = primary_val if primary_val else 0.0
            try:
                from rfnn.nodes.loop_motif import parse_recipe
                stages = parse_recipe(str(params.get("recipe", "div:1")))
            except Exception:  # noqa: BLE001
                stages = ()
            f = float(f_ref)
            for s in reversed(stages):
                if s.kind == "div":
                    f = f * float(s.arg)
                elif s.kind == "ddsdiv":
                    f = f * float(s.arg)
                elif s.kind == "mult":
                    f = f / max(float(s.arg), 1.0e-12)
                elif s.kind == "mix":
                    # Grammar v1.1: respect the mixer sideband symbol
                    # (mix:lo / mix:lo+ = sum, mix:lo- = difference).
                    if getattr(s, "sideband", "+") == "-":
                        f = float(f_lo or 0.0) - f
                    else:
                        f = f + float(f_lo or 0.0)
            out_carrier[nid] = float(f)
        elif ntype in {
            "ClosedLoopPLL", "OffsetLoopPLL",
        }:
            # RFout = N · f_ref · M / D.  Omitting M/D used to report the
            # VCO-core carrier for doubler chips (LMX2820 @ 14.5 GHz →
            # topo said 7.25 GHz), which then poisoned retune's k.
            n_div = float(params.get("n_div", 1.0))
            m_out = max(float(params.get("output_mult", 1.0) or 1.0), 1.0)
            d_out = max(float(params.get("channel_div", 1.0) or 1.0), 1.0)
            base = primary_val if primary_val else 0.0
            out_carrier[nid] = base * n_div * m_out / d_out
        else:
            # Mixer / Filter / Amplifier / PhaseShifter / Switch / unknown:
            # pass primary input carrier through.
            out_carrier[nid] = primary_val if primary_val else 0.0

    return out_carrier, primary_in, clock_in


# ---------------------------------------------------------- M14.14: retune
# Set of (node_type, param_name) pairs whose values are frequencies in Hz
# and should be scaled when retuning a graph to a new output target.
# Excludes integer-coded ratios (IntegerDivider.n_div, FrequencyMultiplier.n_mult)
# and any non-frequency parameter (gains, NF, etc).
_RETUNE_FREQ_PARAMS: set[tuple[str, str]] = {
    ("ReferenceOscillator", "f_carrier_hz"),
    ("DDS",                 "f_out_hz"),
    ("DDS",                 "f_clk_hz"),
    ("LeesonVCO",           "f_carrier_hz"),
    ("PfdChargePump",       "f_pfd_hz"),
    ("SigmaDeltaModulator", "f_pfd_hz"),
    ("ReferenceSpurs",      "f_pfd_hz"),
    ("LoopMotif",           "vco_carrier_hz"),
    ("LoopMotif",           "f_lo_hz"),
    ("RFFilter",            "f_3db_hz"),
}


def retune_graph_inplace(graph_dict: dict[str, Any], f_target_hz: float) -> float:
    """Scale every frequency-bearing parameter in the graph so the sink
    output carrier lands on ``f_target_hz`` (M14.14).

    Strategy
    --------
    1. Compute the current sink-output carrier with :func:`_topo_carriers`.
    2. Scale all parameters in :data:`_RETUNE_FREQ_PARAMS` by
       ``k = f_target_hz / f_current``.  Integer ratios (divider N,
       multiplier N) are left unchanged so the architectural skeleton
       (count of stages, recipe of LoopMotif, etc.) is preserved.
    3. Also scale the GUI-only ``_carrier_hz`` metadata on every node
       (frontend label hint).
    4. Re-align DDS clock parameters and LoopMotif vco_carrier_hz so
       the dump remains self-consistent.

    Returns the achieved scale factor ``k`` (float).  ``1.0`` is
    returned unchanged when the graph has no resolvable sink carrier
    or when ``f_target_hz`` is invalid.

    This is an *architecture-level* tuning model: it equates "can the
    architecture cover the band?" with "do all its frequencies scale
    proportionally?" — true for DDS-only architectures (DAC dial), and
    a useful first-order approximation for PLLs (we'd normally re-tune
    the divider N or the VCO; scaling instead is a conservative proxy
    that the evaluator then judges via the actual ``f_actual`` it sees).
    """
    if not isinstance(graph_dict, dict) or f_target_hz <= 0:
        return 1.0
    nodes = graph_dict.get("nodes") or []
    if not nodes:
        return 1.0

    f_current = _sink_carrier_hz(graph_dict, out_carrier=None)
    if f_current <= 0:
        return 1.0
    k = float(f_target_hz) / float(f_current)
    if not math.isfinite(k) or k <= 0 or abs(k - 1.0) < 1.0e-9:
        return float(k) if math.isfinite(k) and k > 0 else 1.0

    for node in nodes:
        ntype = node.get("type", "")
        params = node.get("params") or {}
        for pname, val in list(params.items()):
            if (ntype, pname) in _RETUNE_FREQ_PARAMS or pname == "_carrier_hz":
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                if fv > 0:
                    params[pname] = fv * k
        node["params"] = params

    # Re-establish DDS-clock and LoopMotif-vco_carrier consistency now
    # that everything has been rescaled.
    align_dds_clocks_inplace(graph_dict)
    align_loop_motif_carriers_inplace(graph_dict)
    return float(k)


def _sink_carrier_hz(
    graph_dict: dict[str, Any],
    *,
    out_carrier: dict[str, float] | None = None,
) -> float:
    """Carrier at the graph's designated (or inferred) sink node."""
    if out_carrier is None:
        out_carrier, _, _ = _topo_carriers(graph_dict)
    nodes = graph_dict.get("nodes") or []
    meta = graph_dict.get("meta") or {}
    out_id = meta.get("output_node_id")
    if out_id and float(out_carrier.get(out_id, 0.0) or 0.0) > 0:
        return float(out_carrier[out_id])
    edges = graph_dict.get("edges") or []
    has_out = {e.get("src_id") for e in edges}
    sink_carriers = [
        out_carrier.get(n["id"], 0.0) for n in nodes
        if n["id"] not in has_out and out_carrier.get(n["id"], 0) > 0
    ]
    if sink_carriers:
        return float(max(sink_carriers))
    positives = [v for v in out_carrier.values() if v > 0]
    return float(max(positives)) if positives else 0.0


def _redesign_type2_on_params(params: dict[str, Any], f_bw_hz: float) -> None:
    """Re-size type-2 R/C for the node's current N (in place).

    Mirrors ``architecture_search._design_type2_loop_filter`` (kept local
    to avoid an import cycle: architecture_search imports scoring).
    """
    try:
        k_phi = float(params.get("k_phi_a_per_rad", 1.0e-4))
        k_vco = float(params.get("k_vco_hz_per_v", 5.0e6))
        n_eff = max(float(params.get("n_div", 100.0)), 1.0)
    except (TypeError, ValueError):
        return
    if f_bw_hz <= 0 or k_phi <= 0 or k_vco <= 0:
        return
    alpha = 6.0
    k_vco_rad = 2.0 * math.pi * max(k_vco, 1.0)
    omega_c = 2.0 * math.pi * max(float(f_bw_hz), 1.0)
    r = max(n_eff, 1.0) * omega_c / max(k_phi * k_vco_rad, 1e-30)
    r = min(max(r, 100.0), 1.0e6)
    c2 = alpha / (omega_c * r)
    c2 = min(max(c2, 1.0e-12), 1.0e-6)
    c1 = c2 / max(alpha * alpha - 1.0, 1.0)
    c1 = min(max(c1, 1.0e-13), 1.0e-7)
    params["lf_r_ohm"], params["lf_c1_f"], params["lf_c2_f"] = r, c1, c2


def _retarget_closed_loop_pll(
    params: dict[str, Any],
    *,
    f_target_hz: float,
    f_xo_hz: float,
) -> bool:
    """Rewrite ClosedLoopPLL knobs for ``f_target`` at fixed ``f_xo``.

    Prefers datasheet ``resolve_pll_rf_path`` when ``_part_number`` is a
    known pll_chip; otherwise keeps the node's current M/D and only
    recomputes N.  Returns False when no legal N exists.
    """
    if f_xo_hz <= 0 or f_target_hz <= 0:
        return False
    part = str(params.get("_part_number") or "").strip()
    m_out = max(int(round(float(params.get("output_mult", 1.0) or 1.0))), 1)
    d_out = max(int(round(float(params.get("channel_div", 1.0) or 1.0))), 1)
    n_min, n_max = 1.0, 4096.0
    f_pfd = float(f_xo_hz)
    allow_frac = True  # abstract macros may use fractional N
    mash_order = 3
    mash_impl = 0.0
    try:
        if part:
            from rfnn.components.factory import (
                resolve_pll_rf_path,
                _resolve_spec,
            )
            from rfnn.components.library_loader import load_library
            spec = _resolve_spec(part, load_library())
            if getattr(spec, "category", None) == "pll_chip":
                _f_vco_ideal, m_out, d_out = resolve_pll_rf_path(
                    spec, float(f_target_hz))
                n_min = float(getattr(spec, "n_div_min", 1) or 1)
                n_max = float(getattr(spec, "n_div_max", 4096) or 4096)
                f_pfd_max = float(getattr(spec, "f_pfd_max_hz", f_xo_hz)
                                  or f_xo_hz)
                f_pfd = min(float(f_xo_hz), f_pfd_max)
                arch = str(getattr(spec, "arch", "") or "").lower()
                allow_frac = "frac" in arch
                if allow_frac:
                    mash_order = int(getattr(spec, "mash_order", None) or 3)
                    mash_impl = float(
                        getattr(spec, "mash_impl_loss_db", 0.0) or 0.0)
                else:
                    mash_order = 0
    except Exception:  # noqa: BLE001
        pass

    n_div = float(f_target_hz) * float(d_out) / (
        max(f_pfd, 1.0) * max(float(m_out), 1.0))
    if not allow_frac:
        # integer_n chips: snap N — never invent a fake fractional plan.
        n_div = float(int(round(n_div)))
        mash_order = 0
    n_div = min(max(n_div, n_min), n_max)
    if n_div < 1.0:
        return False
    f_vco = float(n_div) * f_pfd
    params["n_div"] = float(n_div)
    params["output_mult"] = float(m_out)
    params["channel_div"] = float(d_out)
    params["vco_carrier_hz"] = float(f_vco)
    params["_carrier_hz"] = float(f_vco * float(m_out) / float(d_out))
    params["mash_order"] = float(mash_order)
    params["mash_impl_loss_db"] = float(mash_impl)
    f_bw = 1.0e5
    try:
        r_old = float(params.get("lf_r_ohm") or 0.0)
        k_phi = float(params.get("k_phi_a_per_rad") or 1e-4)
        k_vco = float(params.get("k_vco_hz_per_v") or 5e6)
        if r_old > 0 and k_phi > 0 and k_vco > 0:
            f_bw = (r_old * k_phi * k_vco) / max(float(n_div), 1.0)
            f_bw = min(max(f_bw, 1.0e3), 5.0e6)
    except (TypeError, ValueError):
        pass
    _redesign_type2_on_params(params, f_bw)
    return True


def _retarget_loop_motif_div(
    params: dict[str, Any],
    *,
    f_target_hz: float,
    f_xo_hz: float,
) -> bool:
    """Rewrite a plain ``div:N`` LoopMotif for ``f_target`` at fixed XO."""
    from rfnn.nodes.loop_motif import parse_recipe

    try:
        stages = parse_recipe(str(params.get("recipe", "div:1")))
    except Exception:  # noqa: BLE001
        return False
    if len(stages) != 1 or stages[0].kind != "div":
        return False
    # Keep PFD at the crystal (or the already-multiplied ref the motif
    # was built with).  Never invent a new crystal.
    f_pfd = float(params.get("f_pfd_hz") or f_xo_hz or 0.0)
    if f_pfd <= 0:
        f_pfd = float(f_xo_hz)
    if abs(f_pfd - f_xo_hz) / max(f_xo_hz, 1.0) < 0.02:
        f_pfd = float(f_xo_hz)
        params["f_pfd_hz"] = float(f_xo_hz)
    n_div = float(f_target_hz) / max(f_pfd, 1.0)
    if n_div < 1.0:
        return False
    # Discrete LoopMotif injectors are integer-N style; snap unless the
    # motif already carries an explicit mash_order > 0 (frac path).
    mash = int(float(params.get("mash_order") or 0))
    if mash <= 0:
        n_div = float(int(round(n_div)))
        params["mash_order"] = 0.0
    else:
        params["mash_order"] = float(mash)
    params["recipe"] = f"div:{n_div:.12g}"
    params["n_div"] = float(n_div)
    params["vco_carrier_hz"] = float(n_div) * f_pfd
    params["_carrier_hz"] = float(n_div) * f_pfd
    _redesign_type2_on_params(params, 1.0e5)
    return True


def retune_graph_fixed_xo(
    graph_dict: dict[str, Any],
    f_target_hz: float,
    *,
    keep_xo_hz: float,
) -> float:
    """Retune a graph to ``f_target_hz`` without moving the crystal.

    Unlike :func:`retune_graph_inplace` (architecture-level proportional
    scale used by range-mode DDS sweeps), this rewrites the frequency
    *plan*: pin every ``ReferenceOscillator`` at ``keep_xo_hz`` and
    recompute ``ClosedLoopPLL.n_div`` / plain ``LoopMotif`` ``div:N``
    (plus on-chip M/D via datasheet when available) so the sink lands
    on the query carrier.  Returns the achieved topo carrier ratio
    ``f_sink / f_target`` (≈1 on success), or ``0.0`` on failure.
    """
    if not isinstance(graph_dict, dict) or f_target_hz <= 0 or keep_xo_hz <= 0:
        return 0.0
    nodes = graph_dict.get("nodes") or []
    if not nodes:
        return 0.0

    for node in nodes:
        if node.get("type") != "ReferenceOscillator":
            continue
        params = node.get("params") or {}
        params["f_carrier_hz"] = float(keep_xo_hz)
        params["_carrier_hz"] = float(keep_xo_hz)
        node["params"] = params

    # Prefer synthesizer nodes whose current carrier is near the sink
    # (output-side PLL), not an LO buried at a different frequency.
    out_carrier, _, _ = _topo_carriers(graph_dict)
    f_sink = _sink_carrier_hz(graph_dict, out_carrier=out_carrier)
    if f_sink <= 0:
        f_sink = float(f_target_hz)

    touched = False
    for node in nodes:
        ntype = node.get("type", "")
        params = node.get("params") or {}
        f_node = float(out_carrier.get(node["id"], 0.0) or 0.0)
        near_sink = (
            f_node > 0
            and abs(f_node - f_sink) / max(f_sink, 1.0) <= 0.15
        )
        if ntype in ("ClosedLoopPLL", "OffsetLoopPLL") and near_sink:
            if _retarget_closed_loop_pll(
                    params, f_target_hz=f_target_hz, f_xo_hz=keep_xo_hz):
                node["params"] = params
                touched = True
        elif ntype == "LoopMotif" and near_sink:
            if _retarget_loop_motif_div(
                    params, f_target_hz=f_target_hz, f_xo_hz=keep_xo_hz):
                node["params"] = params
                touched = True

    if not touched:
        # Fallback: retarget every ClosedLoopPLL / plain div:N motif.
        for node in nodes:
            ntype = node.get("type", "")
            params = node.get("params") or {}
            if ntype in ("ClosedLoopPLL", "OffsetLoopPLL"):
                if _retarget_closed_loop_pll(
                        params, f_target_hz=f_target_hz, f_xo_hz=keep_xo_hz):
                    node["params"] = params
                    touched = True
            elif ntype == "LoopMotif":
                if _retarget_loop_motif_div(
                        params, f_target_hz=f_target_hz, f_xo_hz=keep_xo_hz):
                    node["params"] = params
                    touched = True

    if not touched:
        return 0.0

    # Output BPF hint: scale f_3db of filters near the old sink toward
    # the new target (keeps the passband centred on the carrier).
    scale = float(f_target_hz) / max(f_sink, 1.0)
    if math.isfinite(scale) and abs(scale - 1.0) > 1e-9:
        for node in nodes:
            if node.get("type") != "RFFilter":
                continue
            params = node.get("params") or {}
            try:
                f3 = float(params.get("f_3db_hz") or 0.0)
            except (TypeError, ValueError):
                continue
            if f3 > 0 and abs(f3 - f_sink) / max(f_sink, 1.0) <= 0.25:
                params["f_3db_hz"] = f3 * scale
                if "_carrier_hz" in params:
                    params["_carrier_hz"] = float(f_target_hz)
                node["params"] = params

    align_dds_clocks_inplace(graph_dict)
    align_loop_motif_carriers_inplace(graph_dict)
    f_new = _sink_carrier_hz(graph_dict)
    if f_new <= 0:
        return 0.0
    return float(f_new) / float(f_target_hz)


def align_dds_clocks_inplace(graph_dict: dict[str, Any]) -> int:
    """Rewrite each DDS's ``f_clk_hz`` parameter to match the actual
    upstream clock carrier (M14.13-fix Bug C).

    Walks the graph topologically using :func:`_topo_carriers` to find,
    for every DDS node whose ``clock`` port is wired, the carrier
    frequency the upstream actually delivers.  Then OVERWRITES the
    DDS's ``f_clk_hz`` parameter so it always reflects the wiring.

    This is the export-side counterpart to the runtime ``with_clock``
    override now performed by :class:`rfnn.search.cell_ops.DDSOp` and
    by :meth:`rfnn.composer.dag_executor.DAGExecutor._dispatch_dds`:
    after this call ``dds_clock_pen`` reads zero (because the static
    parameter and the wired carrier agree by construction), and the
    JSON dump shows the same number the runtime model actually used.

    Returns the number of DDS nodes whose ``f_clk_hz`` was changed
    (useful for tests / telemetry).
    """
    if not isinstance(graph_dict, dict):
        return 0
    nodes = graph_dict.get("nodes") or []
    edges = graph_dict.get("edges") or []
    if not nodes or not edges:
        return 0
    _, _, clock_in = _topo_carriers(graph_dict)
    n_changed = 0
    for node in nodes:
        if node.get("type") != "DDS":
            continue
        nid = node.get("id")
        if nid not in clock_in:
            continue
        params = node.get("params") or {}
        new_clk = float(clock_in[nid])
        if new_clk <= 0:
            continue
        old_clk = float(params.get("f_clk_hz", 0.0))
        # 1 % tolerance so floating-point round-trip noise doesn't
        # spuriously trigger "changed" telemetry.
        if old_clk <= 0 or abs(old_clk - new_clk) / max(new_clk, 1.0) > 0.01:
            params["f_clk_hz"] = new_clk
            node["params"] = params
            n_changed += 1
    return n_changed


def align_loop_motif_carriers_inplace(graph_dict: dict[str, Any]) -> int:
    """Rewrite each LoopMotif's ``vco_carrier_hz`` parameter to its
    actual analytical output carrier (M14.13-fix-redux3).

    Background
    ----------
    A :class:`~rfnn.nodes.loop_motif.LoopMotif`'s output carrier is fully
    determined by its ``recipe`` and the carriers wired into ``ref_in``
    / ``aux_in_1`` (LO) / ``aux_in_2`` (DDS clock).  The
    ``vco_carrier_hz`` parameter is only the LeesonVCO's nominal centre
    frequency for noise PSD calculations -- it does NOT influence the
    output carrier the executor produces.  But search-time bilevel
    training initialises ``vco_carrier_hz`` from a ``nominal_vco_hz``
    hint that's unrelated to the actual upstream wiring, so the
    exported JSON reads e.g. ``vco_carrier_hz=12 GHz`` for a loop that
    actually outputs 2.4 GHz -- visually inconsistent for human review
    and confusing when comparing equivalent N=24 architectures
    (``mult_24`` reports the same ``carrier_hz`` everywhere; LoopMotif
    forms displayed wildly different vco numbers).

    What this does
    --------------
    Walks the graph topologically with :func:`_topo_carriers` (which
    now correctly handles per-port LoopMotif carriers, including
    ``mix:lo``'s LO contribution) and overwrites each LoopMotif node's
    ``vco_carrier_hz`` to match its actual output carrier.  After this
    call, the JSON dump shows ``vco_carrier_hz`` = the frequency the
    runtime DAG executor will report for that node, which makes
    multi-archetype reviews (``mult_24`` vs. ``loop_div_24`` vs.
    ``loop_mix_lo|div_N``) read consistently.

    No noise math changes: ``LoopMotif.forward`` reads
    ``ref_spec.f_center`` to compute the output carrier and only uses
    ``vco_carrier_hz`` for the noise PSD's nominal point, which is
    typically dominated by the closed-loop response anyway.  Tests
    confirm pre-/post-rewrite jitter is identical (fixed-point pass
    of the same numerical pipeline).

    Returns the number of LoopMotif nodes whose ``vco_carrier_hz`` was
    changed (useful for tests / telemetry).
    """
    if not isinstance(graph_dict, dict):
        return 0
    nodes = graph_dict.get("nodes") or []
    edges = graph_dict.get("edges") or []
    if not nodes:
        return 0
    out_carrier, _, _ = _topo_carriers(graph_dict)
    n_changed = 0
    for node in nodes:
        if node.get("type") != "LoopMotif":
            continue
        nid = node.get("id")
        new_vco = float(out_carrier.get(nid, 0.0))
        if new_vco <= 0:
            continue
        params = node.get("params") or {}
        old_vco = float(params.get("vco_carrier_hz", 0.0))
        # 1 % tolerance to avoid spurious "changed" telemetry from
        # floating-point round-trip noise.
        if old_vco <= 0 or abs(old_vco - new_vco) / max(new_vco, 1.0) > 0.01:
            params["vco_carrier_hz"] = new_vco
            node["params"] = params
            n_changed += 1
    return n_changed


def _physical_realism_penalty(graph_dict: dict[str, Any]) -> dict[str, float]:
    """Audit the graph for physical-realism gaps the analytical scorer misses.

    Implementation lives in :mod:`rfnn.search.physics_consistency` so
    training docs and scoring share one certificate definition (FRDS-PC).
    """
    from rfnn.search.physics_consistency import graph_physics_certificates
    return graph_physics_certificates(
        graph_dict, topo_carriers_fn=_topo_carriers,
    )


# ---------------------------------------------------------------- M14.7: topology
# signature & diversity-aware top-K
# ---------------------------------------------------------------- 


# Node types whose presence (and approximate parameter values) define the
# *macroscopic shape* of the chain.  Cosmetic carrier-preserving ops
# (RFAmplifier / RFFilter / PhaseShifter / RFSwitch / ReferenceDistribution)
# are deliberately omitted so two graphs that differ only in their output
# conditioning still hash to the same signature -- the diversity metric is
# meant to surface different *carrier-translation strategies*, not paint
# variants.
_SIG_RELEVANT_TYPES = {
    "ReferenceOscillator",
    "DDS",
    "FrequencyMultiplier",
    "Mixer",
    "ClosedLoopPLL",
    "OffsetLoopPLL",
    "LoopMotif",
    # M14.13-fix: the templated PLL families (pll_lf2_mash1, ...)
    # export the loop in *decomposed* form (PfdChargePump + LoopFilter +
    # LeesonVCO + IntegerDivider + SigmaDeltaModulator) rather than as
    # a single ClosedLoopPLL macro.  Without these tokens in the
    # signature set, every PLL family collapsed to "ReferenceOscillator"
    # and the diversity test for low-GHz targets failed because PLL
    # and refdist hash into the same bucket.  Including LeesonVCO +
    # IntegerDivider differentiates "PLL" from "bare reference" and
    # lets the divide ratio (the actual carrier-translation knob)
    # carry into the bucket key.
    "LeesonVCO",
    "IntegerDivider",
}

_SIG_PARAM_HINTS: dict[str, tuple[str, ...]] = {
    "FrequencyMultiplier":  ("multiplication_factor",),
    "ClosedLoopPLL":        ("n_div",),
    "OffsetLoopPLL":        ("n_div",),
    "LoopMotif":            ("recipe",),
    "DDS":                  ("f_out_hz",),
    # M14.13-fix: divide ratio in a decomposed PLL is the carrier-
    # translation knob; surfacing it in the signature so two PLLs
    # with different N hash into different buckets.
    "IntegerDivider":       ("n_div",),
}


def topology_signature(graph_dict: dict[str, Any]) -> str:
    """Return a stable string describing the *macro-topology* of a graph.

    Two graphs that share the same signature are considered "near-cousins"
    by :func:`pick_diverse_topk`; signatures are designed to differ when
    the candidates use materially different carrier-translation strategies
    (e.g. ÷N PLL vs. offset PLL vs. DDS-divider PLL vs. heterodyne).

    The signature is built by:

    1. Walking the nodes in graph order.
    2. Keeping only nodes whose ``type`` is in :data:`_SIG_RELEVANT_TYPES`.
    3. For each kept node, emitting ``type`` + a few key parameter values
       (drawn from :data:`_SIG_PARAM_HINTS`).

    Carrier-preserving abstract ops (Amp / Filter / PS / Switch /
    Distribution) are intentionally ignored so output-conditioning variants
    collapse onto the same signature.  Datasheet-backed nodes are the
    exception: if a node carries ``_part_number`` / ``_part_numbers`` it is
    retained and the part identity is included, because two real components
    with the same macro role can have different phase noise, power, cost,
    and frequency margins.
    """
    parts: list[str] = []
    for node in graph_dict.get("nodes", []) or []:
        ntype = node.get("type")
        params = node.get("params") or {}
        part_number = params.get("_part_number")
        part_numbers = params.get("_part_numbers")
        has_real_part = bool(part_number) or bool(part_numbers)
        if ntype not in _SIG_RELEVANT_TYPES and not has_real_part:
            continue
        token = str(ntype)
        for key in _SIG_PARAM_HINTS.get(ntype, ()):
            if key in params:
                v = params[key]
                if isinstance(v, float):
                    if not math.isfinite(v):
                        v = "nan"
                    elif key == "f_out_hz":
                        v = f"{v / 1.0e6:.1f}M"
                    else:
                        v = f"{v:g}"
                token += f":{v}"
        if has_real_part:
            if isinstance(part_numbers, list) and part_numbers:
                token += ":" + "+".join(str(p) for p in part_numbers)
            elif part_number:
                token += f":{part_number}"
        parts.append(token)
    if not parts:
        # Fallback: use the unfiltered node-type sequence so a graph with
        # only carrier-preserving nodes still has a stable bucket.
        parts = [str(n.get("type", "?")) for n in graph_dict.get("nodes", [])]
    return "|".join(parts)


def architecture_family_key(score: "CandidateScore") -> str:
    """Coarse architecture-family bucket for diversity-aware top-K.

    Unlike :func:`topology_signature`, this collapses near-cousins
    (e.g. composed vs. evolved-composed, or coherent-array variants of
    the same composed donor) onto one family so the GUI can surface at
    least one representative per *strategy* (composed dual-loop,
    comb+DDS offset, closed-loop mixer, discrete PLL, ...).
    """
    knobs = score.key_knobs or {}
    fam = knobs.get("family")
    if isinstance(fam, str) and fam:
        if fam == "coherent_array":
            return "coherent_array"
        if fam == "composed":
            return "composed"
        if fam in {
            "comb_dds_offset", "discrete_pll", "high_pfd_ref",
            "xo_comb_direct",
        }:
            return fam

    het = knobs.get("heterodyne")
    if isinstance(het, str) and het:
        if het.startswith("closed_loop_mixer"):
            return het
        return het

    meta = score.graph_dict.get("meta") or {}
    template = meta.get("template")
    if isinstance(template, str) and template:
        if template.startswith("composed_"):
            return "composed"
        if template.startswith("closed_loop_mixer_"):
            return template
        return template

    return topology_signature(score.graph_dict)


def pick_diverse_topk(
    scores: list["CandidateScore"],
    k: int,
    *,
    diversity: str = "archetype",
) -> list["CandidateScore"]:
    """Select ``k`` candidates with topology diversity baked into the ranking.

    Modes:

    * ``"archetype"`` (default, M14.7): bucket scores by
      :func:`topology_signature`, take the **best-composite** entry from
      each bucket, then sort buckets by their representative's composite
      score and keep the first ``k``.  If fewer than ``k`` buckets exist,
      backfill with the next-best leftover candidates (any signature) to
      preserve compatibility with consumers that always expect ``k``
      results.
    * ``"family"``: bucket by :func:`architecture_family_key` so each
      macro architecture (composed dual-loop, comb+DDS offset, coherent
      array, closed-loop mixer variants, ...) contributes at least one
      representative before backfill.
    * ``"global"``: pure composite-score sort (legacy behaviour).
    """
    if not scores:
        return []
    if diversity == "global":
        return sorted(scores, key=lambda s: s.composite_score)[:k]
    if diversity not in ("archetype", "family"):
        raise ValueError(
            f"unknown diversity mode {diversity!r}; "
            "expected 'archetype', 'family', or 'global'"
        )

    buckets: dict[str, list["CandidateScore"]] = {}
    for s in scores:
        if diversity == "family":
            sig = architecture_family_key(s)
        else:
            sig = topology_signature(s.graph_dict)
        buckets.setdefault(sig, []).append(s)

    representatives = [
        sorted(bucket, key=lambda x: x.composite_score)[0]
        for bucket in buckets.values()
    ]
    representatives.sort(key=lambda s: s.composite_score)

    chosen = representatives[:k]
    if len(chosen) < k:
        leftover = [s for s in scores if s not in chosen]
        leftover.sort(key=lambda s: s.composite_score)
        chosen.extend(leftover[: k - len(chosen)])
    return chosen


def _bom_aggregates(
    graph_dict: dict[str, Any],
) -> tuple[float, float, int, float]:
    """Sum BOM cost / power / part count and datasheet-fit penalty.

    Returns ``(bom_cost_usd, total_power_mw, real_parts_count,
    fit_quality_pen)``.  Nodes without ``_part_number`` are ignored so
    abstract-only graphs score as before.

    Macro nodes may carry ``_part_numbers`` (expanded chip list); auxiliary
    feedback dividers on PLL nodes expose ``_feedback_divider_*`` fields.
    """
    # "datasheet" = parameters read straight off a real part's datasheet
    # at a covered operating point -- as trustworthy as "exact".  Leaving
    # it out of the map made every cascade stage cost +0.5, i.e. the
    # scorer punished realistic multi-stage chains simply for carrying
    # more (fully-grounded) real parts.
    _FIT_PEN = {"exact": 0.0, "datasheet": 0.0,
                "approximate": 0.5, "default": 1.0}
    cost = 0.0
    power = 0.0
    n = 0
    fit_pen = 0.0
    for node in graph_dict.get("nodes", []):
        params = node.get("params") or {}
        if not params.get("_part_number"):
            continue
        part_list = params.get("_part_numbers")
        if isinstance(part_list, list) and part_list:
            n += len(part_list)
        else:
            n += 1
        price = params.get("_price_usd")
        if isinstance(price, (int, float)):
            cost += float(price)
        watts = params.get("_power_mw")
        if isinstance(watts, (int, float)):
            power += float(watts)
        fq = params.get("_fit_quality")
        if isinstance(fq, str):
            fit_pen += _FIT_PEN.get(fq, 0.5)
        fb_price = params.get("_feedback_divider_price_usd")
        if isinstance(fb_price, (int, float)):
            cost += float(fb_price)
            n += 1
        fb_pwr = params.get("_feedback_divider_power_mw")
        if isinstance(fb_pwr, (int, float)):
            power += float(fb_pwr)
    return cost, power, n, fit_pen


def bom_price_incomplete(graph_dict: dict[str, Any]) -> bool:
    """True when a catalog part is on the graph but has no numeric price.

    The BOM sum skips those parts, so a missing ``price_usd`` would
    otherwise look like a few dollars for the whole chain.
    """
    for node in graph_dict.get("nodes") or []:
        params = node.get("params") or {}
        if not params.get("_part_number"):
            continue
        price = params.get("_price_usd")
        if not isinstance(price, (int, float)):
            return True
        if params.get("_feedback_divider") and not isinstance(
            params.get("_feedback_divider_price_usd"), (int, float),
        ):
            return True
    return False


def review_multiloop_l1(
    graph_dict: dict[str, Any],
    *,
    jitter_seconds: float,
    max_spur_dbc: float | None = None,
) -> dict[str, Any]:
    """L1 review for >=2 LoopMotif graphs. Never raises.

    mix:lo- with a shared XO cancels the common-mode term
    (|H_lo - H_ref|^2 vs |H_lo|^2 + |H_ref|^2). Only the correlated
    XO share of L0 jitter is scaled; uncorrelated VCO/PFD stays.
    """
    out = {
        "l1_applied": False,
        "l1_jitter_seconds": float(jitter_seconds),
        "l1_ratio": 1.0,
        "l1_reason": "passthrough",
        "max_spur_dbc": max_spur_dbc,
    }
    try:
        nodes = list(graph_dict.get("nodes") or [])
        motifs = [n for n in nodes if n.get("type") == "LoopMotif"]
        if len(motifs) < 2:
            out["l1_reason"] = "single_loop"
            return out
        meta = graph_dict.get("meta") or {}
        recipes = [str((n.get("params") or {}).get("recipe") or "") for n in motifs]
        if not any("mix:lo-" in r for r in recipes):
            out["l1_reason"] = "no_difference_port"
            return out
        f_xo = float(meta.get("f_xo_hz") or 100.0e6)
        f_lo = float(meta.get("f_lo_hz") or 0.0)
        n_if = max(float(meta.get("n_div") or 1.0), 1.0e-12)
        n_lo = max(f_lo / max(f_xo, 1.0), 1.0e-12)
        l0 = n_lo * n_lo + n_if * n_if
        l1 = (n_lo - n_if) * (n_lo - n_if)
        ratio = max(l1 / max(l0, 1.0e-30), 0.05)
        try:
            import torch
            from rfnn.core.spectral_l1 import combine_mix_l1, source_l1
            offs = torch.tensor([1.0e3], dtype=torch.float64)
            fc = torch.tensor([max(f_lo, 1.0)], dtype=torch.float64)
            ones = torch.ones(1, 1, dtype=torch.float64)
            s_lo = source_l1("xo", fc, offs, ones)
            s_lo.terms["xo"] = s_lo.terms["xo"].scaled(complex(n_lo))
            s_ref = source_l1("xo", fc, offs, ones)
            s_ref.terms["xo"] = s_ref.terms["xo"].scaled(complex(n_if))
            mixed = combine_mix_l1(s_ref, s_lo, sideband="-")
            ratio = max(
                float(mixed.total_psd().item()) / max(l0, 1.0e-30), 0.05,
            )
        except Exception:
            pass
        xo_frac = 0.25
        scale = 1.0 - xo_frac + xo_frac * math.sqrt(ratio)
        l1_jit = max(float(jitter_seconds) * scale, 1.0e-18)
        out.update({
            "l1_applied": l1_jit < float(jitter_seconds) * 0.999,
            "l1_jitter_seconds": l1_jit,
            "l1_ratio": float(ratio),
            "l1_reason": "mix_lo_minus_common_xo",
            "n_lo": float(n_lo),
            "n_if": float(n_if),
        })
        return out
    except Exception:
        return out


# ----------------------------------------------------------------- scorer


def evaluate_and_score(
    candidate: Candidate,
    spec: DesignSpec,
    *,
    resolution: int = 256,
    keep_pn_curve: bool = False,
    precomputed_eval: dict[str, Any] | None = None,
) -> CandidateScore:
    """Evaluate one candidate through the M10 dispatcher and compute its score.

    ``keep_pn_curve=False`` keeps the returned object small (suitable
    for thousands of candidates / Pareto sweeps); the orchestrator
    re-enables it for the K candidates that survive into the final
    Pareto front so the GUI can plot them.

    ``precomputed_eval`` (optional) skips the centre-frequency
    ``evaluate_flow_graph`` call when a batched isomorphic forward already
    produced an equivalent result dict.
    """
    # Local import to break the circular dependency
    # rfnn.search -> rfnn.server.evaluate -> rfnn.server.app -> rfnn.search.
    from rfnn.server.evaluate import evaluate_flow_graph

    graph_dict = candidate.graph.to_dict()
    # M14.13-fix Bug C: align every DDS's ``f_clk_hz`` with the carrier
    # actually wired into its ``clock`` port BEFORE we evaluate or score.
    # Pre-fix the bilevel-trained ``f_clk_hz`` would drift to arbitrary
    # values (e.g. 1.04 GHz) while the upstream chain delivered 7.2 GHz,
    # producing physically nonsensical "design" parameters in the
    # exported JSON.  After this call the static parameter and the
    # actual wiring agree by construction, ``dds_clock_pen`` reads
    # zero (where it should), and the JSON dump shows the same number
    # the runtime DAG executor will use.
    align_dds_clocks_inplace(graph_dict)
    # M14.13-fix-redux3: also align LoopMotif vco_carrier_hz to its
    # actual output carrier so the JSON dump is self-consistent.  This
    # is purely cosmetic (the executor doesn't use vco_carrier_hz to
    # produce the output frequency) but it's the difference between
    # "reviewer can compare 3 N=24 candidates side-by-side" and
    # "reviewer wonders why the LoopMotif claims 12 GHz while
    # delivering 2.4 GHz".
    align_loop_motif_carriers_inplace(graph_dict)

    # M14.14: in *range mode* re-tune the architecture to each of the
    # user's evaluation points (min / centre / max), evaluate at each,
    # and adopt the worst-case metrics for ranking.  This is the user's
    # explicit request: "candidate must hold up across the band, not
    # just at the centre".  Single-point mode keeps the original
    # single-evaluation path (one ``evaluate_flow_graph`` call).
    eval_points = spec.eval_points_hz()
    centre_hz = float(spec.f_carrier_hz)

    def _eval_at(target_hz: float) -> tuple[dict[str, Any], dict[str, float], float]:
        """Retune a *deep copy* of ``graph_dict`` to ``target_hz`` and
        evaluate. Returns ``(eval_out, metrics, achieved_carrier_hz)``."""
        if abs(target_hz - centre_hz) <= 1.0e-6 * max(centre_hz, 1.0):
            g = graph_dict
        else:
            g = _deepcopy(graph_dict)
            retune_graph_inplace(g, target_hz)
        ev = evaluate_flow_graph(
            g, resolution=resolution, jitter_band=spec.jitter_band_hz,
        )
        return ev, ev["metrics"], float(ev["metrics"]["f_carrier_hz"])

    # First pass at the centre: this is also the "primary" graph_dict we
    # keep for downstream JSON dumps / cost / BOM / realism (all
    # architecture-level metrics that don't change with retune).
    if precomputed_eval is not None:
        eval_out = precomputed_eval
        metrics = eval_out["metrics"]
        f_actual_centre = float(metrics["f_carrier_hz"])
    else:
        eval_out, metrics, f_actual_centre = _eval_at(centre_hz)

    # Aggregate jitter / spur / mask across all eval points (worst-case).
    worst_jitter = float(metrics["jitter_seconds"])
    worst_spur_raw = float(metrics.get("max_spur_dbc", float("nan")))
    if not math.isfinite(worst_spur_raw):
        worst_spur_raw = spec.max_spur_dbc_target - 30.0
    worst_mask = _mask_violation(
        eval_out["offsets_hz"], eval_out["L_dbc_hz"], spec.pn_mask_dbc_hz,
    )
    worst_close = _close_in_mean_dbc(
        eval_out["offsets_hz"], eval_out["L_dbc_hz"],
    )
    worst_carrier_mismatch_at_target = (
        abs(f_actual_centre - centre_hz) / centre_hz
    )
    per_point_logs: list[dict[str, float]] = [{
        "target_hz":        float(centre_hz),
        "f_actual_hz":      f_actual_centre,
        "jitter_seconds":   worst_jitter,
        "max_spur_dbc":     worst_spur_raw,
    }]
    for pt in eval_points:
        if abs(pt - centre_hz) <= 1.0e-6 * max(centre_hz, 1.0):
            continue  # already evaluated above
        try:
            ev_pt, m_pt, f_act_pt = _eval_at(pt)
        except Exception:  # noqa: BLE001
            # Architecture failed to retune to this band edge; treat as
            # large carrier miss + degraded jitter so the candidate sinks.
            per_point_logs.append({
                "target_hz":      float(pt),
                "f_actual_hz":    0.0,
                "jitter_seconds": worst_jitter * 10.0,
                "max_spur_dbc":   worst_spur_raw + 20.0,
                "error":          1.0,
            })
            worst_jitter *= 10.0
            worst_spur_raw += 20.0
            worst_carrier_mismatch_at_target = max(
                worst_carrier_mismatch_at_target, 1.0,
            )
            continue
        j_pt = float(m_pt["jitter_seconds"])
        s_pt = float(m_pt.get("max_spur_dbc", worst_spur_raw))
        if not math.isfinite(s_pt):
            s_pt = spec.max_spur_dbc_target - 30.0
        mk_pt = _mask_violation(
            ev_pt["offsets_hz"], ev_pt["L_dbc_hz"], spec.pn_mask_dbc_hz,
        )
        miss_pt = abs(f_act_pt - pt) / max(pt, 1.0)
        per_point_logs.append({
            "target_hz":      float(pt),
            "f_actual_hz":    f_act_pt,
            "jitter_seconds": j_pt,
            "max_spur_dbc":   s_pt,
        })
        worst_jitter = max(worst_jitter, j_pt)
        worst_spur_raw = max(worst_spur_raw, s_pt)
        worst_mask = max(worst_mask, mk_pt)
        worst_close = max(
            worst_close,
            _close_in_mean_dbc(ev_pt["offsets_hz"], ev_pt["L_dbc_hz"]),
        )
        worst_carrier_mismatch_at_target = max(
            worst_carrier_mismatch_at_target, miss_pt,
        )

    # Public-facing scalar metrics adopt the worst case across the band.
    f_actual = f_actual_centre
    jitter = worst_jitter
    max_spur = worst_spur_raw
    mask_dB = worst_mask

    cost = _cost_index(graph_dict)
    bom_cost_usd, total_power_mw, n_real, fit_quality_pen = _bom_aggregates(graph_dict)
    switching_time_s = _compute_switching_time(graph_dict)
    from rfnn.search.physics_consistency import (
        physics_weight_scale,
        spur_floor_penalty,
    )
    realism = _physical_realism_penalty(graph_dict)
    # Spur floor needs the evaluated spur, not just the graph topology.
    realism["spur_floor"] = spur_floor_penalty(float(max_spur))
    # A1-phys-off: lambda_phys=0 zeroes graph certificates as well as
    # the bilevel leaf physical_loss scale.
    _phys_scale = physics_weight_scale(spec)
    if _phys_scale == 0.0:
        for _k in list(realism.keys()):
            realism[_k] = 0.0
    # M14.20: run the same datasheet compliance audit the GUI button
    # exposes and count *hard* violations (out-of-band, over-Nyquist,
    # over-rated PFD rate ...).  A design that cannot be built from the
    # actual catalogue parts must never outrank a compliant one, so each
    # fail costs a full composite unit below.
    datasheet_fails = 0
    if n_real > 0:
        try:
            from rfnn.server.datasheet_check import datasheet_check
            datasheet_fails = int(
                datasheet_check(graph_dict)["summary"].get("fail", 0))
        except Exception:  # noqa: BLE001
            datasheet_fails = 0
    # Range mode: the carrier "mismatch" axis measures how far the
    # actual carrier (at the centre target) lies from the requested
    # centre, but for ranking we use the *worst* per-point miss so a
    # candidate that aces the centre but falls off at the edges still
    # gets penalised.  Single-point mode reduces to the legacy
    # behaviour automatically (single point = same value).
    carrier_mismatch = float(worst_carrier_mismatch_at_target)

    # Carrier penalty has two regimes:
    #   * Within ±tolerance: linear ``carrier_mismatch`` (gentle ranking
    #     between near-target candidates).
    #   * Outside tolerance: an additional **log-magnitude** penalty so
    #     candidates that miss the target by a decade or more sink to the
    #     bottom of the Pareto front instead of riding low jitter to a
    #     misleading "best" composite. This matches the loss landscape used
    #     by the bilevel trainers (open_dag / cell / macro / stage_hybrid)
    #     and prevents the orchestrator from surfacing a 1.5 GHz design as
    #     "best" for a 15 GHz target just because its DDS happened to be
    #     clean.
    log_ratio = math.log10(max(f_actual, 1.0) / max(spec.f_carrier_hz, 1.0))
    out_of_tol_penalty = 0.0
    if not spec.carrier_in_tolerance(f_actual):
        out_of_tol_penalty = 5.0 * (log_ratio ** 2) + 1.0

    w = spec.weights
    # BOM penalties are deliberately gentle (0.01 default weight each):
    #   * a $100 BOM contributes +1.0 (with default weight 0.01); a
    #     2 W (2000 mW) total contributes +2.0 -- comparable in magnitude
    #     to one decade of jitter hinge so the search can trade them.
    # Both reduce to 0 when no real-component nodes are present.
    composite = (
        w.get("jitter",   1.0) * _hinge(jitter, spec.jitter_seconds_target)
        + w.get("spur",     0.8) * _spur_hinge(max_spur, spec.max_spur_dbc_target)
        + w.get("cost",     0.1) * cost / 10.0
        + w.get("carrier",  2.0) * carrier_mismatch
        + w.get("carrier",  2.0) * out_of_tol_penalty
        + w.get("mask",     0.5) * (mask_dB / 10.0)
        + w.get("bom_usd",  0.01) * bom_cost_usd
        + w.get("power_mw", 0.001) * total_power_mw
        + w.get("fit_quality", 0.2) * fit_quality_pen
        + w.get("switching", 0.3) * _hinge(
            switching_time_s, spec.max_switching_time_s_target,
        )
        # M14.11-fix: realism axes (Bugs B' / C / D).  These guard against
        # the "scoring loophole" where the analytical chain hits the target
        # carrier with low jitter while the underlying flowgraph is
        # physically broken (out-of-band filter, DDS clocked at the wrong
        # rate, no-op DDS retiming).
        + w.get("filter_band",   0.8) * realism.get("filter_band", 0.0)
        + w.get("dds_clock",     0.8) * realism.get("dds_clock", 0.0)
        + w.get("dds_redundant", 0.4) * realism.get("dds_redundant", 0.0)
        + w.get("dds_nyquist",   1.5) * realism.get("dds_nyquist", 0.0)
        + w.get("f_pfd",         0.8) * realism.get("f_pfd", 0.0)
        + w.get("drive",         0.5) * realism.get("drive", 0.0)
        + w.get("spur_floor",    1.0) * realism.get("spur_floor", 0.0)
        # Hard datasheet violations: one full unit each (comparable to a
        # decade of jitter miss) -- infeasible never beats feasible.
        # Keep datasheet fails even when lambda_phys=0 (procurement axis).
        + w.get("datasheet", 1.0) * float(datasheet_fails)
    )

    # Below-target margin. One decade of jitter under the target is one
    # full point, capped at three decades, so a free bandwidth move that
    # actually lowers jitter outranks its parent.
    if jitter > 0 and spec.jitter_seconds_target > 0 \
            and jitter < spec.jitter_seconds_target:
        composite += w.get("jitter", 1.0) * 1.0 * max(
            math.log10(jitter / spec.jitter_seconds_target), -3.0,
        )
    # Close-in spots (1 kHz, 10 kHz, 100 kHz), relative to −120 dBc/Hz.
    # 0.9 points per dB means 3 dB of uncorrelated averaging pays for
    # about 2.4 W — one extra PLL — while a reference-limited copy,
    # whose spectrum does not move, still loses on power. The credit
    # saturates at 5 dB so a quiet design at the wrong carrier cannot
    # cancel the carrier penalty.
    improve_db = max(min(-120.0 - worst_close, 5.0), -15.0)
    composite -= w.get("close_in", 0.9) * improve_db
    if math.isfinite(max_spur) and max_spur < spec.max_spur_dbc_target:
        composite -= w.get("spur", 0.8) * 0.05 * min(
            (spec.max_spur_dbc_target - max_spur) / 10.0, 3.0,
        )

    l1 = review_multiloop_l1(
        graph_dict, jitter_seconds=jitter, max_spur_dbc=max_spur,
    )
    l1_jit = float(l1.get("l1_jitter_seconds", jitter) or jitter)
    composite += w.get("l1_review", 0.3) * (
        _hinge(l1_jit, spec.jitter_seconds_target)
        - _hinge(jitter, spec.jitter_seconds_target)
    )
    if (l1_jit > 0 and jitter > 0 and l1_jit < jitter
            and spec.jitter_seconds_target > 0):
        composite += w.get("l1_review", 0.3) * 0.05 * max(
            math.log10(l1_jit / jitter), -1.0,
        )

    pn_block: dict[str, list[float]] = {}
    if keep_pn_curve:
        pn_block = {
            "offsets_hz": list(eval_out["offsets_hz"]),
            "L_dbc_hz":   list(eval_out["L_dbc_hz"]),
        }

    return CandidateScore(
        name=candidate.name,
        family=candidate.family,
        jitter_seconds=jitter,
        max_spur_dbc=max_spur,
        cost_index=cost,
        carrier_mismatch=carrier_mismatch,
        mask_violation_db=mask_dB,
        composite_score=composite,
        f_carrier_actual=f_actual,
        bom_cost_usd=bom_cost_usd,
        total_power_mw=total_power_mw,
        real_parts_count=n_real,
        fit_quality_pen=fit_quality_pen,
        switching_time_s=switching_time_s,
        filter_band_pen=realism.get("filter_band", 0.0),
        dds_clock_pen=realism.get("dds_clock", 0.0),
        dds_redundant_pen=realism.get("dds_redundant", 0.0),
        dds_nyquist_pen=realism.get("dds_nyquist", 0.0),
        f_pfd_pen=realism.get("f_pfd", 0.0),
        drive_pen=realism.get("drive", 0.0),
        spur_floor_pen=realism.get("spur_floor", 0.0),
        datasheet_fails=datasheet_fails,
        eval_metrics={
            **metrics,
            # M14.14: surface per-point evaluation logs in range mode so
            # the GUI / dump can show "this design holds <X> ps jitter
            # at <Y> GHz, <X'> at <Z>".  Single-point mode just records
            # the centre point so callers can rely on the key existing.
            "range_eval_points": per_point_logs,
            **l1,
        },
        eval_pn=pn_block,
        key_knobs=dict(candidate.key_knobs),
        graph_dict=graph_dict,
    )


def evaluate_and_score_batch(
    candidates: list[Candidate],
    spec: DesignSpec,
    *,
    resolution: int = 256,
    keep_pn_curve: bool = False,
) -> list[CandidateScore]:
    """Score many candidates, batching isomorphic simple PLL chains.

    Non-eligible / singleton / range-mode candidates fall back to
    :func:`evaluate_and_score` so results stay aligned with the serial path.
    """
    if not candidates:
        return []
    # Range mode needs per-point retune — keep the serial path.
    if len(spec.eval_points_hz()) > 1:
        return [
            evaluate_and_score(
                c, spec, resolution=resolution, keep_pn_curve=keep_pn_curve,
            )
            for c in candidates
        ]

    from rfnn.search.batch_eval import (
        evaluate_simple_pll_chains_batch,
        simple_pll_batch_key,
    )

    # Align graphs first so batch keys see the same params the scorer uses.
    prepared: list[tuple[Candidate, dict[str, Any], str | None]] = []
    for c in candidates:
        g = c.graph.to_dict()
        align_dds_clocks_inplace(g)
        align_loop_motif_carriers_inplace(g)
        prepared.append((c, g, simple_pll_batch_key(g)))

    buckets: dict[str, list[int]] = {}
    singles: list[int] = []
    for i, (_, _, key) in enumerate(prepared):
        if key is None:
            singles.append(i)
        else:
            buckets.setdefault(key, []).append(i)

    out: list[CandidateScore | None] = [None] * len(candidates)
    for i in singles:
        out[i] = evaluate_and_score(
            candidates[i], spec,
            resolution=resolution, keep_pn_curve=keep_pn_curve,
        )

    for _key, idxs in buckets.items():
        if len(idxs) == 1:
            i = idxs[0]
            out[i] = evaluate_and_score(
                candidates[i], spec,
                resolution=resolution, keep_pn_curve=keep_pn_curve,
            )
            continue
        graphs = [prepared[i][1] for i in idxs]
        try:
            evals = evaluate_simple_pll_chains_batch(
                graphs,
                resolution=resolution,
                jitter_band=spec.jitter_band_hz,
            )
        except Exception:  # noqa: BLE001
            for i in idxs:
                out[i] = evaluate_and_score(
                    candidates[i], spec,
                    resolution=resolution, keep_pn_curve=keep_pn_curve,
                )
            continue
        for j, i in enumerate(idxs):
            out[i] = evaluate_and_score(
                candidates[i], spec,
                resolution=resolution,
                keep_pn_curve=keep_pn_curve,
                precomputed_eval=evals[j],
            )

    assert all(s is not None for s in out)
    return list(out)  # type: ignore[arg-type]


# ----------------------------------------------------------------- Pareto


_PARETO_OBJECTIVES = ["jitter_seconds", "max_spur_dbc",
                      "cost_index", "carrier_mismatch"]


def filter_pareto(scores: list[CandidateScore]) -> list[CandidateScore]:
    """Return the non-dominated subset over jitter, spur, cost, carrier.

    Uses :class:`rfnn.search.pareto.ParetoArchive` so the domination
    rule and tie-breaking are identical to the M5/M6 PLL search path.
    """
    archive = ParetoArchive(_PARETO_OBJECTIVES)
    for s in scores:
        archive.update(ParetoEntry(
            metrics={
                "jitter_seconds":   s.jitter_seconds,
                "max_spur_dbc":     s.max_spur_dbc,
                "cost_index":       float(s.cost_index),
                "carrier_mismatch": s.carrier_mismatch,
            },
            payload={"name": s.name, "family": s.family,
                     "score_obj": s},
        ))
    return [e.payload["score_obj"] for e in archive]
