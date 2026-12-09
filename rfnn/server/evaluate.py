"""Evaluation pipeline: FlowGraph -> phase-noise curve + metrics + BOM.

The GUI's main interactive loop is

    user edits a node parameter
        -> POST /api/flow_graph/evaluate
            -> dispatch on graph topology:
                * Frac-N PLL pattern  -> rebuild PLLSuperNet, closed-loop solve
                * pure DAG of M9.x RF nodes -> rfnn.composer.DAGExecutor
            -> read back PN curve, jitter, max-spur (and phase margin for PLL)
        -> render

so this module is where that work happens. For PLL graphs we always
evaluate at the *hard* (one-hot) architecture chosen in
``graph.meta["arch"]`` so the result the GUI displays is exactly what
would ship to silicon. For pure-DAG graphs (DDS chain, heterodyne
upconverter, phased-array element, reference distribution) we just walk
the graph topologically (M10.1).
"""

from __future__ import annotations

import math
import re
from typing import Any

import torch

from rfnn.composer import DAGExecutionError, DAGExecutor
from rfnn.core.spectrum import SpectrumObject
from rfnn.io.bom import build_bom
from rfnn.io.flow_graph import FlowGraph, flow_graph_to_supernet
from rfnn.losses.jitter import integrated_jitter_seconds
from rfnn.physics.stability import (
    crossover_and_phase_margin,
    open_loop,
)

# ----------------------------------------------------------------- dispatch


_PLL_CANONICAL_IDS = {"ref", "pfd", "lf", "vco", "div", "mash"}

_PLL_REF_SPUR_PRIOR_DBC = {
    # Conservative, first-order datasheet-grounded priors used only when
    # no explicit spur table exists.  They are deliberately not flattering:
    # a real submission should replace these with fractional/reference spur
    # models or bench measurements, but this avoids reporting "-300 dBc"
    # for real PLL chips whose spur behaviour is simply unmodelled.
    "LMX2820": -78.0,
    "ADF4371": -76.0,
    "ADF4377": -75.0,
    "LMX2594": -74.0,
    "LMX2595": -72.0,
}


_SPUR_PRIOR_FLOOR_DBC = -95.0
_LOOP_BW_ASSUMED_HZ = 1.0e6
_LOOP_SUPPRESSION_CAP_DB = 45.0
# Fallback rejection when the graph carries no analysable output BPF;
# practical stopband rejection is otherwise computed from the filter's
# own prototype response, capped by leakage/packaging limits.
_OUTPUT_BPF_REJECTION_FALLBACK_DB = 0.0
_OUTPUT_BPF_REJECTION_CAP_DB = 60.0
# Comb-line selection chains cascade two cavity/waveguide filters in
# practice; allow the pair to reach a deeper (but still leakage-bounded)
# total rejection than a single filter.
_COMB_CASCADED_BPF_REJECTION_CAP_DB = 85.0

_component_library_cache: Any = None


def _component_library():
    """Lazily load (and cache) the datasheet component library.

    Returns None when the library cannot be loaded so the spur prior falls
    back to its conservative defaults instead of failing evaluation.
    """
    global _component_library_cache
    if _component_library_cache is None:
        try:
            from rfnn.components import load_library
            _component_library_cache = load_library()
        except Exception:  # noqa: BLE001
            _component_library_cache = False
    return _component_library_cache or None


def _mixer_lo_to_if_isolation_db(part_number: str, f_lo_hz: float) -> float:
    """LO->IF port isolation (dB) from the mixer datasheet, at the isolation
    table point closest to the LO frequency.  Falls back to LO->RF isolation,
    then to a conservative 30 dB when no table exists."""
    lib = _component_library()
    if lib is not None and part_number:
        try:
            spec = lib.get("mixer", part_number)
            pts = list(getattr(spec, "isolation", []) or [])
            if pts:
                pt = min(pts, key=lambda p: abs(float(p.f_hz) - f_lo_hz))
                for field in ("lo_to_if_db", "lo_to_rf_db"):
                    val = getattr(pt, field, None)
                    if val is not None:
                        return float(val)
        except Exception:  # noqa: BLE001
            pass
    return 30.0


def _pll_chip_spur_floor_dbc(part_number: str) -> float:
    """Datasheet spur floor for a PLL chip; falls back to the curated prior
    table and then to -72 dBc."""
    lib = _component_library()
    if lib is not None and part_number:
        try:
            spec = lib.get("pll_chip", part_number)
            floor = getattr(spec, "spur_floor_dbc", None)
            if floor is not None:
                return float(floor)
        except Exception:  # noqa: BLE001
            pass
    return _PLL_REF_SPUR_PRIOR_DBC.get(part_number, -72.0)


def _loop_suppression_db(f_offset_hz: float) -> float:
    """First-order closed-loop rejection of a feedback-path spur at
    ``f_offset_hz`` from carrier (20 dB/decade above the loop bandwidth,
    capped)."""
    if f_offset_hz <= _LOOP_BW_ASSUMED_HZ:
        return 0.0
    return min(
        20.0 * math.log10(f_offset_hz / _LOOP_BW_ASSUMED_HZ),
        _LOOP_SUPPRESSION_CAP_DB,
    )


def _output_bpf_rejection_db(graph: FlowGraph, f_offset_hz: float) -> float:
    """Stopband rejection (dB) the graph's clean-up band-pass filter provides
    at ``f_offset_hz`` from the carrier, from the Butterworth prototype
    response of the strongest BPF present.  Capped at a practical leakage
    limit; 0 dB when the graph carries no analysable BPF."""
    if f_offset_hz <= 0:
        return _OUTPUT_BPF_REJECTION_FALLBACK_DB
    best: float | None = None
    for node in graph.nodes:
        if node.type != "RFFilter":
            continue
        p = node.params or {}
        if float(p.get("filter_type", 0.0)) < 0.5:
            continue
        f3 = float(p.get("f_3db_hz", 0.0))
        order = max(float(p.get("order", 3.0)), 1.0)
        if f3 <= 0:
            continue
        x = f_offset_hz / f3
        rej = 10.0 * math.log10(1.0 + x ** (2.0 * order))
        best = rej if best is None else max(best, rej)
    if best is None:
        return _OUTPUT_BPF_REJECTION_FALLBACK_DB
    return min(best, _OUTPUT_BPF_REJECTION_CAP_DB)


def _closed_loop_mixer_spur_prior_dbc(
    params: dict, *, bpf_rejection_db: float = _OUTPUT_BPF_REJECTION_FALLBACK_DB,
) -> float:
    """Datasheet-composed spur prior for offset-PLL / closed-loop mixer macros.

    The macro's ``_part_number`` is a composite string, but every constituent
    part has its own datasheet entry in the component library, so the estimate
    is built per-component:

    * **Reference spurs** -- multiplied by the small *IF* division ratio
      (typically 4-30) instead of the full ratio of an equivalent single-loop
      PLL (~100-150): 20*log10(N_if / 100) scaling on a -76 dBc discrete-PFD
      prior.
    * **Mixer LO feedthrough** -- the mixer's LO->IF isolation at the actual
      LO frequency (datasheet ``isolation[]`` table), assuming the LO drive
      sits ~10 dB above the wanted IF product, then attenuated by the
      closed-loop response at the IF offset and the output band-pass filter.
    * **PLL-driven LO** -- the LO chip's datasheet ``spur_floor_dbc`` folds
      into the loop through the mixer; its spurs sit at the LO's own PFD
      offset (>= f_pfd), far outside the offset-loop bandwidth, so they also
      get loop-suppressed.
    """
    n_if = 1.0
    recipe = str(params.get("recipe", ""))
    m = re.search(r"div:(\d+)", recipe)
    if m:
        try:
            n_if = max(float(m.group(1)), 1.0)
        except ValueError:
            n_if = 1.0
    f_pfd = float(params.get("f_pfd_hz", 100.0e6) or 100.0e6)
    f_if = n_if * f_pfd
    f_out = float(params.get("vco_carrier_hz", 0.0) or 0.0)
    f_lo = max(f_out - f_if, f_if)

    ref_spur = max(
        -76.0 + 20.0 * math.log10(n_if / 100.0),
        _SPUR_PRIOR_FLOOR_DBC,
    )

    iso_db = _mixer_lo_to_if_isolation_db(
        str(params.get("_mixer_part_number", "")), f_lo,
    )
    mixer_spur = max(
        10.0 - iso_db - _loop_suppression_db(f_if) - bpf_rejection_db,
        _SPUR_PRIOR_FLOOR_DBC,
    )

    est = max(ref_spur, mixer_spur)
    lo_kind = str(params.get("_lo_kind", ""))
    if lo_kind == "pll":
        lo_floor = _pll_chip_spur_floor_dbc(str(params.get("_lo_part_number", "")))
        lo_spur = max(
            lo_floor - _loop_suppression_db(f_pfd),
            _SPUR_PRIOR_FLOOR_DBC,
        )
        est = max(est, lo_spur)
    elif lo_kind == "pll_mult":
        # Multiplier-chain LO: the underlying PLL's reference spurs pass
        # through the xM multiplier with the same +20 log10(M) scaling as
        # phase noise, then fold into the loop at their PFD offset.  The
        # multiplier's own harmonic spurs sit at multiples of the PLL
        # carrier -- far outside the output BPF -- and are ignored here.
        lo_pll_part = str(
            params.get("_lo_pll_part_number", params.get("_lo_part_number", ""))
        )
        m_fac = max(float(params.get("_lo_mult_factor", 1.0) or 1.0), 1.0)
        lo_floor = _pll_chip_spur_floor_dbc(lo_pll_part)
        lo_spur = max(
            lo_floor + 20.0 * math.log10(m_fac) - _loop_suppression_db(f_pfd),
            _SPUR_PRIOR_FLOOR_DBC,
        )
        est = max(est, lo_spur)
    elif lo_kind in ("xo_mult", "composed"):
        # XO x SRD-comb LO (or a whole composed donor family acting as
        # LO): the residual LO-chain spurs (level pre-computed by the
        # injector into ``_lo_spur_dbc``; for composed LOs this is the
        # donor graph's own spur estimate) enter through the mixer and
        # are further attenuated by the offset loop's low-pass transfer
        # at their offset (approximated at f_pfd).
        lo_resid = params.get("_lo_spur_dbc")
        if lo_resid is not None:
            try:
                lo_spur = max(
                    float(lo_resid) - _loop_suppression_db(f_pfd),
                    _SPUR_PRIOR_FLOOR_DBC,
                )
                est = max(est, lo_spur)
            except (TypeError, ValueError):
                pass
    if str(params.get("_ref_kind", "")) == "dds":
        # DDS-referenced offset loop: within the loop bandwidth the DDS
        # spectrum transfers to the output 1:1 (N_eff = 1, no 20 log10 N
        # multiplication), so the DDS's residual spurs -- datasheet SFDR
        # scrubbed by the IF clean-up BPF, pre-computed by the injector
        # into ``_dds_spur_dbc`` -- appear at the output unsuppressed.
        dds_resid = params.get("_dds_spur_dbc")
        if dds_resid is not None:
            try:
                est = max(est, max(float(dds_resid), _SPUR_PRIOR_FLOOR_DBC))
            except (TypeError, ValueError):
                pass
    return est


def _estimate_real_part_spur_dbc(graph: FlowGraph) -> float:
    """Best-effort worst spur estimate for real-component DAG macros.

    Returns NaN when there is no datasheet-backed spur-prone node.  The
    estimate is intentionally simple and visible in the metrics via
    ``max_spur_estimated``; it should be treated as a ranking prior rather
    than measurement-grade evidence.
    """
    # Nodes feeding the LO port (``aux_in_1``) of a closed-loop mixer
    # LoopMotif are part of the LO chain: their spurs are offset from the
    # carrier by the LO/PLL frequency, rejected by the output BPF and
    # suppressed by the loop.  The LoopMotif's own prior already models
    # the LO contribution (via ``_lo_kind``), so skip their naked
    # per-node estimates to avoid double counting them unsuppressed.
    lo_chain_ids: set[str] = set()
    closed_loop_ids = {
        node.id for node in graph.nodes
        if node.type == "LoopMotif"
        and str((node.params or {}).get("_loop_kind", "")) == "closed_loop_mixer"
    }
    if closed_loop_ids:
        parents: dict[str, list[str]] = {}
        for edge in graph.edges:
            parents.setdefault(edge.dst_id, []).append(edge.src_id)
        # DDS-referenced offset loops also model their whole reference
        # chain (comb clock -> DDS -> IF BPF) inside the LoopMotif prior
        # via ``_dds_spur_dbc``; skip those nodes' naked estimates too.
        dds_ref_loop_ids = {
            node.id for node in graph.nodes
            if node.id in closed_loop_ids
            and str((node.params or {}).get("_ref_kind", "")) == "dds"
        }
        frontier = [
            edge.src_id for edge in graph.edges
            if (edge.dst_id in closed_loop_ids and edge.dst_port == "aux_in_1")
            or (edge.dst_id in dds_ref_loop_ids and edge.dst_port == "ref_in")
        ]
        while frontier:
            nid = frontier.pop()
            if nid in lo_chain_ids:
                continue
            lo_chain_ids.add(nid)
            frontier.extend(parents.get(nid, []))

    estimates: list[float] = []
    for node in graph.nodes:
        params = node.params or {}
        part = params.get("_part_number")
        if not part:
            continue
        if node.id in lo_chain_ids:
            continue
        ntype = node.type
        fit = str(params.get("_fit_quality", "")).lower()
        fit_pen = 3.0 if fit == "approximate" else 0.0
        # Post-multiplied sub-synthesizer (composed_post_mult): every
        # spur of the sub-band chain is amplified by +20 log10(M) when
        # the output multiplier lifts it to the final carrier.
        try:
            fit_pen += float(params.get("_post_mult_gain_db", 0.0) or 0.0)
        except (TypeError, ValueError):
            pass
        if ntype in ("ClosedLoopPLL", "OffsetLoopPLL", "LoopMotif"):
            if str(params.get("_loop_kind", "")) == "closed_loop_mixer":
                m_div = re.search(r"div:(\d+)", str(params.get("recipe", "")))
                n_if_val = float(m_div.group(1)) if m_div else 1.0
                f_pfd_val = float(params.get("f_pfd_hz", 100.0e6) or 100.0e6)
                bpf_rej = _output_bpf_rejection_db(graph, n_if_val * f_pfd_val)
                estimates.append(
                    _closed_loop_mixer_spur_prior_dbc(
                        params, bpf_rejection_db=bpf_rej,
                    ) + fit_pen
                )
                continue
            if str(params.get("_loop_kind", "")) == "discrete_pll":
                # Discrete integer-N PLL (real PFD/CP chip such as
                # HMC439 / HMC440 / HMC3716 + passive loop filter + real
                # VCO).  Discrete CPs have far lower leakage/mismatch
                # than integrated frac-N synthesizers, so reference
                # spurs are typically below -80 dBc at N ~ 150; scale
                # 20 log10(N) like any integer-N ref spur mechanism.
                m_div = re.search(r"div:(\d+)", str(params.get("recipe", "")))
                n_val = float(m_div.group(1)) if m_div else 150.0
                estimates.append(max(
                    -82.0 + 20.0 * math.log10(max(n_val, 1.0) / 150.0),
                    _SPUR_PRIOR_FLOOR_DBC,
                ) + fit_pen)
                continue
            base = _PLL_REF_SPUR_PRIOR_DBC.get(str(part), -72.0)
            n_div = params.get("n_div", params.get("n_eff", 1.0))
            try:
                n = max(float(n_div), 1.0)
            except (TypeError, ValueError):
                n = 1.0
            n_pen = max(0.0, 5.0 * math.log10(n / 100.0))
            estimates.append(base + n_pen + fit_pen)
        elif ntype == "FrequencyMultiplier":
            spacing = params.get("_comb_line_spacing_hz")
            if spacing is not None:
                # SRD / NLTL comb line: the neighbours at +/- spacing are
                # near-equal power (datasheet harmonic_suppression_db ~6)
                # and everything hangs on the line-selection BPF.  Use
                # the graph's actual BPF response at the line spacing,
                # with a cascaded-cavity leakage bound instead of the
                # generic 60 dB single-filter cap: comb-based synthesis
                # chains routinely cascade two selection filters.
                try:
                    sup = float(params.get("harmonic_suppression_db", 6.0))
                    rej = _output_bpf_rejection_db(graph, float(spacing))
                    if rej >= _OUTPUT_BPF_REJECTION_CAP_DB - 1e-6:
                        rej = min(
                            2.0 * rej, _COMB_CASCADED_BPF_REJECTION_CAP_DB,
                        )
                    estimates.append(max(
                        -sup - rej, _SPUR_PRIOR_FLOOR_DBC,
                    ) + fit_pen)
                except (TypeError, ValueError):
                    estimates.append(-55.0 + fit_pen)
            else:
                estimates.append(-55.0 + fit_pen)
        elif ntype == "Mixer":
            estimates.append(-60.0 + fit_pen)
    return max(estimates) if estimates else float("nan")


def _merge_spur_metric(graph: FlowGraph, spur_db: float) -> tuple[float, bool]:
    est = _estimate_real_part_spur_dbc(graph)
    if not math.isfinite(est):
        return spur_db, False
    if not math.isfinite(spur_db):
        return est, True
    return max(spur_db, est), True


def _is_pll_topology(graph: FlowGraph) -> bool:
    """True iff the graph carries the canonical Frac-N PLL pattern."""
    ids = {n.id for n in graph.nodes}
    return _PLL_CANONICAL_IDS.issubset(ids)


def _spec_for(graph: FlowGraph, resolution: int = 1024) -> SpectrumObject:
    """Build a SpectrumObject sized to the design's operating point."""
    f_carrier = float(graph.get_node("vco").params.get("f_carrier_hz", 2.4e9))
    return SpectrumObject.empty(
        batch=1,
        f_center=f_carrier,
        resolution=resolution,
        f_min=10.0,
        f_max=1.0e8,
    )


def evaluate_flow_graph(
    graph_dict: dict[str, Any],
    *,
    resolution: int = 1024,
    jitter_band: tuple[float, float] = (12.0e3, 20.0e6),
) -> dict[str, Any]:
    """Run a FlowGraph through the M5 super-net and return PN + metrics.

    Returns a JSON-friendly dict with::

        {
          "offsets_hz":   [f1, f2, ...],
          "L_dbc_hz":     [L1, L2, ...],
          "metrics": {
             "f_carrier_hz":    1.5e10,
             "f_pfd_hz":        2.0e8,
             "n_div":           75.2,
             "loop_bw_hz":      5.6e5,
             "phase_margin_deg":47.4,
             "jitter_seconds":  4.2e-13,
             "max_spur_dbc":   -114.1,
             "lf_order":        2,
             "mash_order":      3,
          }
        }

    Any internal ValueError / KeyError bubbles up; the FastAPI layer maps
    them to a 4xx response.
    """
    graph = FlowGraph.from_dict(graph_dict)

    # M10.3 dispatch: PLL topologies still go through the analytic super-net
    # (closed-loop feedback can't be lowered to a pure DAG); everything
    # else is handed to the generic topological executor.
    if not _is_pll_topology(graph):
        return _evaluate_dag_graph(
            graph, resolution=resolution, jitter_band=jitter_band
        )

    net = flow_graph_to_supernet(graph)
    spec = _spec_for(graph, resolution=resolution)

    with torch.no_grad():
        # Hard one-hot weights are guaranteed by flow_graph_to_supernet's
        # alpha = 10 setup; passing `tau=0.05, hard=True` would do the same
        # but at the cost of a Gumbel sample, which we want to avoid here.
        out = net(spec, tau=0.05, hard=True)
        L_dbc = out.to_dBcHz()[0].cpu()
        f = out.offsets.cpu()

        omega = 2.0 * math.pi * out.offsets
        # Use the chosen LF directly (one-hot alpha) for stability metrics.
        from rfnn.search.gumbel import alpha_to_probs
        w_lf = alpha_to_probs(net.alpha_lf)
        Z_mix = net._mix_lf_impedance(omega, w_lf)
        G = open_loop(
            Z_jw=Z_mix,
            K_phi=net.pfd_cp.k_phi,
            K_vco_rad=net.vco.K_vco_rad,
            N_div=net.divider.N,
            omega=omega,
        )
        omega_c, pm_rad = crossover_and_phase_margin(G, omega)
        jitter = integrated_jitter_seconds(
            out, f_low_hz=jitter_band[0], f_high_hz=jitter_band[1]
        )

        # Max spur from the spectrum's spur table; if no spurs were ever
        # written (no Spurs node in the graph), this is just -inf and we
        # surface NaN to keep the JSON simple.
        spurs_db = out.spurs_dBc()[0]
        finite = spurs_db[torch.isfinite(spurs_db)]
        spur_db = float(finite.max().item()) if finite.numel() > 0 else float("nan")
        spur_db, spur_estimated = _merge_spur_metric(graph, spur_db)

    arch = graph.meta.get("arch", {})
    metrics = {
        "f_carrier_hz":     float(net.vco.f_carrier.item()),
        "f_pfd_hz":         float(net.pfd_cp.f_pfd.item()),
        "n_div":            float(net.divider.N.item()),
        "loop_bw_hz":       float((omega_c / (2.0 * math.pi)).item()),
        "phase_margin_deg": float((pm_rad * 180.0 / math.pi).item()),
        "jitter_seconds":   float(jitter.item()),
        "max_spur_dbc":     spur_db,
        "max_spur_estimated": bool(spur_estimated),
        "lf_order":         int(arch.get("lf_order", 2)),
        "mash_order":       int(arch.get("mash_order", 3)),
    }
    if spur_estimated:
        metrics["spur_model"] = "heuristic_real_part_spur_v1"

    return {
        "offsets_hz": f.tolist(),
        "L_dbc_hz":   L_dbc.tolist(),
        "metrics":    metrics,
    }


def _evaluate_dag_graph(
    graph: FlowGraph,
    *,
    resolution: int,
    jitter_band: tuple[float, float],
) -> dict[str, Any]:
    """Evaluate a non-PLL flow graph via the M10 topological DAG executor.

    The returned shape matches the PLL path so the GUI can plot both
    without branching: ``offsets_hz`` / ``L_dbc_hz`` / ``metrics``. The
    metrics dict is a smaller subset (no PLL-specific stability numbers
    like phase margin or loop bandwidth) and adds a ``template`` /
    ``sink_node_id`` field so the UI can label the result.
    """
    # Override the default offset grid so plots from PLL and DAG paths
    # share the same x-axis (12 kHz - 20 MHz jitter band depends on this).
    meta = dict(graph.meta)
    meta.setdefault("offsets", {})
    meta["offsets"] = {
        **meta["offsets"],
        "f_min": 10.0,
        "f_max": 1.0e8,
        "resolution": int(resolution),
    }
    graph.meta = meta

    try:
        ex = DAGExecutor(graph)
        ex.execute()
        sink_id, spec = ex.sink_spectrum()
    except DAGExecutionError as exc:
        # Surface as a regular ValueError so the FastAPI layer turns it
        # into a clean 400 with the user-facing reason.
        raise ValueError(f"flow-graph DAG evaluation failed: {exc}") from exc

    with torch.no_grad():
        L_dbc = spec.to_dBcHz()[0].cpu()
        f = spec.offsets.cpu()
        jitter = integrated_jitter_seconds(
            spec, f_low_hz=jitter_band[0], f_high_hz=jitter_band[1]
        )
        spurs_db = spec.spurs_dBc()[0]
        finite = spurs_db[torch.isfinite(spurs_db)]
        spur_db = float(finite.max().item()) if finite.numel() > 0 else float("nan")
        spur_db, spur_estimated = _merge_spur_metric(graph, spur_db)

    metrics: dict[str, Any] = {
        "f_carrier_hz":   float(spec.f_center.item()),
        "jitter_seconds": float(jitter.item()),
        "max_spur_dbc":   spur_db,
        "max_spur_estimated": bool(spur_estimated),
        "sink_node_id":   sink_id,
        "template":       graph.meta.get("template", "custom_dag"),
    }
    if spur_estimated:
        metrics["spur_model"] = "heuristic_real_part_spur_v1"
    return {
        "offsets_hz": f.tolist(),
        "L_dbc_hz":   L_dbc.tolist(),
        "metrics":    metrics,
    }


def bom_for_flow_graph(graph_dict: dict[str, Any]) -> dict[str, Any]:
    """Build the BOM table for a flow graph and return it as JSON-ready dict."""
    graph = FlowGraph.from_dict(graph_dict)
    table = build_bom(graph)
    return table.to_dict()
