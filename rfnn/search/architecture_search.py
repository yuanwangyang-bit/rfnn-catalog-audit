"""Spec-driven graph-level architecture search orchestrator (M11 + M12 + M13).

Modes:

* ``"templated"`` (M11) -- enumerate parameterised template instances,
  evaluate each through the M10 dispatcher, Pareto-filter, return top-K.
  Fast (~1-2 s) but limited to the hand-picked topology library.

* ``"macro_gumbel"`` (M12.1) -- spin up a :class:`MacroSuperNet` whose
  family logits ``α`` are trained jointly with leaf parameters ``θ``.
  After bilevel training, the argmax family is exported and re-evaluated
  through the standard scoring stack. ~5-15 s per spec.

* ``"cell_gumbel"`` (M12.2) -- :class:`DAGCellSuperNet` (Source -> Mult
  -> Process×3 -> Amp) trained the same way. Each cell's argmax produces
  a flat exported FlowGraph. ~5-15 s per spec.

* ``"open_dag"`` (M13.1 + M13.2 + M13.4 + M13.5) --
  :class:`OpenDAGCellSuperNet` with a **rich op pool** (Identity /
  Amp / Filter / PS / Mult-N / DDS / Mixer / **PLL macro** ladder),
  **per-slot Gumbel predecessor selection** so 2-input ops (mixer)
  can pull from any earlier slot, optional **second source slot** and
  **depth Gumbel** (M13.4) to explore hybrid sources and adaptive
  pipeline length. The PLL macro op (M13.5) lets the search insert
  closed-loop PLLs at arbitrary positions, including stacked
  ``DDS -> PLL -> Mixer -> PLL`` translation loops, without ever
  drawing an explicit feedback edge. This is the most flexible mode
  for discovering *truly novel* topologies. ~30-90 s per spec.

* ``"stage_hybrid"`` (M13.3) -- :class:`StageHybridSuperNet` decomposes
  the chain into ``reference`` -> ``synthesis`` -> ``output`` stages,
  each with a stage-specific op pool (clean-up, carrier translation,
  conditioning) and an independent Gumbel selector. Often finds clean
  cross-family hybrids ("DDS-cleaned XO -> PLL synthesis -> output
  filter") faster than open_dag because the macroscopic role of each
  stage is hard-coded. ~20-60 s per spec.

* ``"auto"`` -- run every mode above and return the union of their
  Pareto-front candidates. Best quality, slowest (~1.5-2.5 min per spec).

All modes return :class:`ArchitectureSearchResult` objects with
identical schema, so the FastAPI endpoint and the GUI panel only need
to surface a mode dropdown.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from rfnn.search.candidate_generator import Candidate, generate_candidates
from rfnn.search.scoring import (
    CandidateScore,
    evaluate_and_score,
    filter_pareto,
    architecture_family_key,
    pick_diverse_topk,
    topology_signature,
)
from rfnn.search.spec import DesignSpec

VALID_MODES = (
    "templated", "macro_gumbel", "cell_gumbel",
    "open_dag", "stage_hybrid", "auto",
)

_REAL_SYNTHESIS_CORE_TYPES = {
    "ClosedLoopPLL",
    "OffsetLoopPLL",
    "LoopMotif",
    "FrequencyMultiplier",
    "Mixer",
    "DDS",
    "IntegerDivider",
}


def _has_real_synthesis_core(score: CandidateScore) -> bool:
    """True when datasheet metadata belongs to a carrier-synthesis node.

    ``real_parts_count > 0`` is too broad for procurement-aware search:
    an otherwise abstract ``x150`` multiplier followed by a real output
    amplifier should not outrank a real PLL merely because the amplifier
    has BOM metadata.  This predicate asks whether the actual carrier
    translation/synthesis core is datasheet-backed.
    """
    graph = getattr(score, "graph_dict", {}) or {}
    for node in graph.get("nodes", []) or []:
        ntype = str(node.get("type", ""))
        if ntype not in _REAL_SYNTHESIS_CORE_TYPES:
            continue
        params = node.get("params") or {}
        if params.get("_part_number") or params.get("_part_numbers"):
            return True
    return False


def _stage_hybrid_budget_kwargs(search_budget: str) -> dict[str, Any]:
    budget = str(search_budget or "normal").strip().lower()
    if budget == "quick":
        return {"n_seeds": 1, "n_samples_per_seed": 2}
    if budget == "thorough":
        return {"n_seeds": 6, "n_samples_per_seed": 8}
    return {}


def _pn_table_score(points: Any) -> float:
    """Lower-is-better score from sparse datasheet PN rows."""
    rows = list(points or [])
    if not rows:
        return 1.0e6
    weights = {
        1.0e3: 0.5,
        10.0e3: 1.0,
        100.0e3: 1.0,
        1.0e6: 0.7,
        10.0e6: 0.3,
    }
    score = 0.0
    norm = 0.0
    for target, weight in weights.items():
        row = min(rows, key=lambda p: abs(float(p.offset_hz) - target))
        score += float(weight) * float(row.pn_dbc_hz)
        norm += float(weight)
    return score / max(norm, 1.0)


def _stage_hybrid_heterodyne_injected_graphs(
    spec: DesignSpec,
    *,
    k: int = 8,
) -> list[tuple[Any, dict[str, Any]]]:
    """Deterministic real-mixer heterodyne candidates for stage-hybrid runs.

    The Gumbel sampler can discover mixer chains, but two-input mixer graphs
    are easy to miss in quick budgets and failed samples often contain naked
    PLL-internal nodes.  This injector emits evaluator-safe outer-loop
    heterodyne DAGs:

        XO -> real PLL LO
        DDS IF ---------> real mixer -> output BPF -> output amp

    They still go through the same scorer, so spur, jitter, carrier closure,
    BOM, and switching penalties decide whether they survive top-K.
    """
    from rfnn.components import load_library
    from rfnn.components.schema import MixerSpec, PllChipSpec
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance
    from rfnn.search.real_cell_ops import (
        ComponentOutOfBandError,
        RealMixerOp,
        RealPllChipOp,
    )

    f_target = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if f_target <= 0 or f_xo <= 0:
        return []

    lib = load_library()
    if_hz_candidates = []
    for ratio in (1, 2, 5, 10):
        f_if = f_xo * float(ratio)
        if 10.0e6 <= f_if <= min(2.0e9, 0.25 * f_target):
            if_hz_candidates.append(f_if)
    if not if_hz_candidates:
        if_hz_candidates = [min(max(f_xo, 10.0e6), 1.0e9)]
    try:
        jitter_hi_hz = float(spec.jitter_band_hz[1])
    except Exception:
        jitter_hi_hz = 20.0e6

    mixers = [
        m for m in lib.of_category("mixer")
        if isinstance(m, MixerSpec)
        and m.rf_min_hz <= f_target <= m.rf_max_hz
    ]
    mixers.sort(key=lambda m: (
        float(m.conversion_loss_db_typ),
        float(m.total_power_mw_typ()),
        float(m.price_usd or 1.0e9),
        str(m.part_number),
    ))

    pll_specs = [
        p for p in lib.of_category("pll_chip")
        if isinstance(p, PllChipSpec)
    ]
    pll_specs.sort(key=lambda p: (
        float(p.fom_dbc_hz),
        float(p.spur_floor_dbc if p.spur_floor_dbc is not None else -60.0),
        float(p.total_power_mw_typ()),
        float(p.price_usd or 1.0e9),
        str(p.part_number),
    ))

    out: list[tuple[Any, dict[str, Any]]] = []
    seen: set[tuple[str, str, int]] = set()
    for f_if in if_hz_candidates:
        f_lo = f_target + f_if
        n_div = int(round(f_lo / f_xo))
        if n_div < 2:
            continue
        f_lo = float(n_div) * f_xo
        if abs(abs(f_lo - f_if) - f_target) / max(f_target, 1.0) > 0.01:
            continue
        for mixer_spec in mixers:
            if not (mixer_spec.lo_min_hz <= f_lo <= mixer_spec.lo_max_hz):
                continue
            if not (mixer_spec.if_min_hz <= f_if <= mixer_spec.if_max_hz):
                continue
            for pll_spec in pll_specs:
                key = (str(pll_spec.part_number), str(mixer_spec.part_number), n_div)
                if key in seen:
                    continue
                if not (pll_spec.n_div_min <= n_div <= pll_spec.n_div_max):
                    continue
                if pll_spec.has_internal_vco:
                    if not (pll_spec.f_min_hz <= f_lo <= pll_spec.f_max_hz):
                        continue
                elif not (pll_spec.f_vco_min_hz <= f_lo <= pll_spec.f_vco_max_hz):
                    continue
                try:
                    pll = RealPllChipOp(
                        pll_spec, target_hz=f_lo, batch=1, f_ref_hz=f_xo,
                    )
                    mixer = RealMixerOp(mixer_spec, target_hz=f_target, batch=1)
                except ComponentOutOfBandError:
                    continue

                pll_node = pll.export_node("lo_pll", (2.0, 1.0))
                mixer_node = mixer.export_node("mixer", (6.0, 0.0))
                if pll_node is None or mixer_node is None:
                    continue
                # Output clean-up BPF: pass the PN integration band but reject
                # LO feedthrough/image products spaced roughly by f_IF.
                bpf_half_bw_hz = min(
                    max(2.0 * jitter_hi_hz, 1.0e6),
                    max(0.25 * f_if, 1.0e6),
                    max(0.005 * f_target, 1.0e6),
                )
                nodes = [
                    NodeInstance(
                        id="xo", type="ReferenceOscillator",
                        params={
                            "floor_dbc_hz": -165.0,
                            "flicker_dbc_hz": -125.0,
                            "f_corner_hz": 100.0,
                            "f_carrier_hz": f_xo,
                            "_carrier_hz": f_xo,
                        },
                        position=(0.0, 1.0),
                    ),
                    pll_node,
                    NodeInstance(
                        id="dds_if", type="DDS",
                        params={
                            "f_clk_hz": max(1.0e9, 4.0 * f_if),
                            "f_out_hz": f_if,
                            "accumulator_bits": 48.0,
                            "dac_bits": 14.0,
                            "phase_truncation_bits": 18.0,
                            "dac_floor_extra_db": 8.0,
                            "_carrier_hz": f_if,
                        },
                        position=(2.0, -1.0),
                    ),
                    mixer_node,
                    NodeInstance(
                        id="out_bpf", type="RFFilter",
                        params={
                            "filter_type": 1.0,
                            "prototype": 1.0,
                            "order": 7.0,
                            "f_3db_hz": bpf_half_bw_hz,
                            "il_db": 2.0,
                            "ripple_db": 0.2,
                            "p_sig_in_dbm": -8.0,
                        },
                        position=(8.0, 0.0),
                    ),
                    NodeInstance(
                        id="amp_out", type="RFAmplifier",
                        params={
                            "gain_db": 12.0,
                            "nf_db": 4.0,
                            "iip3_dbm": 28.0,
                            "p1db_dbm": 12.0,
                            "p_sig_in_dbm": -8.0,
                        },
                        position=(10.0, 0.0),
                    ),
                ]
                edges = [
                    Edge("xo", "noise", "lo_pll", "ref_in"),
                    Edge("lo_pll", "out", "mixer", "lo"),
                    Edge("dds_if", "noise", "mixer", "rf"),
                    Edge("mixer", "if_out", "out_bpf", "rf_in"),
                    Edge("out_bpf", "rf_out", "amp_out", "rf_in"),
                ]
                graph = FlowGraph(
                    nodes=nodes,
                    edges=edges,
                    meta={
                        "source": "m13_stage_hybrid_forced_heterodyne",
                        "template": "outer_mixer_real_pll_dds",
                        "default_carrier_hz": f_target,
                        "output_node_id": "amp_out",
                        "f_xo_hz": f_xo,
                        "f_lo_hz": f_lo,
                        "f_if_hz": f_if,
                        "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
                    },
                )
                seen.add(key)
                out.append((
                    graph,
                    {
                        "heterodyne": "outer",
                        "lo_hz": f_lo,
                        "if_hz": f_if,
                        "pll_part": str(pll_spec.part_number),
                        "mixer_part": str(mixer_spec.part_number),
                        "n_div": n_div,
                    },
                ))
                if len(out) >= int(k):
                    return out
    return out


def _injection_lo_loop_bw_hz(spec: DesignSpec) -> float:
    """Loop bandwidth used for *injected* PLL loops (chip LOs and
    discrete PLL macros).

    Sampled candidates get their loop filters gradient-tuned by the
    super-net; injected graphs are scored as-is, so they need a sane
    analytic design point or they lose the ranking on tuning asymmetry
    rather than physics.  Empirically (LMX2820 @ 15 GHz, datasheet-fitted
    VCO) the jitter minimum sits just *below* the integration band's
    lower edge: the datasheet-fitted VCO is quieter inside the band than
    the in-band PFD plateau, so the loop should hand over early.
    """
    try:
        band_lo = float(spec.jitter_band_hz[0])
    except Exception:  # noqa: BLE001
        band_lo = 12.0e3
    return min(max(0.6 * band_lo, 3.0e3), 50.0e3)


def _retune_pll_chip_loop_filter(node: Any, f_bw_hz: float) -> None:
    """Re-design an exported ``ClosedLoopPLL`` node's type-2 loop filter
    for its actual N at ``f_bw_hz`` (in place)."""
    p = node.params
    try:
        k_phi = float(p.get("k_phi_a_per_rad", 1.0e-4))
        k_vco = float(p.get("k_vco_hz_per_v", 5.0e6))
        n_eff = max(float(p.get("n_div", 100.0)), 1.0)
    except (TypeError, ValueError):
        return
    r, c1, c2 = _design_type2_loop_filter(
        k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
        n_eff=n_eff, f_bw_hz=f_bw_hz, alpha=6.0,
    )
    p["lf_r_ohm"], p["lf_c1_f"], p["lf_c2_f"] = r, c1, c2


def _design_type2_loop_filter(
    *,
    k_phi_a_per_rad: float,
    k_vco_hz_per_v: float,
    n_eff: float,
    f_bw_hz: float,
    alpha: float = 4.0,
) -> tuple[float, float, float]:
    """Classic type-2 loop-filter component design (R, C1, C2).

    Places the stabilising zero at ``f_bw / alpha`` and the smoothing
    pole at ``alpha * f_bw`` (phase margin ~60 deg for alpha=4), and
    sizes R so the open-loop gain crosses unity at ``f_bw``.  Without
    this, LoopMotif's generic component defaults produce collapsed
    phase margin (and wild noise peaking) at large divide ratios like
    N=150, which is exactly the regime discrete integer-N PLLs run in.
    """
    k_vco_rad = 2.0 * math.pi * max(k_vco_hz_per_v, 1.0)
    omega_c = 2.0 * math.pi * max(f_bw_hz, 1.0)
    r = max(n_eff, 1.0) * omega_c / max(k_phi_a_per_rad * k_vco_rad, 1e-30)
    r = min(max(r, 100.0), 1.0e6)
    c2 = alpha / (omega_c * r)
    c2 = min(max(c2, 1.0e-12), 1.0e-6)
    c1 = c2 / max(alpha * alpha - 1.0, 1.0)
    c1 = min(max(c1, 1.0e-13), 1.0e-7)
    return r, c1, c2


# Highest comb line a single selection BPF can realistically isolate:
# adjacent lines sit at +/- f_in, i.e. a fractional spacing of 1/n.
# Beyond ~x32 (3 % spacing) no practical filter separates the lines, so
# higher total ratios must cascade multiple stages -- exactly how real
# multiplied-crystal chains are built (comb to a few GHz, then x2/x3/x4
# doubler/tripler MMICs, each followed by its own clean-up BPF).
# The canonical constant lives in ``real_cell_ops`` (shared with the
# supernet's real-op pool builder).
from rfnn.search.real_cell_ops import (  # noqa: E402
    _MAX_SINGLE_COMB_ORDER,
)


def _design_real_mult_chain(
    lib: Any,
    f_in_hz: float,
    n_total: int,
    *,
    max_comb_order: int = _MAX_SINGLE_COMB_ORDER,
) -> list[dict[str, Any]] | None:
    """Factorise ``n_total`` into a cascade of *real* multiplier stages.

    Stage 1 is an SRD comb (input band must cover ``f_in_hz``) selecting
    a line of order <= ``max_comb_order``; subsequent stages are real
    x2/x3/x4/x8 doubler/tripler MMICs whose datasheet *input* band
    covers the running carrier.  Returns a list of stage dicts
    ``{"spec", "factor", "f_in", "f_out", "kind"}`` or ``None`` when the
    library cannot realise the ratio (e.g. prime ``n_total`` = 149).
    """
    from rfnn.components.schema import MultiplierSpec

    n_total = int(n_total)
    if n_total < 2 or f_in_hz <= 0:
        return None
    combs = [
        m for m in lib.of_category("multiplier")
        if isinstance(m, MultiplierSpec)
        and str(m.topology) == "harmonic_generator"
        and m.f_min_hz <= f_in_hz <= m.f_max_hz
    ]
    combs.sort(key=lambda m: (
        float(m.additive_pn_floor_dbc_hz),
        float(m.price_usd or 1.0e9), str(m.part_number),
    ))
    mults = [
        m for m in lib.of_category("multiplier")
        if isinstance(m, MultiplierSpec)
        and str(m.topology) in ("active", "passive")
    ]
    mults.sort(key=lambda m: (
        float(m.additive_pn_floor_dbc_hz),
        float(m.price_usd or 1.0e9), str(m.part_number),
    ))

    def _rest_chain(f_cur: float, n_rest: int, depth: int) -> list | None:
        if n_rest == 1:
            return []
        if depth >= 4:
            return None
        for m in mults:
            fac = int(m.multiplication_factor)
            if fac < 2 or n_rest % fac != 0:
                continue
            if not (m.f_min_hz <= f_cur <= m.f_max_hz):
                continue
            tail = _rest_chain(f_cur * fac, n_rest // fac, depth + 1)
            if tail is not None:
                return [{
                    "spec": m, "factor": fac, "kind": "mult",
                    "f_in": f_cur, "f_out": f_cur * fac,
                }] + tail
        return None

    if not combs:
        return None
    comb = combs[0]
    max_ord = min(
        int(comb.harmonic_order_max or comb.multiplication_factor),
        int(max_comb_order),
    )
    f_out_cap = float(comb.f_out_max_hz or comb.f_max_hz * max_ord)
    # Largest feasible comb order first: fewer active stages after it.
    for n1 in range(min(max_ord, n_total), 1, -1):
        if n_total % n1 != 0:
            continue
        f1 = f_in_hz * n1
        if f1 > f_out_cap:
            continue
        tail = _rest_chain(f1, n_total // n1, 1)
        if tail is not None:
            return [{
                "spec": comb, "factor": n1, "kind": "comb",
                "f_in": f_in_hz, "f_out": f1,
            }] + tail
    return None


def _select_drive_amp(
    lib: Any,
    f_hz: float,
    p_out_needed_dbm: float,
) -> tuple[Any, float, float, float] | None:
    """Pick the cheapest real amplifier that can deliver
    ``p_out_needed_dbm`` at ``f_hz``.  Returns ``(spec, gain_db, nf_db,
    p1db_dbm)`` or ``None``."""
    from rfnn.components.schema import AmplifierSpec

    best = None
    for a in lib.of_category("amplifier"):
        if not isinstance(a, AmplifierSpec):
            continue
        if not (a.f_min_hz <= f_hz <= a.f_max_hz):
            continue
        p1 = a.output_p1db_dbm_typ
        if p1 is None or p1 < p_out_needed_dbm + 1.0:
            continue
        if not a.gain:
            continue
        gp = min(a.gain, key=lambda g: abs(
            math.log10(max(g.f_hz, 1.0)) - math.log10(max(f_hz, 1.0))))
        if gp.gain_db is None:
            continue
        key = (float(a.price_usd or 1.0e9), str(a.part_number))
        if best is None or key < best[0]:
            best = (key, a, float(gp.gain_db),
                    float(gp.nf_db or 5.0), float(p1))
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _emit_mult_chain_nodes(
    chain: list[dict[str, Any]],
    *,
    id_prefix: str,
    y_pos: float = -1.5,
    lib: Any = None,
    p_in_dbm: float = 10.0,
) -> tuple[list, list, str, float, float, str, float]:
    """Materialise a designed cascade as FlowGraph nodes + edges.

    Each stage gets its multiplier node followed by a line/harmonic
    selection BPF.  Returns ``(nodes, edges, sink_id, price_usd,
    power_mw, part_string, chain_spur_dbc)``.

    Drive-level budget: SRD combs need +17..+23 dBm of drive and
    passive doubler/tripler MMICs 0..+10 dBm, while an XO buffer
    delivers ~+10 dBm and a comb line only ~-10 dBm.  When the running
    power falls short of a stage's datasheet minimum, a real driver
    amplifier (chosen from the library by band / P1dB / price) is
    inserted ahead of it, so the emitted netlist is buildable as-is.

    ``chain_spur_dbc`` models the dominant close-in spur: the adjacent
    comb line at +/- f_xo survives the stage-1 BPF at ``-sup - rej`` and
    then rides through every later multiplication as a PM sideband,
    growing +20 log10(M_rest) -- later BPFs cannot touch a 100 MHz
    offset at 10+ GHz.  This is precisely why brute-force multiplied
    combs lose to clean-up loops on spur hygiene.
    """
    from rfnn.io.flow_graph import Edge, NodeInstance

    if lib is None:
        from rfnn.components import load_library
        lib = load_library()

    nodes: list = []
    edges: list = []
    prev: str | None = None
    price = 0.0
    power = 0.0
    parts: list[str] = []
    chain_spur_dbc = -200.0
    p_cur = float(p_in_dbm)
    m_rest_after: list[float] = []
    total = 1.0
    for st in chain:
        total *= float(st["factor"])
    running = 1.0
    for idx, st in enumerate(chain):
        running *= float(st["factor"])
        m_rest_after.append(total / running)
    x0 = 2.0
    for idx, st in enumerate(chain):
        sp = st["spec"]
        fac = int(st["factor"])
        f_out = float(st["f_out"])
        f_in = float(st["f_in"])
        sup_db = float(
            sp.harmonic_suppression_db
            if sp.harmonic_suppression_db is not None
            else (6.0 if st["kind"] == "comb" else 20.0))
        mult_id = f"{id_prefix}mult{idx}"
        bpf_id = f"{id_prefix}bpf{idx}"
        # ------------------------------------------- drive-level budget
        drive_min = float(
            sp.input_power_dbm_min
            if sp.input_power_dbm_min is not None
            else (17.0 if st["kind"] == "comb" else 0.0))
        drive_max = float(
            sp.input_power_dbm_max
            if sp.input_power_dbm_max is not None else drive_min + 6.0)
        if p_cur < drive_min - 0.25:
            amp_pick = _select_drive_amp(lib, f_in, min(drive_min + 1.0,
                                                        drive_max))
            if amp_pick is not None:
                amp_spec, amp_gain, amp_nf, amp_p1 = amp_pick
                p_out_amp = min(p_cur + amp_gain, amp_p1 - 1.0, drive_max)
                # Effective gain after the level-set pad: a real build
                # attenuates the amp output to the wanted drive, so the
                # node models the *net* gain (keeps it out of P1dB).
                eff_gain = p_out_amp - p_cur
                amp_id = f"{id_prefix}drv{idx}"
                nodes.append(NodeInstance(
                    id=amp_id, type="RFAmplifier",
                    params={
                        "gain_db": eff_gain, "nf_db": amp_nf,
                        "iip3_dbm": amp_p1 + 10.0, "p1db_dbm": amp_p1,
                        "p_sig_in_dbm": p_cur,
                        "_carrier_hz": f_in,
                        "_part_number": str(amp_spec.part_number),
                        "_manufacturer": str(amp_spec.manufacturer),
                        "_package": str(amp_spec.package),
                        "_price_usd": amp_spec.price_usd,
                        "_power_mw": float(amp_spec.total_power_mw_typ()),
                        "_fit_quality": "datasheet",
                    },
                    position=(x0 + 2.0 * idx - 0.7, y_pos),
                ))
                if prev is not None:
                    edges.append(Edge(prev, "rf_out", amp_id, "rf_in"))
                prev = amp_id
                price += float(amp_spec.price_usd or 0.0)
                power += float(amp_spec.total_power_mw_typ())
                parts.append(str(amp_spec.part_number))
                p_cur = p_out_amp
        # Selection BPF: half-bandwidth is the tighter of 15 % of the
        # line spacing and a practical high-Q fractional bound.
        spacing = f_in  # nearest unwanted line/harmonic offset
        bpf_half_bw = max(min(0.15 * spacing, 0.05 * f_out), 0.004 * f_out)
        bpf_order = 8.0
        rej_db = min(
            10.0 * math.log10(
                1.0 + (spacing / bpf_half_bw) ** (2.0 * bpf_order)),
            60.0,
        )
        # Matches the evaluator's cascaded-filter leakage rule: a stage
        # whose single filter saturates the 60 dB bound is assumed to
        # cascade a second selection filter (85 dB practical cap).
        if rej_db >= 60.0 - 1.0e-6:
            rej_db = 85.0
        # Residual of this stage's nearest spur at the final output:
        # survives at -sup - rej, then +20 log10 of remaining ratio.
        resid = -sup_db - rej_db + 20.0 * math.log10(
            max(m_rest_after[idx], 1.0))
        chain_spur_dbc = max(chain_spur_dbc, resid)
        nodes.append(NodeInstance(
            id=mult_id, type="FrequencyMultiplier",
            params={
                "multiplication_factor": float(fac),
                "additive_floor_dbc_hz": float(sp.additive_pn_floor_dbc_hz),
                "harmonic_suppression_db": sup_db,
                "output_carrier_dbm": float(sp.output_power_dbm_typ or -10.0),
                "_carrier_hz": f_out,
                "_comb_line_spacing_hz": spacing,
                "_p_in_dbm": p_cur,
                **({"_post_mult_gain_db":
                    20.0 * math.log10(max(m_rest_after[idx], 1.0))}
                   if m_rest_after[idx] > 1.0 else {}),
                "_part_number": str(sp.part_number),
                "_manufacturer": str(sp.manufacturer),
                "_package": str(sp.package),
                "_price_usd": sp.price_usd,
                "_power_mw": float(sp.total_power_mw_typ()),
                "_fit_quality": "datasheet",
            },
            position=(x0 + 2.0 * idx, y_pos),
        ))
        p_cur = float(sp.output_power_dbm_typ or -10.0)
        nodes.append(NodeInstance(
            id=bpf_id, type="RFFilter",
            params={
                "filter_type": 1.0, "prototype": 1.0, "order": bpf_order,
                "f_3db_hz": bpf_half_bw, "il_db": 2.5, "ripple_db": 0.2,
                "p_sig_in_dbm": p_cur, "_carrier_hz": f_out,
            },
            position=(x0 + 2.0 * idx + 1.0, y_pos),
        ))
        p_cur -= 2.5
        if prev is not None:
            edges.append(Edge(prev, "rf_out", mult_id, "rf_in"))
        edges.append(Edge(mult_id, "rf_out", bpf_id, "rf_in"))
        prev = bpf_id
        price += float(sp.price_usd or 0.0)
        power += float(sp.total_power_mw_typ())
        parts.append(f"{sp.part_number}x{fac}")
    part_string = "+".join(parts)
    return nodes, edges, str(prev), price, power, part_string, chain_spur_dbc


def _ref_model_dbc(
    floor_dbc: float, flicker_dbc: float, corner_hz: float, f_hz: float,
) -> float:
    """ReferenceOscillator spectrum ``floor + flicker * (corner / f)`` in dBc/Hz."""
    lin = (
        10.0 ** (float(floor_dbc) / 10.0)
        + 10.0 ** (float(flicker_dbc) / 10.0) * (float(corner_hz) / max(float(f_hz), 1.0))
    )
    return 10.0 * math.log10(max(lin, 1.0e-30))


def _fit_ref_pn_triple(spec_ref: Any) -> tuple[float, float, float]:
    """Condense a datasheet phase-noise table to ``(floor, flicker, corner)``.

    The 1/f term is anchored at the point nearest 1 kHz, so the model
    matches the datasheet there. Anchoring at the far-out floor instead
    makes 1 kHz about 12 dB too quiet, and the search then cannot tell a
    reference-limited close-in from a floor-limited one.
    """
    pts = sorted(
        ((float(p.offset_hz), float(p.pn_dbc_hz))
         for p in (spec_ref.phase_noise or [])),
        key=lambda t: t[0],
    )
    if not pts:
        raise ValueError("no phase-noise table")
    floor = min(pn for _f, pn in pts)
    f_a, pn_a = min(
        pts, key=lambda t: abs(math.log10(max(t[0], 1.0) / 1.0e3)),
    )
    excess = max(10.0 ** (pn_a / 10.0) - 10.0 ** (floor / 10.0), 0.0)
    if excess <= 0.0:
        return floor, floor, 10.0
    flicker = 10.0 * math.log10(excess)
    corner = min(max(f_a, 10.0), 1.0e5)
    return floor, flicker, corner


def _pick_reference_spec(
    lib: Any,
    f_xo: float,
    *,
    policy: str = "cheapest",
    exclude_part: str | None = None,
) -> Any | None:
    """Pick a real reference oscillator at ``f_xo`` from the library."""
    try:
        refs = list(lib.of_category("reference"))
    except Exception:  # noqa: BLE001
        return None
    cands = []
    for r in refs:
        try:
            if abs(float(r.f_out_hz) - f_xo) > 1.0e-3 * f_xo:
                continue
            if exclude_part and str(r.part_number) == exclude_part:
                continue
            floor, flicker, corner = _fit_ref_pn_triple(r)
            pn_1k = _ref_model_dbc(floor, flicker, corner, 1.0e3)
            price = float(r.price_usd or 1.0e9)
            cands.append((pn_1k, price, r))
        except (TypeError, ValueError, AttributeError):
            continue
    if not cands:
        return None
    if policy == "quietest":
        cands.sort(key=lambda t: (t[0], t[1]))
    else:
        cands.sort(key=lambda t: (t[1], t[0]))
    return cands[0][2]


def _stamp_graph_reference(
    graph: Any,
    f_xo: float,
    *,
    policy: str = "cheapest",
) -> Any:
    """Attach a real library reference to every ReferenceOscillator node."""
    from rfnn.components import load_library

    spec_ref = _pick_reference_spec(load_library(), f_xo, policy=policy)
    if spec_ref is None:
        return graph
    floor, flicker, corner = _fit_ref_pn_triple(spec_ref)
    for n in graph.nodes:
        if n.type != "ReferenceOscillator":
            continue
        n.params.update({
            "floor_dbc_hz": floor,
            "flicker_dbc_hz": flicker,
            "f_corner_hz": corner,
            "f_carrier_hz": f_xo,
            "_carrier_hz": f_xo,
            "_part_number": str(spec_ref.part_number),
            "_manufacturer": str(spec_ref.manufacturer),
            "_package": str(spec_ref.package),
            "_price_usd": spec_ref.price_usd,
            "_power_mw": float(spec_ref.total_power_mw_typ()),
            "_fit_quality": "datasheet",
        })
    return graph


def _consolidate_xo_nodes(
    graph: Any,
    *,
    f_xo: float | None = None,
    stamp_reference: bool = False,
) -> Any:
    """Merge duplicate reference oscillators into ONE XO + power splitter.

    Real builds have a single crystal; multiple paths tap it through a
    distribution buffer / power divider.  Any graph carrying >= 2
    ``ReferenceOscillator`` nodes at (nearly) the same frequency is
    rewritten to one XO feeding a ``ReferenceDistribution`` node whose
    output fans out to every original consumer.  Graphs with a single
    XO but multiple consumers get the splitter too (fan-out >= 2 is
    never free: the buffer floor and crosstalk are now in the noise
    budget)."""
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

    xos = [n for n in graph.nodes if n.type == "ReferenceOscillator"]
    if not xos:
        return graph
    f0 = float((xos[0].params or {}).get(
        "f_carrier_hz", (xos[0].params or {}).get("_carrier_hz", 0.0)))
    same = [
        n for n in xos
        if abs(float((n.params or {}).get(
            "f_carrier_hz", (n.params or {}).get("_carrier_hz", 0.0))) - f0)
        <= 1.0e-6 * max(f0, 1.0)
    ]
    keep = same[0]
    drop_ids = {n.id for n in same[1:]}
    consumers = [
        e for e in graph.edges
        if e.src_id == keep.id or e.src_id in drop_ids
    ]
    if len(consumers) < 2:
        if not drop_ids:
            g = graph
        else:
            # Single consumer but duplicate XOs: just remap, no splitter.
            nodes = [n for n in graph.nodes if n.id not in drop_ids]
            edges = [
                Edge(keep.id, e.src_port, e.dst_id, e.dst_port)
                if e.src_id in drop_ids else e
                for e in graph.edges
            ]
            g = FlowGraph(nodes=nodes, edges=edges, meta=dict(graph.meta or {}))
        if stamp_reference and f_xo:
            g = _stamp_graph_reference(g, float(f_xo), policy="cheapest")
        return g

    dist_id = f"{keep.id}_dist"
    fanout = float(min(max(len(consumers), 2), 16))
    dist = NodeInstance(
        id=dist_id, type="ReferenceDistribution",
        params={
            "num_outputs": fanout,
            "buffer_floor_dbc_hz": -160.0,
            "isolation_db": 80.0,
            "fanout_penalty_db_per_octave": 1.0,
            "_carrier_hz": f0,
        },
        position=(float(keep.position[0]) + 1.0, float(keep.position[1])),
    )
    nodes = [n for n in graph.nodes if n.id not in drop_ids] + [dist]
    edges = [
        e for e in graph.edges
        if not (e.src_id == keep.id or e.src_id in drop_ids)
    ]
    edges.append(Edge(keep.id, "noise", dist_id, "clk_in"))
    for e in consumers:
        edges.append(Edge(dist_id, "clk_out", e.dst_id, e.dst_port))
    g = FlowGraph(nodes=nodes, edges=edges, meta=dict(graph.meta or {}))
    if stamp_reference and f_xo:
        g = _stamp_graph_reference(g, float(f_xo), policy="cheapest")
    return g


def _stage_hybrid_closed_loop_mixer_injected_graphs(
    spec: DesignSpec,
    *,
    k: int = 8,
) -> list[tuple[Any, dict[str, Any]]]:
    """Deterministic closed-loop mixer / offset-PLL candidates.

    These represent the architecture family where the mixer is inside the
    PLL feedback path, so LO/reference perturbations go through the
    ``LoopMotif`` closed-loop transfer functions instead of the outer
    heterodyne's open-loop mixer spur model:

        XO ---------------------------> LoopMotif(ref_in)
        XO -> real PLL LO ------------> LoopMotif(aux_in_1)
        recipe = mix:lo|div:N, f_out = f_LO + N * f_ref

    A real mixer part is also selected for feasibility metadata: its RF, LO,
    and IF ranges must cover the VCO output, offset LO, and PFD-side IF.
    """
    from rfnn.components import load_library
    from rfnn.components.factory import from_datasheet
    from rfnn.components.schema import (
        MixerSpec,
        MultiplierSpec,
        PhaseDetectorSpec,
        PllChipSpec,
        VcoSpec,
    )
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance
    from rfnn.search.real_cell_ops import (
        ComponentOutOfBandError,
        RealPllChipOp,
    )

    f_target = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if f_target <= 0 or f_xo <= 0:
        return []

    lib = load_library()
    mixers = [
        m for m in lib.of_category("mixer")
        if isinstance(m, MixerSpec)
        and m.rf_min_hz <= f_target <= m.rf_max_hz
    ]
    mixers.sort(key=lambda m: (
        float(m.conversion_loss_db_typ),
        float(m.total_power_mw_typ()),
        float(m.price_usd or 1.0e9),
        str(m.part_number),
    ))

    pll_specs = [
        p for p in lib.of_category("pll_chip")
        if isinstance(p, PllChipSpec)
    ]
    pll_specs.sort(key=lambda p: (
        float(p.fom_dbc_hz),
        float(p.spur_floor_dbc if p.spur_floor_dbc is not None else -60.0),
        float(p.total_power_mw_typ()),
        float(p.price_usd or 1.0e9),
        str(p.part_number),
    ))
    vco_specs = [
        v for v in lib.of_category("vco")
        if isinstance(v, VcoSpec)
    ]
    vco_specs.sort(key=lambda v: (
        _pn_table_score(v.phase_noise),
        float(v.total_power_mw_typ()),
        float(v.price_usd or 1.0e9),
        str(v.part_number),
    ))
    # SRD / NLTL comb generators driven directly by the XO: the lowest-
    # noise LO source available -- the comb line at n*f_xo carries only
    # the multiplied XO noise (+20 log10 n) plus the comb's residual
    # floor, bypassing every PLL's FOM limit.  A line-selection BPF
    # picks the wanted harmonic.
    comb_specs = [
        m for m in lib.of_category("multiplier")
        if isinstance(m, MultiplierSpec)
        and str(m.topology) == "harmonic_generator"
        and m.f_min_hz <= f_xo <= m.f_max_hz
    ]
    comb_specs.sort(key=lambda m: (
        float(m.additive_pn_floor_dbc_hz),
        float(m.price_usd or 1.0e9),
        str(m.part_number),
    ))
    mult_specs = [
        m for m in lib.of_category("multiplier")
        if isinstance(m, MultiplierSpec)
        and str(m.topology) != "harmonic_generator"
    ]
    mult_specs.sort(key=lambda m: (
        # Quietest additive floor first; low multiplication next (less
        # 20 log10(M) penalty on the PLL noise underneath).
        float(m.additive_pn_floor_dbc_hz),
        int(m.multiplication_factor),
        float(m.price_usd or 1.0e9),
        str(m.part_number),
    ))
    # Real discrete PFD/CP chips (HMC439 / HMC440 / HMC3716 class) that can
    # run at the XO comparison rate.  These discipline the real VCOs into
    # discrete integer-N PLLs -- a VCO never appears free-running in a
    # scheme.  Best FOM first; high f_pfd_max as tie-break (headroom for
    # future multiplied-reference plans).
    pfd_specs = [
        p for p in lib.of_category("phase_detector")
        if isinstance(p, PhaseDetectorSpec)
        and p.fom_dbc_hz is not None
        and float(p.f_pfd_max_hz) >= f_xo
    ]
    pfd_specs.sort(key=lambda p: (
        float(p.fom_dbc_hz),
        -float(p.f_pfd_max_hz),
        str(p.part_number),
    ))

    max_n = max(2, int(f_target // f_xo) - 1)
    ideal_n = max(1, int(round(0.15 * f_target / f_xo)))
    small_ns = sorted({
        int(n) for n in (
            1, 2, 3, 4, 5, 8, 10, 12, 16,
            ideal_n - 1, ideal_n, ideal_n + 1,
        )
        if 1 <= int(n) <= max_n
    })
    # Large-IF frequency plans (e.g. LO=11 GHz + IF=4 GHz for a 15 GHz
    # target).  These are the classic wide-offset translation loops the
    # user expects to see next to the small-IF ones; interleave them with
    # the small-N plans so the emission cap ``k`` cannot starve either
    # family.
    large_ns = sorted({
        int(round(frac * f_target / f_xo))
        for frac in (0.20, 0.25, 4.0 / 15.0, 0.30)
        if 1 <= int(round(frac * f_target / f_xo)) <= max_n
    })
    n_order: list[int] = []
    for i in range(max(len(small_ns), len(large_ns))):
        for src in (small_ns, large_ns):
            if i < len(src) and src[i] not in n_order:
                n_order.append(src[i])

    out: list[tuple[Any, dict[str, Any]]] = []
    seen: set[tuple[str, str, int]] = set()
    try:
        jitter_hi_hz = float(spec.jitter_band_hz[1])
    except Exception:
        jitter_hi_hz = 20.0e6

    per_n_limit = 1 if int(k) <= 2 * max(len(n_order), 1) else 2

    def _quietest_divider_for(f_in_hz: float) -> tuple[float, str | None]:
        """Lowest-additive-floor real prescaler whose input band covers
        ``f_in_hz``.  Returns ``(floor_dbc_hz, part_number | None)``."""
        best_floor, best_part = -150.0, None
        for d in lib.of_category("divider"):
            try:
                if float(d.f_in_max_hz) < f_in_hz:
                    continue
                fl = float(d.additive_pn_floor_dbc_hz)
            except (TypeError, ValueError, AttributeError):
                continue
            if best_part is None or fl < best_floor:
                best_floor, best_part = fl, str(d.part_number)
        return best_floor, best_part

    def _discrete_pll_lo_node(
        vco_spec: VcoSpec, f_lo: float,
    ) -> tuple[NodeInstance, str] | None:
        """Real VCO disciplined as a *discrete integer-N PLL* LO.

        A free-running VCO has no frequency accuracy, so the LO is always
        the full loop: XO -> real PFD/CP (HMC439 / HMC440 / HMC3716
        class) -> loop filter -> real VCO -> real prescaler ÷N -> PFD.
        Modelled as a ``LoopMotif(div:N)`` macro whose VCO Leeson
        parameters are fitted from the VCO datasheet PN curve, PFD FOM /
        flicker come from the PFD datasheet, and the feedback-divider
        floor from the quietest real prescaler covering f_LO.

        Returns ``(LoopMotif NodeInstance, pfd_part_number)`` or ``None``
        if no real part combination covers this LO plan.
        """
        if not pfd_specs:
            return None
        n_lo = int(round(f_lo / f_xo))
        if n_lo < 1 or abs(n_lo * f_xo - f_lo) > 0.5:
            return None
        try:
            cn = from_datasheet(vco_spec, target_hz=f_lo, batch=1, library=lib)
        except ComponentOutOfBandError:
            return None
        node = cn.node
        pfd = pfd_specs[0]
        div_floor, div_part = _quietest_divider_for(f_lo)
        parts = [str(vco_spec.part_number), str(pfd.part_number)]
        if div_part:
            parts.append(div_part)
        prices = [
            float(p) for p in (vco_spec.price_usd, pfd.price_usd)
            if p is not None
        ]
        # Charge-pump gain from the real PFD's CP current range; loop
        # filter designed for the actual N (LoopMotif's generic R/C
        # defaults collapse the phase margin at N ~ 100+).
        cp_ua = 100.0
        try:
            if pfd.cp_current_max_ua and pfd.cp_current_max_ua > 0:
                lo_ua = max(float(pfd.cp_current_min_ua or 0.0), 1.0)
                cp_ua = math.sqrt(lo_ua * float(pfd.cp_current_max_ua))
        except (TypeError, ValueError):
            pass
        k_phi = min(max(cp_ua * 1e-6 / (2.0 * math.pi), 1.0e-6), 5.0e-3)
        k_vco = min(max(
            float(node.get_param_value("k_vco_hz_per_v")), 1.0e5), 1.0e9)
        lf_r, lf_c1, lf_c2 = _design_type2_loop_filter(
            k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
            n_eff=float(n_lo), f_bw_hz=50.0e3,
        )
        params: dict[str, Any] = {
            "recipe": f"div:{n_lo}",
            "vco_carrier_hz": f_lo,
            "f_pfd_hz": f_xo,
            "k_phi_a_per_rad": k_phi,
            "k_vco_hz_per_v": k_vco,
            "lf_r_ohm": lf_r,
            "lf_c1_f": lf_c1,
            "lf_c2_f": lf_c2,
            "vco_q": min(max(float(node.get_param_value("q_loaded")), 5.0), 5000.0),
            "vco_nf_db": min(
                max(float(node.get_param_value("noise_figure_db")), 0.0), 25.0,
            ),
            "vco_corner_hz": min(
                max(float(node.get_param_value("f_corner_hz")), 1.0e3), 1.0e7,
            ),
            "pfd_fom_dbc_hz": float(pfd.fom_dbc_hz),
            "div_floor_dbc_hz": float(div_floor),
            "carrier_hz": f_lo,
            "_carrier_hz": f_lo,
            "_part_number": "+".join(parts),
            "_part_numbers": parts,
            "_manufacturer": "composite",
            "_package": "macro",
            "_price_usd": (sum(prices) if prices else None),
            "_power_mw": (
                float(vco_spec.total_power_mw_typ())
                + float(pfd.total_power_mw_typ())
            ),
            "_fit_quality": cn.fit_quality,
            "_loop_kind": "discrete_pll",
            "_vco_part_number": str(vco_spec.part_number),
            "_pfd_part_number": str(pfd.part_number),
        }
        if pfd.flicker_dbc_hz is not None:
            params["pfd_flicker_dbc_hz"] = float(pfd.flicker_dbc_hz)
        return NodeInstance(
            id="lo_vco_pll", type="LoopMotif", params=params,
            position=(2.0, -1.0),
        ), str(pfd.part_number)

    # The offset loop itself is a *discrete* PLL: give it a real PFD/CP
    # part (HMC439 / HMC3716 class) instead of the LoopMotif's generic
    # defaults, and design its type-2 loop filter for the actual divide
    # ratio at the loop bandwidth the spur priors assume (1 MHz).
    offset_pfd = pfd_specs[0] if pfd_specs else None

    def _make_graph(
        *,
        lo_nodes: list[NodeInstance],
        lo_prefix_edges: list[Edge],
        lo_edge_src: str,
        lo_edge_port: str,
        lo_part_number: str,
        lo_kind: str,
        mixer_spec: MixerSpec,
        n_div: int,
        f_lo: float,
        f_if: float,
        f_out: float,
        bpf_half_bw_hz: float,
        composite_price: float | None,
        composite_power: float,
        lo_mult_factor: int | None = None,
        lo_pll_part_number: str | None = None,
        lo_spur_dbc: float | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        nodes = [
            NodeInstance(
                id="xo", type="ReferenceOscillator",
                params={
                    "floor_dbc_hz": -165.0,
                    "flicker_dbc_hz": -125.0,
                    "f_corner_hz": 100.0,
                    "f_carrier_hz": f_xo,
                    "_carrier_hz": f_xo,
                },
                position=(0.0, 0.0),
            ),
            *lo_nodes,
            NodeInstance(
                id="offset_loop", type="LoopMotif",
                params={
                    "recipe": f"mix:lo|div:{int(n_div)}",
                    "vco_carrier_hz": f_out,
                    "f_pfd_hz": f_xo,
                    "vco_q": 200.0,
                    "vco_nf_db": 4.0,
                    "mixer_floor_dbc_hz": (
                        float(mixer_spec.additive_pn_floor_dbc_hz)
                        if getattr(mixer_spec, "additive_pn_floor_dbc_hz", None)
                        is not None else -155.0
                    ),
                    "div_floor_dbc_hz": -155.0,
                    "vco_corner_hz": 50.0e3,
                    **({
                        "pfd_fom_dbc_hz": float(offset_pfd.fom_dbc_hz),
                        **({"pfd_flicker_dbc_hz": float(offset_pfd.flicker_dbc_hz)}
                           if offset_pfd.flicker_dbc_hz is not None else {}),
                    } if offset_pfd is not None else {}),
                    "carrier_hz": f_out,
                    "_carrier_hz": f_out,
                    "_part_number": f"{lo_part_number}+{mixer_spec.part_number}+offset_loop",
                    "_part_numbers": [
                        str(lo_part_number),
                        str(mixer_spec.part_number),
                        *( [str(offset_pfd.part_number)]
                           if offset_pfd is not None else [] ),
                        "offset_loop_macro",
                    ],
                    "_manufacturer": "composite",
                    "_package": "macro",
                    "_price_usd": composite_price,
                    "_power_mw": composite_power,
                    "_fit_quality": "approximate",
                    "_loop_kind": "closed_loop_mixer",
                    "_lo_kind": lo_kind,
                    "_mixer_part_number": str(mixer_spec.part_number),
                    "_lo_part_number": str(lo_part_number),
                    **({"_pfd_part_number": str(offset_pfd.part_number)}
                       if offset_pfd is not None else {}),
                    **({"_lo_mult_factor": float(lo_mult_factor)}
                       if lo_mult_factor is not None else {}),
                    **({"_lo_pll_part_number": str(lo_pll_part_number)}
                       if lo_pll_part_number is not None else {}),
                    **({"_lo_spur_dbc": float(lo_spur_dbc)}
                       if lo_spur_dbc is not None else {}),
                },
                position=(5.0, 0.0),
            ),
            NodeInstance(
                id="out_bpf", type="RFFilter",
                params={
                    "filter_type": 1.0,
                    "prototype": 1.0,
                    "order": 5.0,
                    "f_3db_hz": bpf_half_bw_hz,
                    "il_db": 1.5,
                    "ripple_db": 0.2,
                    "p_sig_in_dbm": -8.0,
                },
                position=(7.0, 0.0),
            ),
            NodeInstance(
                id="amp_out", type="RFAmplifier",
                params={
                    "gain_db": 10.0,
                    "nf_db": 4.0,
                    "iip3_dbm": 28.0,
                    "p1db_dbm": 12.0,
                    "p_sig_in_dbm": -8.0,
                },
                position=(9.0, 0.0),
            ),
        ]
        edges = [
            *lo_prefix_edges,
            Edge("xo", "noise", "offset_loop", "ref_in"),
            Edge(lo_edge_src, lo_edge_port, "offset_loop", "aux_in_1"),
            Edge("offset_loop", "out", "out_bpf", "rf_in"),
            Edge("out_bpf", "rf_out", "amp_out", "rf_in"),
        ]
        graph = FlowGraph(
            nodes=nodes,
            edges=edges,
            meta={
                "source": "m13_stage_hybrid_forced_closed_loop_mixer",
                "template": f"closed_loop_mixer_{lo_kind}_lo",
                "default_carrier_hz": f_target,
                "output_node_id": "amp_out",
                "f_xo_hz": f_xo,
                "f_lo_hz": f_lo,
                "f_if_hz": f_if,
                "n_div": int(n_div),
                "lo_kind": lo_kind,
                "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
            },
        )
        het = {
            "vco": "closed_loop_mixer_vco_lo",
            "pll_mult": "closed_loop_mixer_pll_mult_lo",
            "xo_mult": "closed_loop_mixer_xo_comb_lo",
        }.get(lo_kind, "closed_loop_mixer")
        knobs = {
            "heterodyne": het,
            "lo_hz": f_lo,
            "if_hz": f_if,
            "n_div": int(n_div),
            "lo_kind": lo_kind,
            "lo_part": str(lo_part_number),
            "mixer_part": str(mixer_spec.part_number),
        }
        if lo_mult_factor is not None:
            knobs["lo_mult_factor"] = int(lo_mult_factor)
        if lo_kind == "vco":
            knobs["vco_part"] = str(lo_part_number)
        else:
            knobs["pll_part"] = str(lo_part_number)
        # One crystal only: the XO feeds both the LO chain and the
        # loop reference through a real distribution buffer.
        graph = _consolidate_xo_nodes(
            graph, f_xo=f_xo, stamp_reference=True)
        return graph, knobs

    # Reserve slots for PFDIN offset-mix candidates (emitted after the
    # main LO-family loop).  Without this the emission cap ``k`` is
    # consumed by PLL-as-LO graphs and the datasheet PFDIN path never
    # appears in the scored pool.
    _pfdin_reserve = 2 if any(
        bool(getattr(p, "has_pfdin_offset_mix", False)) for p in pll_specs
    ) else 0
    _k_main = max(int(k) - _pfdin_reserve, 1)
    budget_full = False

    for n_div in n_order:
        f_if = float(n_div) * f_xo
        f_lo = f_target - f_if
        if f_lo <= 0:
            continue
        n_lo = int(round(f_lo / f_xo))
        if n_lo < 2:
            continue
        f_lo = float(n_lo) * f_xo
        f_out = f_lo + f_if
        if abs(f_out - f_target) / max(f_target, 1.0) > 0.01:
            continue
        # Per-N family quotas: each LO family (XO-comb / locked-VCO /
        # single PLL / PLL+multiplier chain) may emit up to
        # ``per_n_limit`` candidates for this N.  A single shared counter
        # used to let whichever family came first starve the others out
        # of the pool.
        emitted_xo_mult = 0
        emitted_vco = 0
        emitted_pll = 0
        emitted_pll_mult = 0
        for mixer_spec in mixers:
            if not (mixer_spec.lo_min_hz <= f_lo <= mixer_spec.lo_max_hz):
                continue
            if not (mixer_spec.if_min_hz <= f_if <= mixer_spec.if_max_hz):
                continue
            bpf_half_bw_hz = min(
                max(2.0 * jitter_hi_hz, 1.0e6),
                max(0.25 * f_if, 1.0e6),
                max(0.005 * f_target, 1.0e6),
            )
            # LO variant 0: XO x SRD-comb line.  The comb line at
            # n_lo * f_xo carries only the multiplied XO noise
            # (+20 log10 n_lo, e.g. -165 + 41 = -124 dBc/Hz floor at
            # 11 GHz) plus the comb's residual floor -- *below any
            # single-chip PLL's FOM limit*.  This is the LO that lets an
            # offset loop genuinely beat the direct PLL, which no
            # PLL-derived LO can (the loop output can never be cleaner
            # than its LO).  A narrow line-selection BPF picks the
            # wanted harmonic; adjacent lines are near-equal power.
            if comb_specs and emitted_xo_mult < per_n_limit:
                # Realistic multiplied-crystal LO: a single comb cannot
                # isolate a x149 line (0.7 % spacing); the chain designer
                # cascades comb + doubler/tripler MMIC stages, each with
                # its own selection BPF, and declines infeasible ratios
                # (prime n_lo has no real-part factorisation).
                lo_chain = _design_real_mult_chain(lib, f_xo, n_lo)
                key = ("comb_chain", str(mixer_spec.part_number), int(n_div))
                if lo_chain is not None and key not in seen:
                    (chain_nodes, chain_edges, chain_sink, chain_price,
                     chain_power, chain_parts, chain_spur) = (
                        _emit_mult_chain_nodes(lo_chain, id_prefix="lo_"))
                    prices = [
                        float(p) for p in (mixer_spec.price_usd,)
                        if p is not None
                    ]
                    graph, knobs = _make_graph(
                        lo_nodes=chain_nodes,
                        lo_prefix_edges=[
                            Edge("xo", "noise", chain_nodes[0].id, "rf_in"),
                            *chain_edges,
                        ],
                        lo_edge_src=chain_sink,
                        lo_edge_port="rf_out",
                        lo_part_number=chain_parts,
                        lo_kind="xo_mult",
                        mixer_spec=mixer_spec,
                        n_div=int(n_div),
                        f_lo=f_lo,
                        f_if=f_if,
                        f_out=f_out,
                        bpf_half_bw_hz=bpf_half_bw_hz,
                        composite_price=(
                            chain_price + (sum(prices) if prices else 0.0)
                            or None),
                        composite_power=(
                            chain_power
                            + float(mixer_spec.total_power_mw_typ())
                        ),
                        lo_mult_factor=int(n_lo),
                        lo_spur_dbc=chain_spur,
                    )
                    seen.add(key)
                    knobs["comb_part"] = str(lo_chain[0]["spec"].part_number)
                    knobs["lo_harmonic"] = int(n_lo)
                    knobs["lo_chain"] = chain_parts
                    out.append((graph, knobs))
                    emitted_xo_mult += 1
                    if len(out) >= _k_main:
                        budget_full = True
                        break
            for vco_spec in vco_specs:
                if emitted_vco >= per_n_limit:
                    break
                key = (str(vco_spec.part_number), str(mixer_spec.part_number), int(n_div))
                if key in seen:
                    continue
                lo_built = _discrete_pll_lo_node(vco_spec, f_lo)
                if lo_built is None:
                    continue
                lo_vco_node, lo_pfd_part = lo_built
                lo_price = lo_vco_node.params.get("_price_usd")
                price_parts = [lo_price, mixer_spec.price_usd]
                prices = [float(p) for p in price_parts if p is not None]
                graph, knobs = _make_graph(
                    lo_nodes=[lo_vco_node],
                    lo_prefix_edges=[
                        Edge("xo", "noise", "lo_vco_pll", "ref_in"),
                    ],
                    lo_edge_src="lo_vco_pll",
                    lo_edge_port="out",
                    lo_part_number=str(lo_vco_node.params["_part_number"]),
                    lo_kind="vco",
                    mixer_spec=mixer_spec,
                    n_div=int(n_div),
                    f_lo=f_lo,
                    f_if=f_if,
                    f_out=f_out,
                    bpf_half_bw_hz=bpf_half_bw_hz,
                    composite_price=(sum(prices) if prices else None),
                    composite_power=(
                        float(lo_vco_node.params.get("_power_mw") or 0.0)
                        + float(mixer_spec.total_power_mw_typ())
                    ),
                )
                seen.add(key)
                knobs["vco_part"] = str(vco_spec.part_number)
                knobs["lo_pfd_part"] = lo_pfd_part
                out.append((graph, knobs))
                emitted_vco += 1
                if len(out) >= _k_main:
                    budget_full = True
                    break
            for pll_spec in pll_specs:
                if emitted_pll >= per_n_limit:
                    break
                key = (str(pll_spec.part_number), str(mixer_spec.part_number), int(n_div))
                if key in seen:
                    continue
                if not (pll_spec.n_div_min <= n_lo <= pll_spec.n_div_max):
                    continue
                if pll_spec.has_internal_vco:
                    if not (pll_spec.f_min_hz <= f_lo <= pll_spec.f_max_hz):
                        continue
                elif not (pll_spec.f_vco_min_hz <= f_lo <= pll_spec.f_vco_max_hz):
                    continue
                try:
                    lo_pll = RealPllChipOp(
                        pll_spec, target_hz=f_lo, batch=1, f_ref_hz=f_xo,
                    )
                except ComponentOutOfBandError:
                    continue

                lo_pll_node = lo_pll.export_node("lo_pll", (2.0, -1.0))
                if lo_pll_node is None:
                    continue
                _retune_pll_chip_loop_filter(
                    lo_pll_node, _injection_lo_loop_bw_hz(spec))

                composite_price = (
                    float(pll_spec.price_usd or 0.0)
                    + float(mixer_spec.price_usd or 0.0)
                )
                composite_power = (
                    float(pll_spec.total_power_mw_typ())
                    + float(mixer_spec.total_power_mw_typ())
                )
                graph, knobs = _make_graph(
                    lo_nodes=[lo_pll_node],
                    lo_prefix_edges=[Edge("xo", "noise", "lo_pll", "ref_in")],
                    lo_edge_src="lo_pll",
                    lo_edge_port="out",
                    lo_part_number=str(pll_spec.part_number),
                    lo_kind="pll",
                    mixer_spec=mixer_spec,
                    n_div=int(n_div),
                    f_lo=f_lo,
                    f_if=f_if,
                    f_out=f_out,
                    bpf_half_bw_hz=bpf_half_bw_hz,
                    composite_price=(composite_price if composite_price > 0.0 else None),
                    composite_power=composite_power,
                )
                seen.add(key)
                knobs["pll_n_div"] = int(n_lo)
                out.append((graph, knobs))
                emitted_pll += 1
                if len(out) >= _k_main:
                    budget_full = True
                    break

            # LO variant 3: real PLL at f_lo / M followed by a real xM
            # multiplier / harmonic generator.  This is the multiplier-
            # chain LO the classic wide-offset translation loops use
            # (e.g. PLL at 5.5 GHz -> x2 -> 11 GHz LO for a 15 GHz
            # output with a 4 GHz IF): the PLL runs at a lower, quieter
            # frequency (smaller N) and the +20 log10(M) multiplier
            # penalty applies only above the PLL's own loop bandwidth.
            for mult_spec in mult_specs:
                if emitted_pll_mult >= per_n_limit:
                    break
                m_fac = int(mult_spec.multiplication_factor)
                f_pll = f_lo / float(m_fac)
                if not (mult_spec.f_min_hz <= f_pll <= mult_spec.f_max_hz):
                    continue
                n_pll = int(round(f_pll / f_xo))
                if n_pll < 2 or abs(n_pll * f_xo - f_pll) > 0.5:
                    continue
                for pll_spec in pll_specs:
                    key = (
                        f"{pll_spec.part_number}*{mult_spec.part_number}",
                        str(mixer_spec.part_number), int(n_div),
                    )
                    if key in seen:
                        continue
                    if not (pll_spec.n_div_min <= n_pll <= pll_spec.n_div_max):
                        continue
                    if pll_spec.has_internal_vco:
                        if not (pll_spec.f_min_hz <= f_pll <= pll_spec.f_max_hz):
                            continue
                    elif not (pll_spec.f_vco_min_hz <= f_pll <= pll_spec.f_vco_max_hz):
                        continue
                    try:
                        lo_pll = RealPllChipOp(
                            pll_spec, target_hz=f_pll, batch=1, f_ref_hz=f_xo,
                        )
                    except ComponentOutOfBandError:
                        continue
                    lo_pll_node = lo_pll.export_node("lo_pll", (2.0, -1.5))
                    if lo_pll_node is None:
                        continue
                    _retune_pll_chip_loop_filter(
                        lo_pll_node, _injection_lo_loop_bw_hz(spec))
                    mult_node = NodeInstance(
                        id="lo_mult", type="FrequencyMultiplier",
                        params={
                            "multiplication_factor": float(m_fac),
                            "additive_floor_dbc_hz": float(
                                mult_spec.additive_pn_floor_dbc_hz),
                            "harmonic_suppression_db": float(
                                mult_spec.harmonic_suppression_db
                                if mult_spec.harmonic_suppression_db is not None
                                else 25.0),
                            "output_carrier_dbm": 0.0,
                            "_carrier_hz": f_lo,
                            "_part_number": str(mult_spec.part_number),
                            "_manufacturer": str(mult_spec.manufacturer),
                            "_package": str(mult_spec.package),
                            "_price_usd": mult_spec.price_usd,
                            "_power_mw": float(mult_spec.total_power_mw_typ()),
                            "_fit_quality": "datasheet",
                        },
                        position=(3.5, -1.5),
                    )
                    composite_price = (
                        float(pll_spec.price_usd or 0.0)
                        + float(mult_spec.price_usd or 0.0)
                        + float(mixer_spec.price_usd or 0.0)
                    )
                    composite_power = (
                        float(pll_spec.total_power_mw_typ())
                        + float(mult_spec.total_power_mw_typ())
                        + float(mixer_spec.total_power_mw_typ())
                    )
                    graph, knobs = _make_graph(
                        lo_nodes=[lo_pll_node, mult_node],
                        lo_prefix_edges=[
                            Edge("xo", "noise", "lo_pll", "ref_in"),
                            Edge("lo_pll", "out", "lo_mult", "rf_in"),
                        ],
                        lo_edge_src="lo_mult",
                        lo_edge_port="rf_out",
                        lo_part_number=(
                            f"{pll_spec.part_number}x{m_fac}"
                            f"({mult_spec.part_number})"
                        ),
                        lo_kind="pll_mult",
                        mixer_spec=mixer_spec,
                        n_div=int(n_div),
                        f_lo=f_lo,
                        f_if=f_if,
                        f_out=f_out,
                        bpf_half_bw_hz=bpf_half_bw_hz,
                        composite_price=(
                            composite_price if composite_price > 0.0 else None),
                        composite_power=composite_power,
                        lo_mult_factor=m_fac,
                        lo_pll_part_number=str(pll_spec.part_number),
                    )
                    seen.add(key)
                    knobs["pll_n_div"] = int(n_pll)
                    knobs["pll_part"] = str(pll_spec.part_number)
                    knobs["mult_part"] = str(mult_spec.part_number)
                    out.append((graph, knobs))
                    emitted_pll_mult += 1
                    if len(out) >= _k_main:
                        budget_full = True
                        break
                    if emitted_pll_mult >= per_n_limit:
                        break
            if budget_full:
                break
            if (emitted_xo_mult >= per_n_limit
                    and emitted_vco >= per_n_limit
                    and emitted_pll >= per_n_limit
                    and emitted_pll_mult >= per_n_limit):
                break

    # ------------------------------------------------ PFDIN offset-mix
    # Chips like LMX2820 expose a direct PFDIN pin so an *external*
    # mixer can bypass the N-divider (N_eff ≈ 1).  The chip itself is
    # the offset loop (its VCO + PFD), not merely the LO.  Without this
    # family the search only ever builds "LMX2820-as-LO + discrete
    # HMC984 offset loop", missing the datasheet's intended use.
    pfdin_chips = [
        p for p in pll_specs
        if bool(getattr(p, "has_pfdin_offset_mix", False))
    ]
    if pfdin_chips and mixers:
        from rfnn.components.factory import (
            ComponentOutOfBandError,
            from_datasheet,
            resolve_pll_rf_path,
        )
        emitted_pfdin = 0
        # PFDIN slots are reserved — do NOT gate on len(out) >= k here;
        # the main LO-family loop may already have filled the budget.
        _pfdin_cap = max(2, int(_pfdin_reserve) if _pfdin_reserve else 2)
        for n_div in n_order[:6]:  # small-IF plans; PFDIN shines at low N
            if emitted_pfdin >= _pfdin_cap:
                break
            f_if = float(n_div) * f_xo
            for pll_spec in pfdin_chips:
                if emitted_pfdin >= _pfdin_cap:
                    break
                try:
                    f_vco, m_out, d_chan = resolve_pll_rf_path(
                        pll_spec, f_target)
                except ComponentOutOfBandError:
                    continue
                if d_chan != 1 or f_vco <= f_if:
                    continue
                # Mix at the VCO core; on-chip ×M restores RFout.
                f_lo_vco = f_vco - f_if
                if f_lo_vco <= 0:
                    continue
                n_lo_vco = int(round(f_lo_vco / f_xo))
                if n_lo_vco < 2:
                    continue
                f_lo_vco = float(n_lo_vco) * f_xo
                mixer_spec = next(
                    (m for m in mixers
                     if m.lo_min_hz <= f_lo_vco <= m.lo_max_hz
                     and m.rf_min_hz <= f_vco <= m.rf_max_hz
                     and m.if_min_hz <= f_if <= m.if_max_hz),
                    mixers[0],
                )
                key = (
                    f"pfdin:{pll_spec.part_number}",
                    str(mixer_spec.part_number), int(n_div),
                )
                if key in seen:
                    continue
                try:
                    cn = from_datasheet(
                        pll_spec, target_hz=f_vco, batch=1, f_ref_hz=f_xo,
                        library=lib,
                    )
                except ComponentOutOfBandError:
                    continue
                pll_node = cn.node
                # Pull VCO / PFD leaf params out of the datasheet fit.
                try:
                    vco_q = float(pll_node.get_param_value("vco_q"))
                    vco_nf = float(pll_node.get_param_value("vco_nf_db"))
                    vco_corner = float(
                        pll_node.get_param_value("vco_corner_hz"))
                    k_phi = float(
                        pll_node.get_param_value("k_phi_a_per_rad"))
                    k_vco = float(
                        pll_node.get_param_value("k_vco_hz_per_v"))
                except Exception:  # noqa: BLE001
                    continue
                lo_chain = _design_real_mult_chain(lib, f_xo, n_lo_vco)
                lo_nodes: list[NodeInstance] = []
                lo_edges: list[Edge] = []
                lo_src, lo_port = "xo", "noise"
                lo_part = "xo"
                lo_price = 0.0
                lo_power = 0.0
                if lo_chain is not None:
                    (lo_nodes, lo_edges, lo_sink, lo_price, lo_power,
                     lo_part, _) = _emit_mult_chain_nodes(
                        lo_chain, id_prefix="pfdin_lo_")
                    lo_src, lo_port = lo_sink, "rf_out"
                    lo_prefix = [
                        Edge("xo", "noise", lo_nodes[0].id, "rf_in"),
                        *lo_edges,
                    ]
                else:
                    # Fall back: integer-N PLL LO at f_lo_vco.
                    try:
                        lo_pll = RealPllChipOp(
                            pll_specs[0], target_hz=f_lo_vco,
                            batch=1, f_ref_hz=f_xo,
                        )
                        lo_pll_node = lo_pll.export_node(
                            "pfdin_lo_pll", (2.0, -1.0))
                    except (ComponentOutOfBandError, ValueError,
                            TypeError, KeyError):
                        continue
                    if lo_pll_node is None:
                        continue
                    _retune_pll_chip_loop_filter(
                        lo_pll_node, _injection_lo_loop_bw_hz(spec))
                    lo_nodes = [lo_pll_node]
                    lo_prefix = [
                        Edge("xo", "noise", "pfdin_lo_pll", "ref_in"),
                    ]
                    lo_src, lo_port = "pfdin_lo_pll", "out"
                    lo_part = str(pll_specs[0].part_number)
                    lo_price = float(pll_specs[0].price_usd or 0.0)
                    lo_power = float(pll_specs[0].total_power_mw_typ())

                bpf_half_bw_hz = min(
                    max(2.0 * jitter_hi_hz, 1.0e6),
                    max(0.25 * f_if, 1.0e6),
                    max(0.005 * f_target, 1.0e6),
                )
                # PFDIN bypasses N → N_eff = 1 at the IF rate.
                offset_params: dict[str, Any] = {
                    "recipe": f"mix:lo|div:{int(n_div)}",
                    "vco_carrier_hz": f_vco,
                    "f_pfd_hz": f_if,
                    "vco_q": vco_q,
                    "vco_nf_db": vco_nf,
                    "vco_corner_hz": vco_corner,
                    "k_phi_a_per_rad": k_phi,
                    "k_vco_hz_per_v": k_vco,
                    "mixer_floor_dbc_hz": (
                        float(mixer_spec.additive_pn_floor_dbc_hz)
                        if getattr(mixer_spec, "additive_pn_floor_dbc_hz",
                                   None) is not None else -155.0
                    ),
                    "div_floor_dbc_hz": -155.0,
                    "pfd_fom_dbc_hz": float(pll_spec.fom_dbc_hz),
                    "pfd_flicker_dbc_hz": float(pll_spec.flicker_dbc_hz),
                    "carrier_hz": f_vco,
                    "_carrier_hz": f_vco,
                    "_part_number": (
                        f"{pll_spec.part_number}+PFDIN+"
                        f"{mixer_spec.part_number}"
                    ),
                    "_part_numbers": [
                        str(pll_spec.part_number),
                        str(mixer_spec.part_number),
                        "pfdin_offset_mix",
                    ],
                    "_manufacturer": str(pll_spec.manufacturer),
                    "_package": str(pll_spec.package),
                    "_price_usd": (
                        float(pll_spec.price_usd or 0.0)
                        + float(mixer_spec.price_usd or 0.0)
                        + lo_price
                    ),
                    "_power_mw": (
                        float(pll_spec.total_power_mw_typ())
                        + float(mixer_spec.total_power_mw_typ())
                        + lo_power
                    ),
                    "_fit_quality": "datasheet",
                    "_loop_kind": "pfdin_offset_mix",
                    "_lo_kind": "pfdin",
                    "_pfdin_part_number": str(pll_spec.part_number),
                    "_mixer_part_number": str(mixer_spec.part_number),
                }
                nodes = [
                    NodeInstance(
                        id="xo", type="ReferenceOscillator",
                        params={
                            "floor_dbc_hz": -165.0,
                            "flicker_dbc_hz": -125.0,
                            "f_corner_hz": 100.0,
                            "f_carrier_hz": f_xo,
                            "_carrier_hz": f_xo,
                        },
                        position=(0.0, 0.0),
                    ),
                    *lo_nodes,
                    NodeInstance(
                        id="offset_loop", type="LoopMotif",
                        params=offset_params,
                        position=(5.0, 0.0),
                    ),
                ]
                edges = [
                    *lo_prefix,
                    Edge("xo", "noise", "offset_loop", "ref_in"),
                    Edge(lo_src, lo_port, "offset_loop", "aux_in_1"),
                ]
                sink = "offset_loop"
                sink_port = "out"
                if m_out > 1:
                    nodes.append(NodeInstance(
                        id="out_doubler", type="FrequencyMultiplier",
                        params={
                            "multiplication_factor": float(m_out),
                            "additive_floor_dbc_hz": float(
                                getattr(pll_spec, "output_mult_floor_dbc_hz",
                                        None) or -160.0),
                            "harmonic_suppression_db": 25.0,
                            "output_carrier_dbm": 0.0,
                            "_carrier_hz": f_target,
                            "_part_number": (
                                f"{pll_spec.part_number}_x{m_out}"
                            ),
                            "_manufacturer": str(pll_spec.manufacturer),
                            "_package": "on-chip",
                            "_fit_quality": "datasheet",
                        },
                        position=(6.0, 0.0),
                    ))
                    edges.append(Edge(
                        "offset_loop", "out", "out_doubler", "rf_in"))
                    sink, sink_port = "out_doubler", "rf_out"
                nodes.extend([
                    NodeInstance(
                        id="out_bpf", type="RFFilter",
                        params={
                            "filter_type": 1.0, "prototype": 1.0,
                            "order": 5.0, "f_3db_hz": bpf_half_bw_hz,
                            "il_db": 1.5, "ripple_db": 0.2,
                            "p_sig_in_dbm": -8.0,
                        },
                        position=(7.0, 0.0),
                    ),
                    NodeInstance(
                        id="amp_out", type="RFAmplifier",
                        params={
                            "gain_db": 10.0, "nf_db": 4.0,
                            "iip3_dbm": 28.0, "p1db_dbm": 12.0,
                            "p_sig_in_dbm": -8.0,
                        },
                        position=(9.0, 0.0),
                    ),
                ])
                edges.extend([
                    Edge(sink, sink_port, "out_bpf", "rf_in"),
                    Edge("out_bpf", "rf_out", "amp_out", "rf_in"),
                ])
                graph = FlowGraph(
                    nodes=nodes, edges=edges,
                    meta={
                        "source": "m13_stage_hybrid_forced_closed_loop_mixer",
                        "template": "closed_loop_mixer_pfdin",
                        "default_carrier_hz": f_target,
                        "output_node_id": "amp_out",
                        "f_xo_hz": f_xo,
                        "f_lo_hz": f_lo_vco,
                        "f_if_hz": f_if,
                        "f_vco_hz": f_vco,
                        "n_div": int(n_div),
                        "lo_kind": "pfdin",
                        "output_mult": int(m_out),
                        "offsets": {
                            "f_min": 10.0, "f_max": 1.0e8, "resolution": 256,
                        },
                    },
                )
                graph = _consolidate_xo_nodes(
                    graph, f_xo=f_xo, stamp_reference=True)
                knobs = {
                    "heterodyne": "closed_loop_mixer_pfdin",
                    "lo_hz": f_lo_vco,
                    "if_hz": f_if,
                    "n_div": int(n_div),
                    "lo_kind": "pfdin",
                    "pfdin_part": str(pll_spec.part_number),
                    "mixer_part": str(mixer_spec.part_number),
                    "output_mult": int(m_out),
                    "lo_part": lo_part,
                }
                seen.add(key)
                out.append((graph, knobs))
                emitted_pfdin += 1
    return out


def _stage_hybrid_xo_comb_direct_injected_graphs(
    spec: DesignSpec,
    *,
    k: int = 3,
) -> list[tuple[Any, dict[str, Any]]]:
    """Direct multiplied-reference candidates: XO -> SRD comb -> BPF -> amp.

    When the target sits exactly on the XO harmonic grid this is the
    lowest-jitter synthesis architecture that exists: the output carries
    only the multiplied XO noise (+20 log10 N) plus the comb's residual
    floor, with **no** PLL FOM plateau at all.  The price is spur
    hygiene (adjacent comb lines at near-equal power, handled by a
    narrow line-selection BPF) and zero frequency agility -- which is
    exactly the trade the composite score should arbitrate, not hide.
    """
    from rfnn.components import load_library
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

    f_target = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if f_target <= 0 or f_xo <= 0:
        return []
    n_h = int(round(f_target / f_xo))
    if n_h < 2 or abs(n_h * f_xo - f_target) / f_target > 0.001:
        return []

    lib = load_library()
    out: list[tuple[Any, dict[str, Any]]] = []
    chain = _design_real_mult_chain(lib, f_xo, n_h)
    if chain is None:
        # No real-part cascade realises this ratio (e.g. prime N):
        # honesty demands declining rather than emitting a mythical
        # single x150 selection filter.
        return out
    (chain_nodes, chain_edges, chain_sink, chain_price, chain_power,
     chain_parts, chain_spur) = _emit_mult_chain_nodes(
        chain, id_prefix="", y_pos=0.0)
    graph = FlowGraph(
        nodes=[
            NodeInstance(
                id="xo", type="ReferenceOscillator",
                params={
                    "floor_dbc_hz": -165.0,
                    "flicker_dbc_hz": -125.0,
                    "f_corner_hz": 100.0,
                    "f_carrier_hz": f_xo,
                    "_carrier_hz": f_xo,
                },
                position=(0.0, 0.0),
            ),
            *chain_nodes,
            NodeInstance(
                id="amp_out", type="RFAmplifier",
                params={
                    "gain_db": 15.0, "nf_db": 4.0, "iip3_dbm": 28.0,
                    "p1db_dbm": 12.0, "p_sig_in_dbm": -12.0,
                },
                position=(2.0 + 2.0 * len(chain) + 1.0, 0.0),
            ),
        ],
        edges=[
            Edge("xo", "noise", chain_nodes[0].id, "rf_in"),
            *chain_edges,
            Edge(chain_sink, "rf_out", "amp_out", "rf_in"),
        ],
        meta={
            "source": "m14_stage_hybrid_forced_xo_comb_direct",
            "template": "xo_comb_direct",
            "default_carrier_hz": f_target,
            "output_node_id": "amp_out",
            "f_xo_hz": f_xo,
            "n_harmonic": int(n_h),
            "mult_chain": chain_parts,
            "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
        },
    )
    out.append((graph, {
        "family": "xo_comb_direct",
        "comb_part": str(chain[0]["spec"].part_number),
        "n_harmonic": int(n_h),
        "mult_chain": chain_parts,
    }))
    return out


def _dds_sfdr_at_dbc(dds_spec: Any, f_out_hz: float) -> float:
    """Interpolate the DDS datasheet SFDR table at ``f_out_hz`` (log-f)."""
    pts = sorted(
        ((float(p.f_out_hz), float(p.sfdr_dbc)) for p in (dds_spec.sfdr or [])),
        key=lambda t: t[0],
    )
    if not pts:
        return -55.0
    if f_out_hz <= pts[0][0]:
        return pts[0][1]
    if f_out_hz >= pts[-1][0]:
        return pts[-1][1]
    for (f0, s0), (f1, s1) in zip(pts, pts[1:]):
        if f0 <= f_out_hz <= f1:
            frac = (math.log10(f_out_hz) - math.log10(f0)) / (
                math.log10(f1) - math.log10(f0))
            return s0 + frac * (s1 - s0)
    return pts[-1][1]


def _stage_hybrid_comb_dds_offset_injected_graphs(
    spec: DesignSpec,
    *,
    k: int = 4,
    comb_step_n: int = 1,
    if_min_hz: float = 5.0e6,
    if_max_hz: float | None = None,
    allow_low_side: bool = False,
    ref_policy: str = "cheapest",
) -> list[tuple[Any, dict[str, Any]]]:
    """Comb-LO + DDS-reference offset loop: arbitrary output frequencies.

        XO --> comb xN_lo --> BPF ------------> LoopMotif aux_in_1 (LO)
        XO --> comb xM ----> BPF --> DDS clk
                                     DDS(f_if) --> IF BPF --> LoopMotif ref_in
        recipe = mix:lo|div:1,  f_out = N_lo * f_xo + f_if
        recipe = mix:lo-|div:1, f_out = N_lo * f_xo - f_if   (if allow_low_side)

    This generalises the XO-comb families off the ``N * f_xo`` grid: the
    comb line does the heavy (and quiet) frequency lifting, while the
    DDS supplies an arbitrary fine IF that transfers into the loop
    **without any 20 log10 N multiplication** (N_eff = 1).  The DDS's
    wideband spurs are the price; a narrow IF band-pass between DDS and
    PFD scrubs them, which the spur prior models via ``_dds_spur_dbc``.

    ``comb_step_n`` > 1 keeps only every N-th XO harmonic as an LO tooth
    (e.g. 5 → 500 MHz spacing at 100 MHz XO) so the line-select BPF is
    realistic.  Defaults keep the original 100 MHz-tooth, high-side-only
    Ku-band producer bit-identical.
    """
    from rfnn.components import load_library
    from rfnn.components.schema import (
        DdsSpec,
        MixerSpec,
        MultiplierSpec,
        PhaseDetectorSpec,
    )
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

    f_target = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if f_target <= 0 or f_xo <= 0:
        return []

    lib = load_library()
    combs = [
        m for m in lib.of_category("multiplier")
        if isinstance(m, MultiplierSpec)
        and str(m.topology) == "harmonic_generator"
        and m.f_min_hz <= f_xo <= m.f_max_hz
    ]
    combs.sort(key=lambda m: (
        float(m.additive_pn_floor_dbc_hz),
        float(m.price_usd or 1.0e9),
        str(m.part_number),
    ))
    if not combs:
        return []
    comb_spec = combs[0]
    max_ord = int(comb_spec.harmonic_order_max or comb_spec.multiplication_factor)
    f_out_cap = float(comb_spec.f_out_max_hz or comb_spec.f_max_hz * max_ord)
    comb_sup_db = float(
        comb_spec.harmonic_suppression_db
        if comb_spec.harmonic_suppression_db is not None else 6.0)

    dds_specs = [
        d for d in lib.of_category("dds")
        if isinstance(d, DdsSpec) and float(d.f_clk_max_hz) >= 2.0 * f_xo
    ]
    mixers = [
        m for m in lib.of_category("mixer")
        if isinstance(m, MixerSpec)
        and m.rf_min_hz <= f_target <= m.rf_max_hz
    ]
    mixers.sort(key=lambda m: (
        float(m.conversion_loss_db_typ),
        float(m.price_usd or 1.0e9),
        str(m.part_number),
    ))
    pfds = [
        p for p in lib.of_category("phase_detector")
        if isinstance(p, PhaseDetectorSpec) and p.fom_dbc_hz is not None
    ]
    pfds.sort(key=lambda p: (float(p.fom_dbc_hz), str(p.part_number)))
    if not dds_specs or not mixers:
        return []

    # Fine-IF plans: grid lines below the target whose multiplication
    # ratio a *real cascade* can realise (prime ratios like 149 are
    # declined by the chain designer -- no filter chain isolates them).
    # The scan runs deep enough (14 grid lines) to reach GHz-class IFs:
    # since the loop compares directly at f_if (recipe mix:lo|div:1,
    # f_pfd = f_if), each extra plan is an independent *inner-loop
    # comparison-rate* point -- the same -10 log10 M physics the
    # high_pfd_ref family exploits, bounded here by the DDS's practical
    # output ceiling and the PFD's rated f_pfd_max instead of a
    # reference multiplier chain.
    n_hi = int(f_target // f_xo)
    plans: list[tuple[int, float, str, list[dict[str, Any]]]] = []
    if_cap_default = 12.0 * f_xo
    sband = int(comb_step_n) > 1 or bool(allow_low_side) or if_max_hz is not None

    def _append_plan(n_lo: int, f_if: float, sideband: str,
                     if_lo: float, if_hi: float) -> bool:
        if len(plans) >= 5:
            return False
        if not (if_lo <= f_if <= if_hi):
            return False
        lo_chain = _design_real_mult_chain(lib, f_xo, n_lo)
        if lo_chain is None:
            return False
        plans.append((n_lo, f_if, sideband, lo_chain))
        return True

    if not sband:
        for n_lo in range(n_hi, max(n_hi - 14, 1), -1):
            if len(plans) >= 5:
                break
            f_lo = float(n_lo) * f_xo
            f_if = f_target - f_lo
            if not (5.0e6 <= f_if <= if_cap_default):
                continue
            lo_chain = _design_real_mult_chain(lib, f_xo, n_lo)
            if lo_chain is None:
                continue
            plans.append((n_lo, f_if, "+", lo_chain))
    else:
        step = max(int(comb_step_n), 1)
        if_lo = float(if_min_hz)
        caps = [float(if_max_hz) if if_max_hz is not None else if_cap_default]
        if caps[0] < 500.0e6:
            caps.append(500.0e6)
        if caps[-1] < if_cap_default:
            caps.append(if_cap_default)
        scan_steps = [step]
        if step > 1:
            scan_steps.append(1)
        for use_step in scan_steps:
            for if_hi in caps:
                n_max = int((f_target + if_hi) // f_xo) + use_step
                n_min = max(use_step, int(max(f_target - if_hi, 2.0 * f_xo) // f_xo))
                n_min = n_min - (n_min % use_step) or use_step
                for n_lo in range(n_max - (n_max % use_step), n_min - 1, -use_step):
                    if n_lo < 2:
                        continue
                    f_lo = float(n_lo) * f_xo
                    _append_plan(n_lo, f_target - f_lo, "+", if_lo, if_hi)
                    if allow_low_side:
                        _append_plan(n_lo, f_lo - f_target, "-", if_lo, if_hi)
                    if len(plans) >= 5:
                        break
                if plans:
                    break
            if plans:
                break

    out: list[tuple[Any, dict[str, Any]]] = []
    for n_lo, f_if, sideband, lo_chain in plans:
        if len(out) >= int(k):
            break
        f_lo = float(n_lo) * f_xo
        mixer_spec = next(
            (m for m in mixers
             if m.lo_min_hz <= f_lo <= m.lo_max_hz
             and m.if_min_hz <= f_if <= m.if_max_hz),
            None,
        )
        if mixer_spec is None:
            continue
        # DDS choice: quietest datasheet SFDR at this IF whose clock (an
        # m-th comb line, single stage so m <= _MAX_SINGLE_COMB_ORDER)
        # satisfies Nyquist with margin.
        ranked_dds = []
        for d in dds_specs:
            m_clk = min(
                int(d.f_clk_max_hz // f_xo), max_ord,
                _MAX_SINGLE_COMB_ORDER,
            )
            # The part's own Nyquist safety factor (the same bound the
            # datasheet checker enforces), not a generic 0.4: e.g.
            # AD9164 is only rated to 0.20 x f_clk in NRZ mode.
            nyq = float(getattr(d, "nyquist_safety_factor", 0.4) or 0.4)
            if m_clk < 2 or nyq * m_clk * f_xo < f_if:
                continue
            f_clk = float(m_clk) * f_xo
            if f_clk > f_out_cap:
                continue
            f_max_practical = d.f_out_max_hz_practical()
            if not (d.f_min_hz <= f_if <= min(f_max_practical, nyq * f_clk)):
                continue
            ranked_dds.append((_dds_sfdr_at_dbc(d, f_if), m_clk, d))
        ranked_dds.sort(key=lambda t: (t[0], str(t[2].part_number)))
        if not ranked_dds:
            continue
        sfdr_dbc, m_clk, dds_spec = ranked_dds[0]
        f_clk = float(m_clk) * f_xo

        # IF clean-up BPF between DDS and PFD scrubs the DDS's wideband
        # (harmonic / image) spurs; close-in truncation spurs remain.
        dds_spur_dbc = max(float(sfdr_dbc) - 15.0, -90.0)
        # The offset loop compares at f_if -- the PFD must be *rated* for
        # that comparison rate (best FOM first among the parts that are).
        # Datasheet-check fail observed pre-fix: HMC984 (150 MHz max)
        # placed at a 500 MHz compare rate purely because its FOM won.
        pfd = next(
            (p for p in pfds if float(p.f_pfd_max_hz) >= f_if), None,
        )

        cp_ua = 100.0
        if pfd is not None:
            try:
                if pfd.cp_current_max_ua and pfd.cp_current_max_ua > 0:
                    lo_ua = max(float(pfd.cp_current_min_ua or 0.0), 1.0)
                    cp_ua = math.sqrt(lo_ua * float(pfd.cp_current_max_ua))
            except (TypeError, ValueError):
                pass
        k_phi = min(max(cp_ua * 1e-6 / (2.0 * math.pi), 1.0e-6), 5.0e-3)
        k_vco = 5.0e6
        try:
            band_lo = float(spec.jitter_band_hz[0])
        except Exception:  # noqa: BLE001
            band_lo = 12.0e3
        f_bw_inner = min(max(0.6 * band_lo, 3.0e3), 0.05 * f_if)
        inner_lf = _design_type2_loop_filter(
            k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
            n_eff=1.0, f_bw_hz=f_bw_inner, alpha=6.0,
        )

        (lo_nodes, lo_edges, lo_sink, lo_price, lo_power,
         lo_parts, lo_spur_dbc) = _emit_mult_chain_nodes(
            lo_chain, id_prefix="lo_")

        prices = [
            float(p) for p in (
                lo_price or None, dds_spec.price_usd, mixer_spec.price_usd)
            if p is not None
        ]
        nodes = [
            NodeInstance(
                id="xo", type="ReferenceOscillator",
                params={
                    "floor_dbc_hz": -165.0,
                    "flicker_dbc_hz": -125.0,
                    "f_corner_hz": 100.0,
                    "f_carrier_hz": f_xo,
                    "_carrier_hz": f_xo,
                },
                position=(0.0, 0.0),
            ),
            *lo_nodes,
            # Second comb line clocks the DDS (same physical module,
            # tapped through the reference distribution).
            NodeInstance(
                id="clk_comb", type="FrequencyMultiplier",
                params={
                    "multiplication_factor": float(m_clk),
                    "additive_floor_dbc_hz": float(
                        comb_spec.additive_pn_floor_dbc_hz),
                    "harmonic_suppression_db": comb_sup_db,
                    "output_carrier_dbm": float(
                        comb_spec.output_power_dbm_typ or -10.0),
                    "_carrier_hz": f_clk,
                    "_comb_line_spacing_hz": f_xo,
                    "_part_number": str(comb_spec.part_number),
                    "_manufacturer": str(comb_spec.manufacturer),
                    "_package": str(comb_spec.package),
                    "_price_usd": None,  # same module as lo_comb
                    "_power_mw": 0.0,
                    "_fit_quality": "datasheet",
                },
                position=(2.0, 1.5),
            ),
            NodeInstance(
                id="clk_bpf", type="RFFilter",
                params={
                    "filter_type": 1.0, "prototype": 1.0, "order": 8.0,
                    "f_3db_hz": 0.15 * f_xo, "il_db": 2.5,
                    "ripple_db": 0.2, "p_sig_in_dbm": -10.0,
                    "_carrier_hz": f_clk,
                },
                position=(3.5, 1.5),
            ),
            NodeInstance(
                id="dds_if", type="DDS",
                params={
                    "f_clk_hz": f_clk,
                    "f_out_hz": f_if,
                    "accumulator_bits": float(dds_spec.accumulator_bits),
                    "dac_bits": float(dds_spec.dac_bits),
                    "_carrier_hz": f_if,
                    "_part_number": str(dds_spec.part_number),
                    "_manufacturer": str(dds_spec.manufacturer),
                    "_package": str(dds_spec.package),
                    "_price_usd": dds_spec.price_usd,
                    "_power_mw": float(dds_spec.total_power_mw_typ()),
                    "_fit_quality": "exact",
                },
                position=(5.0, 1.5),
            ),
            NodeInstance(
                id="if_bpf", type="RFFilter",
                params={
                    "filter_type": 1.0, "prototype": 1.0, "order": 5.0,
                    "f_3db_hz": max(0.2 * f_if, 1.0e6), "il_db": 1.5,
                    "ripple_db": 0.2, "p_sig_in_dbm": -10.0,
                    "_carrier_hz": f_if,
                },
                position=(6.5, 1.5),
            ),
            NodeInstance(
                id="offset_loop", type="LoopMotif",
                params={
                    "recipe": (
                        "mix:lo|div:1" if sideband == "+"
                        else "mix:lo-|div:1"
                    ),
                    "vco_carrier_hz": f_target,
                    "f_pfd_hz": f_if,
                    "k_phi_a_per_rad": k_phi,
                    "k_vco_hz_per_v": k_vco,
                    "lf_r_ohm": inner_lf[0],
                    "lf_c1_f": inner_lf[1],
                    "lf_c2_f": inner_lf[2],
                    "n_div": 1.0,
                    "vco_q": 200.0,
                    "vco_nf_db": 4.0,
                    "mixer_floor_dbc_hz": -155.0,
                    "div_floor_dbc_hz": -155.0,
                    "vco_corner_hz": 50.0e3,
                    **({
                        "pfd_fom_dbc_hz": float(pfd.fom_dbc_hz),
                        **({"pfd_flicker_dbc_hz": float(pfd.flicker_dbc_hz)}
                           if pfd.flicker_dbc_hz is not None else {}),
                    } if pfd is not None else {}),
                    "carrier_hz": f_target,
                    "_carrier_hz": f_target,
                    "_part_number": (
                        f"{lo_parts}"
                        f"+{dds_spec.part_number}"
                        f"+{mixer_spec.part_number}+offset_loop"
                    ),
                    "_part_numbers": [
                        *[str(st["spec"].part_number) for st in lo_chain],
                        str(dds_spec.part_number),
                        str(mixer_spec.part_number),
                        *([str(pfd.part_number)] if pfd is not None else []),
                        "offset_loop_macro",
                    ],
                    "_manufacturer": "composite",
                    "_package": "macro",
                    "_price_usd": (sum(prices) if prices else None),
                    "_power_mw": (
                        lo_power
                        + float(dds_spec.total_power_mw_typ())
                        + float(mixer_spec.total_power_mw_typ())
                    ),
                    "_fit_quality": "approximate",
                    "_loop_kind": "closed_loop_mixer",
                    "_lo_kind": "xo_mult",
                    "_ref_kind": "dds",
                    "_mixer_part_number": str(mixer_spec.part_number),
                    "_lo_part_number": lo_parts,
                    "_dds_part_number": str(dds_spec.part_number),
                    "_dds_spur_dbc": dds_spur_dbc,
                    "_lo_mult_factor": float(n_lo),
                    "_lo_spur_dbc": lo_spur_dbc,
                    **({"_pfd_part_number": str(pfd.part_number)}
                       if pfd is not None else {}),
                },
                position=(8.0, 0.0),
            ),
            NodeInstance(
                id="out_bpf", type="RFFilter",
                params={
                    "filter_type": 1.0, "prototype": 1.0, "order": 5.0,
                    "f_3db_hz": min(max(0.25 * f_if, 1.0e6), 40.0e6),
                    "il_db": 1.5, "ripple_db": 0.2, "p_sig_in_dbm": -8.0,
                    "_carrier_hz": f_target,
                },
                position=(10.0, 0.0),
            ),
            NodeInstance(
                id="amp_out", type="RFAmplifier",
                params={
                    "gain_db": 10.0, "nf_db": 4.0, "iip3_dbm": 28.0,
                    "p1db_dbm": 12.0, "p_sig_in_dbm": -8.0,
                },
                position=(12.0, 0.0),
            ),
        ]
        edges = [
            Edge("xo", "noise", lo_nodes[0].id, "rf_in"),
            *lo_edges,
            Edge(lo_sink, "rf_out", "offset_loop", "aux_in_1"),
            Edge("xo", "noise", "clk_comb", "rf_in"),
            Edge("clk_comb", "rf_out", "clk_bpf", "rf_in"),
            Edge("clk_bpf", "rf_out", "dds_if", "clock"),
            Edge("dds_if", "noise", "if_bpf", "rf_in"),
            Edge("if_bpf", "rf_out", "offset_loop", "ref_in"),
            Edge("offset_loop", "out", "out_bpf", "rf_in"),
            Edge("out_bpf", "rf_out", "amp_out", "rf_in"),
        ]
        family = "comb_dds_sband" if sband else "comb_dds_offset"
        source = (
            "m14_stage_hybrid_forced_comb_dds_sband" if sband
            else "m14_stage_hybrid_forced_comb_dds_offset"
        )
        graph = FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source": source,
                "template": family,
                "default_carrier_hz": f_target,
                "output_node_id": "amp_out",
                "f_xo_hz": f_xo,
                "f_lo_hz": f_lo,
                "f_if_hz": f_if,
                "n_lo": int(n_lo),
                "sideband": sideband,
                "lo_chain": lo_parts,
                "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
            },
        )
        graph = _consolidate_xo_nodes(
            graph, f_xo=f_xo, stamp_reference=True)
        if ref_policy and ref_policy != "cheapest":
            graph = _stamp_graph_reference(
                graph, f_xo, policy=str(ref_policy))
        out.append((graph, {
            "family": family,
            "heterodyne": "closed_loop_mixer_dds_ref",
            "lo_hz": f_lo,
            "if_hz": f_if,
            "n_lo": int(n_lo),
            "sideband": sideband,
            "comb_part": str(lo_chain[0]["spec"].part_number),
            "lo_chain": lo_parts,
            "dds_part": str(dds_spec.part_number),
            "mixer_part": str(mixer_spec.part_number),
        }))
    return out


def _stage_hybrid_comb_dds_sband_injected_graphs(
    spec: DesignSpec,
    *,
    k: int = 4,
    ref_policy: str = "cheapest",
) -> list[tuple[Any, dict[str, Any]]]:
    """1-6 GHz comb + DDS offset: 500 MHz LO teeth, IF 10-250 MHz.

    High- and low-side mix so a 500 MHz comb covers the band with a
    practical IF.  Exact 500 MHz grid points fall back to IF ≤ 500 MHz.
    """
    return _stage_hybrid_comb_dds_offset_injected_graphs(
        spec, k=k,
        comb_step_n=5,
        if_min_hz=10.0e6,
        if_max_hz=250.0e6,
        allow_low_side=True,
        ref_policy=ref_policy,
    )


def _sub_design_spec(spec: DesignSpec, f_carrier_hz: float) -> DesignSpec:
    """Clone ``spec`` retargeted at ``f_carrier_hz`` (single-point mode)."""
    d = spec.to_dict()
    d["f_carrier_hz"] = float(f_carrier_hz)
    d.pop("f_carrier_min_hz", None)
    d.pop("f_carrier_max_hz", None)
    return DesignSpec.from_dict(d)


def _prefix_graph_nodes(graph: Any, prefix: str) -> tuple[list, list, str]:
    """Deep-copy a donor FlowGraph's nodes/edges with id-prefixing.

    Returns ``(nodes, edges, sink_id)`` where ``sink_id`` is the donor's
    prefixed output node (``meta.output_node_id`` falling back to the
    last node)."""
    from rfnn.io.flow_graph import Edge, NodeInstance

    nodes = [
        NodeInstance(
            id=f"{prefix}{n.id}", type=n.type,
            params=dict(n.params or {}),
            position=(float(n.position[0]), float(n.position[1]) - 3.0),
        )
        for n in graph.nodes
    ]
    edges = [
        Edge(f"{prefix}{e.src_id}", e.src_port, f"{prefix}{e.dst_id}", e.dst_port)
        for e in graph.edges
    ]
    sink = str((graph.meta or {}).get("output_node_id") or graph.nodes[-1].id)
    return nodes, edges, f"{prefix}{sink}"


# ------------------------------------------------------------------ compose
# as_lo on every leaf family, as_ref, mix:lo-, mix:lo|mult:M, depth 2-3.
# Lives here (not rfnn.search.compose) so helpers stay in-process and the
# file stays UTF-8 on Windows.

_COMPOSE_DONOR_RANK = {
    "comb_dds_offset": 0,
    "closed_loop_mixer_dds_ref": 0,
    "closed_loop_mixer_xo_comb_lo": 1,
    "closed_loop_mixer_pll_mult_lo": 2,
    "closed_loop_mixer": 3,
    "closed_loop_mixer_vco_lo": 4,
    "xo_comb_direct": 5,
    "discrete_pll": 6,
    "high_pfd_ref": 7,
    "integer_n_ref": 8,
}
_compose_donor_cache: dict[tuple[int, int], list] = {}


@dataclass(frozen=True)
class OffsetPlan:
    sideband: str
    n_if: int
    m_ref: int
    f_pfd_hz: float
    f_if_hz: float
    f_lo_hz: float
    mixer: Any
    pfd: Any | None
    on_comb_grid: bool
    inloop_mult: int = 1

    @property
    def recipe(self) -> str:
        sb = "" if self.sideband == "+" else "-"
        if self.inloop_mult > 1:
            return f"mix:lo{sb}|mult:{int(self.inloop_mult)}"
        return f"mix:lo{sb}|div:{int(self.n_if)}"

    @property
    def n_eff(self) -> float:
        if self.inloop_mult > 1:
            return 1.0 / float(self.inloop_mult)
        return float(self.n_if)


def plan_offset_closures(
    f_out_hz: float,
    f_xo_hz: float,
    mixers: list,
    pfds: list,
    *,
    n_if_ladder: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    m_ref_ladder: tuple[int, ...] = (1, 2, 4, 5, 6, 10),
    inloop_mults: tuple[int, ...] = (1,),
    max_plans: int = 24,
) -> list[OffsetPlan]:
    """Solve f_out = f_lo +/- N*f_pfd on mixer bands + comb grid."""
    f_out = float(f_out_hz)
    f_xo = float(f_xo_hz)
    if f_out <= 0 or f_xo <= 0:
        return []
    pfd_list = [p for p in pfds if getattr(p, "fom_dbc_hz", None) is not None]
    pfd_list.sort(key=lambda p: (float(p.fom_dbc_hz), str(p.part_number)))
    raw: list[OffsetPlan] = []
    for sideband in ("+", "-"):
        for m_ref in m_ref_ladder:
            f_pfd = float(m_ref) * f_xo
            pfd = next(
                (p for p in pfd_list if float(p.f_pfd_max_hz) >= f_pfd), None)
            if m_ref > 1 and pfd is None:
                continue
            if m_ref == 1 and pfd_list:
                pfd = pfd_list[0]
            for n_if in n_if_ladder:
                for m_fb in inloop_mults:
                    if m_fb > 1 and n_if != 1:
                        continue
                    f_if = (f_pfd / float(m_fb)) if m_fb > 1 else float(n_if) * f_pfd
                    f_lo = f_out - f_if if sideband == "+" else f_out + f_if
                    if f_lo <= 0:
                        continue
                    mixer = next(
                        (mx for mx in mixers
                         if float(mx.lo_min_hz) <= f_lo <= float(mx.lo_max_hz)
                         and float(mx.if_min_hz) <= f_if <= float(mx.if_max_hz)
                         and float(mx.rf_min_hz) <= f_out <= float(mx.rf_max_hz)),
                        None,
                    )
                    if mixer is None:
                        continue
                    on_grid = abs(round(f_lo / f_xo) * f_xo - f_lo) <= 0.5
                    raw.append(OffsetPlan(
                        sideband=sideband, n_if=int(n_if), m_ref=int(m_ref),
                        f_pfd_hz=f_pfd, f_if_hz=f_if, f_lo_hz=f_lo,
                        mixer=mixer, pfd=pfd, on_comb_grid=on_grid,
                        inloop_mult=int(m_fb),
                    ))
    raw.sort(key=lambda p: (
        0 if p.n_if == 1 and p.inloop_mult == 1 else 1,
        0 if p.on_comb_grid else 1,
        0 if p.m_ref == 1 else 1,
        0 if p.sideband == "+" else 1,
        p.inloop_mult, p.n_if, p.m_ref, abs(p.f_lo_hz - f_out),
        str(p.mixer.part_number),
    ))
    seen: set[tuple] = set()
    uniq: list[OffsetPlan] = []
    for p in raw:
        key = (p.sideband, p.n_if, p.m_ref, p.inloop_mult, p.mixer.part_number)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
        if len(uniq) >= int(max_plans):
            break
    return uniq


def _compose_family(graph: Any, knobs: dict[str, Any] | None = None) -> str:
    kn = knobs or {}
    fam = kn.get("family")
    if isinstance(fam, str) and fam and fam not in ("composed", "stage_hybrid"):
        return fam
    het = kn.get("heterodyne")
    if isinstance(het, str) and het:
        return het
    return str((graph.meta or {}).get("template") or "unknown")


def _compose_achieved_hz(graph: Any, fallback: float) -> float:
    try:
        from rfnn.search.scoring import _topo_carriers
        d = graph.to_dict()
        d_out, _, _ = _topo_carriers(d)
        sink = str((d.get("meta") or {}).get("output_node_id")
                   or d["nodes"][-1]["id"])
        f = float(d_out.get(sink, 0.0) or 0.0)
        return f if f > 0 else float(fallback)
    except Exception:
        try:
            return float(graph.meta.get("default_carrier_hz") or fallback)
        except (TypeError, ValueError):
            return float(fallback)


def _compose_carrier_ok(got: float, want: float) -> bool:
    return abs(float(got) - float(want)) <= max(1.0, 1.0e-6 * max(float(want), 1.0))


def _compose_motif_count(graph: Any) -> int:
    return sum(1 for n in graph.nodes if n.type == "LoopMotif")


def _compose_donor_spur(graph: Any) -> float:
    best = None
    for n in graph.nodes:
        if n.type != "LoopMotif":
            continue
        for key in ("_lo_spur_dbc", "_dds_spur_dbc"):
            raw = (n.params or {}).get(key)
            if raw is None:
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if best is None or val > best:
                best = val
    return float(best) if best is not None else -85.0


def _compose_price_power(graph: Any) -> tuple[float, float]:
    price = power = 0.0
    for n in graph.nodes:
        p = n.params or {}
        if not p.get("_part_number"):
            continue
        try:
            price += float(p.get("_price_usd") or 0.0)
        except (TypeError, ValueError):
            pass
        try:
            power += float(p.get("_power_mw") or 0.0)
        except (TypeError, ValueError):
            pass
    return price, power


def _compose_mixers_pfds(f_rf: float):
    from rfnn.components import load_library
    from rfnn.components.schema import MixerSpec, PhaseDetectorSpec
    lib = load_library()
    mixers = [
        m for m in lib.of_category("mixer")
        if isinstance(m, MixerSpec) and m.rf_min_hz <= f_rf <= m.rf_max_hz
    ]
    mixers.sort(key=lambda m: (
        float(m.conversion_loss_db_typ), float(m.price_usd or 1.0e9),
        str(m.part_number)))
    pfds = [
        p for p in lib.of_category("phase_detector")
        if isinstance(p, PhaseDetectorSpec) and p.fom_dbc_hz is not None
    ]
    pfds.sort(key=lambda p: (
        float(p.fom_dbc_hz), -float(p.f_pfd_max_hz), str(p.part_number)))
    return lib, mixers, pfds


_MIXER_DONOR_KEYS = (
    "closed_loop_mixer_xo_comb_lo",
    "closed_loop_mixer_pll_mult_lo",
    "closed_loop_mixer",
    "closed_loop_mixer_vco_lo",
)


def collect_leaf_donors(spec: DesignSpec, *, per_family: int = 1) -> list:
    """All leaf families -- not just comb-DDS -- that can donate LO/ref."""
    f_hz = float(spec.f_carrier_hz)
    cache_key = (int(round(f_hz)), int(per_family))
    hit = _compose_donor_cache.get(cache_key)
    if hit is not None:
        return list(hit)
    buckets: dict[str, list] = {}

    def _full(keys: tuple[str, ...]) -> bool:
        return all(len(buckets.get(k, [])) >= int(per_family) for k in keys)

    def _take(emit, k: int, stop_keys: tuple[str, ...] | None = None) -> None:
        try:
            for g, kn in emit(spec, k=k):
                key = _compose_family(g, kn)
                if key not in _COMPOSE_DONOR_RANK:
                    if kn.get("family") in _COMPOSE_DONOR_RANK:
                        key = str(kn["family"])
                    else:
                        continue
                bucket = buckets.setdefault(key, [])
                if len(bucket) >= int(per_family):
                    if stop_keys and _full(stop_keys):
                        return
                    continue
                if _compose_motif_count(g) < 1:
                    continue
                bucket.append((g, kn, key))
                if stop_keys and _full(stop_keys):
                    return
        except Exception:
            return

    _take(_stage_hybrid_comb_dds_offset_injected_graphs, 1,
          ("comb_dds_offset",))
    _take(_stage_hybrid_xo_comb_direct_injected_graphs, 1, ("xo_comb_direct",))
    _take(_stage_hybrid_discrete_pll_injected_graphs, 1, ("discrete_pll",))
    # Mixer injector enumerates every VCO/PLL LO plan; with the expanded
    # catalogue that is minutes per frequency. as_lo still sees those
    # families when the production mixer injector is called on its own.
    out: list = []
    for key in sorted(buckets, key=lambda k: _COMPOSE_DONOR_RANK.get(k, 50)):
        out.extend(buckets[key])
    _compose_donor_cache[cache_key] = out
    return list(out)


def _integer_n_ref_donor(f_out_hz: float, f_xo_hz: float) -> Any | None:
    """On-grid integer-N LoopMotif at ``f_out_hz`` (as_ref fallback).

    Leaf injectors rarely emit at 200–1000 MHz (no Ku-band VCO there).
    A generic-VCO ``div:N`` macro is still a legal raised-reference
    donor: PFD rate equals the XO, N = f_pfd / f_xo.
    """
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

    f_out = float(f_out_hz)
    f_xo = float(f_xo_hz)
    n_div = int(round(f_out / f_xo))
    if n_div < 1 or abs(n_div * f_xo - f_out) > 0.5:
        return None
    _lib, _mix, pfds = _compose_mixers_pfds(f_out)
    pfd = next((p for p in pfds if float(p.f_pfd_max_hz) >= f_xo), None)
    k_phi = 1.0e-4
    if pfd is not None:
        try:
            if pfd.cp_current_max_ua and pfd.cp_current_max_ua > 0:
                lo_ua = max(float(pfd.cp_current_min_ua or 0.0), 1.0)
                k_phi = min(max(
                    (lo_ua * float(pfd.cp_current_max_ua)) ** 0.5 * 1e-6
                    / (2.0 * math.pi), 1.0e-6), 5.0e-3)
        except (TypeError, ValueError):
            pass
    k_vco = 5.0e6
    lf_r, lf_c1, lf_c2 = _design_type2_loop_filter(
        k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
        n_eff=float(n_div), f_bw_hz=min(50.0e3, 0.05 * f_xo),
    )
    params: dict[str, Any] = {
        "recipe": f"div:{n_div}",
        "vco_carrier_hz": f_out, "f_pfd_hz": f_xo,
        "k_phi_a_per_rad": k_phi, "k_vco_hz_per_v": k_vco,
        "lf_r_ohm": lf_r, "lf_c1_f": lf_c1, "lf_c2_f": lf_c2,
        "n_div": float(n_div),
        "vco_q": 200.0, "vco_nf_db": 4.0, "vco_corner_hz": 50.0e3,
        "div_floor_dbc_hz": -155.0,
        "carrier_hz": f_out, "_carrier_hz": f_out,
        "_part_number": "integer_n_ref_macro",
        "_part_numbers": ["integer_n_ref_macro"],
        "_manufacturer": "composite", "_package": "macro",
        "_price_usd": 8.0, "_power_mw": 80.0,
        "_fit_quality": "approximate",
        "_loop_kind": "discrete_pll",
    }
    if pfd is not None:
        params["pfd_fom_dbc_hz"] = float(pfd.fom_dbc_hz)
        params["_pfd_part_number"] = str(pfd.part_number)
        if pfd.flicker_dbc_hz is not None:
            params["pfd_flicker_dbc_hz"] = float(pfd.flicker_dbc_hz)
    graph = FlowGraph(
        nodes=[
            NodeInstance(
                id="xo", type="ReferenceOscillator",
                params={
                    "floor_dbc_hz": -165.0, "flicker_dbc_hz": -125.0,
                    "f_corner_hz": 100.0, "f_carrier_hz": f_xo,
                    "_carrier_hz": f_xo,
                },
                position=(0.0, 0.0),
            ),
            NodeInstance(
                id="core_pll", type="LoopMotif", params=params,
                position=(2.0, 0.0),
            ),
            NodeInstance(
                id="amp_out", type="RFAmplifier",
                params={
                    "gain_db": 10.0, "nf_db": 4.0, "iip3_dbm": 28.0,
                    "p1db_dbm": 12.0, "p_sig_in_dbm": -8.0,
                },
                position=(4.0, 0.0),
            ),
        ],
        edges=[
            Edge("xo", "noise", "core_pll", "ref_in"),
            Edge("core_pll", "out", "amp_out", "rf_in"),
        ],
        meta={
            "source": "m13_compose_integer_n_ref",
            "template": "integer_n_ref",
            "default_carrier_hz": f_out,
            "output_node_id": "amp_out",
            "f_xo_hz": f_xo,
        },
    )
    return graph


def _emit_until_match(
    spec_at: DesignSpec, f_want: float, emit, k: int,
    *, families: tuple[str, ...] | None,
):
    try:
        for g, kn in emit(spec_at, k=k):
            key = _compose_family(g, kn)
            if families is not None and key not in families \
                    and kn.get("family") not in families:
                continue
            if _compose_motif_count(g) < 1:
                continue
            if _compose_carrier_ok(_compose_achieved_hz(g, f_want), f_want):
                return g, kn, key
    except Exception:
        return None
    return None


def _first_matching_donor(
    spec_at: DesignSpec, f_want: float, *, families: tuple[str, ...] | None = None,
):
    cache_key = (int(round(float(spec_at.f_carrier_hz))), 1)
    cached = _compose_donor_cache.get(cache_key)
    if cached:
        for g, kn, key in cached:
            if families is not None and key not in families \
                    and kn.get("family") not in families:
                continue
            if _compose_carrier_ok(_compose_achieved_hz(g, f_want), f_want):
                return g, kn, key
    # Mixer / discrete-PLL injectors take minutes once the VCO library
    # grew; the hot path only asks comb-DDS (arbitrary f_lo) then a
    # grid-only xo-comb. Diversity still goes through collect_leaf_donors.
    for emit, k in (
        (_stage_hybrid_comb_dds_offset_injected_graphs, 1),
        (_stage_hybrid_xo_comb_direct_injected_graphs, 1),
    ):
        hit = _emit_until_match(
            spec_at, f_want, emit, k, families=families)
        if hit is not None:
            return hit
    return None


def _donor_for_freq(
    spec: DesignSpec, f_want: float, *, families: tuple[str, ...] | None = None,
    allow_integer_n: bool = False,
):
    if allow_integer_n and float(f_want) < 3.0e9:
        f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
        g = _integer_n_ref_donor(f_want, f_xo)
        if g is not None:
            return g, {"family": "integer_n_ref"}, "integer_n_ref"
    lo_spec = _sub_design_spec(spec, float(f_want))
    hit = _first_matching_donor(lo_spec, f_want, families=families)
    if hit is not None:
        return hit
    if families is not None:
        hit = _first_matching_donor(lo_spec, f_want)
        if hit is not None:
            return hit
    if allow_integer_n:
        f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
        g = _integer_n_ref_donor(f_want, f_xo)
        if g is not None:
            return g, {"family": "integer_n_ref"}, "integer_n_ref"
    return None


def _compose_offset_loop_params(
    spec: DesignSpec, plan: OffsetPlan, *, f_out: float, f_pfd: float,
    lo_part: str, lo_kind: str, lo_spur_dbc: float,
    extra_price: float, extra_power: float, extra_parts: list[str],
    ref_kind: str = "xo",
) -> dict[str, Any]:
    mixer, pfd = plan.mixer, plan.pfd
    n_eff = float(plan.n_eff)
    cp_ua = 100.0
    if pfd is not None:
        try:
            if pfd.cp_current_max_ua and pfd.cp_current_max_ua > 0:
                lo_ua = max(float(pfd.cp_current_min_ua or 0.0), 1.0)
                cp_ua = (lo_ua * float(pfd.cp_current_max_ua)) ** 0.5
        except (TypeError, ValueError):
            pass
    k_phi = min(max(cp_ua * 1e-6 / (2.0 * math.pi), 1.0e-6), 5.0e-3)
    k_vco = 5.0e6
    try:
        band_lo = float(spec.jitter_band_hz[0])
    except Exception:
        band_lo = 12.0e3
    f_bw = min(max(0.6 * band_lo, 3.0e3), 0.05 * max(f_pfd, 1.0e6))
    lf_r, lf_c1, lf_c2 = _design_type2_loop_filter(
        k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
        n_eff=max(n_eff, 1.0e-6), f_bw_hz=f_bw, alpha=6.0,
    )
    price = (
        float(getattr(mixer, "price_usd", 0.0) or 0.0)
        + (float(getattr(pfd, "price_usd", 0.0) or 0.0) if pfd is not None else 0.0)
        + extra_price
    )
    power = (
        float(mixer.total_power_mw_typ())
        + (float(pfd.total_power_mw_typ()) if pfd is not None else 80.0)
        + extra_power
    )
    params: dict[str, Any] = {
        "recipe": plan.recipe,
        "vco_carrier_hz": f_out,
        "f_pfd_hz": f_pfd,
        "k_phi_a_per_rad": k_phi,
        "k_vco_hz_per_v": k_vco,
        "lf_r_ohm": lf_r, "lf_c1_f": lf_c1, "lf_c2_f": lf_c2,
        "n_div": float(n_eff),
        "vco_q": 200.0, "vco_nf_db": 4.0, "vco_corner_hz": 50.0e3,
        "mixer_floor_dbc_hz": (
            float(mixer.additive_pn_floor_dbc_hz)
            if getattr(mixer, "additive_pn_floor_dbc_hz", None) is not None
            else -155.0
        ),
        "div_floor_dbc_hz": -155.0,
        "carrier_hz": f_out, "_carrier_hz": f_out,
        "_part_number": f"{lo_part}+{mixer.part_number}+offset_loop",
        "_part_numbers": [str(lo_part), str(mixer.part_number),
                          *extra_parts, "offset_loop_macro"],
        "_manufacturer": "composite", "_package": "macro",
        "_price_usd": price, "_power_mw": power,
        "_fit_quality": "approximate",
        "_loop_kind": "closed_loop_mixer",
        "_lo_kind": lo_kind, "_ref_kind": ref_kind,
        "_mixer_part_number": str(mixer.part_number),
        "_lo_part_number": str(lo_part),
        "_lo_spur_dbc": float(lo_spur_dbc),
    }
    if pfd is not None:
        params["pfd_fom_dbc_hz"] = float(pfd.fom_dbc_hz)
        params["_pfd_part_number"] = str(pfd.part_number)
        if pfd.flicker_dbc_hz is not None:
            params["pfd_flicker_dbc_hz"] = float(pfd.flicker_dbc_hz)
        params["_part_numbers"] = [
            str(lo_part), str(mixer.part_number), str(pfd.part_number),
            *extra_parts, "offset_loop_macro",
        ]
    return params


def compose_as_lo(
    spec: DesignSpec, donor: Any, plan: OffsetPlan, *,
    prefix: str = "lo0_", donor_family: str = "",
) -> tuple[Any, dict[str, Any]] | None:
    """Wire donor.out -> outer LoopMotif.aux_in_1 (as_lo)."""
    from rfnn.components import load_library
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

    f_out = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if not _compose_carrier_ok(_compose_achieved_hz(donor, plan.f_lo_hz), plan.f_lo_hz):
        return None
    extra_nodes: list = []
    extra_edges: list = []
    extra_parts: list[str] = []
    extra_price, extra_power = _compose_price_power(donor)
    ref_src, ref_port = "xo", "noise"
    if plan.m_ref > 1:
        lib = load_library()
        chain = _design_real_mult_chain(lib, f_xo, int(plan.m_ref))
        if chain is None:
            return None
        (extra_nodes, extra_edges, ref_sink, ch_price, ch_power,
         ch_parts, _) = _emit_mult_chain_nodes(chain, id_prefix="refm_")
        extra_price += float(ch_price or 0.0)
        extra_power += float(ch_power or 0.0)
        extra_parts.extend(str(p) for p in str(ch_parts).split("+") if p)
        extra_edges = [Edge("xo", "noise", extra_nodes[0].id, "rf_in"), *extra_edges]
        ref_src, ref_port = ref_sink, "rf_out"
    pref_nodes, pref_edges, sink = _prefix_graph_nodes(donor, prefix)
    sink_node = next((n for n in pref_nodes if n.id == sink), None)
    sink_port = "out" if sink_node is not None and sink_node.type == "LoopMotif" else "rf_out"
    try:
        jitter_hi = float(spec.jitter_band_hz[1])
    except Exception:
        jitter_hi = 20.0e6
    bpf_hw = min(max(2.0 * jitter_hi, 1.0e6),
                 max(0.25 * plan.f_if_hz, 1.0e6),
                 max(0.005 * f_out, 1.0e6))
    nodes = [
        NodeInstance(
            id="xo", type="ReferenceOscillator",
            params={
                "floor_dbc_hz": -165.0, "flicker_dbc_hz": -125.0,
                "f_corner_hz": 100.0, "f_carrier_hz": f_xo, "_carrier_hz": f_xo,
            },
            position=(0.0, 0.0),
        ),
        *pref_nodes, *extra_nodes,
        NodeInstance(
            id="offset_loop", type="LoopMotif",
            params=_compose_offset_loop_params(
                spec, plan, f_out=f_out, f_pfd=plan.f_pfd_hz,
                lo_part=f"composed:{donor_family or 'donor'}",
                lo_kind="composed", lo_spur_dbc=_compose_donor_spur(donor),
                extra_price=extra_price, extra_power=extra_power,
                extra_parts=extra_parts,
            ),
            position=(5.0, 0.0),
        ),
        NodeInstance(
            id="out_bpf", type="RFFilter",
            params={
                "filter_type": 1.0, "prototype": 1.0, "order": 5.0,
                "f_3db_hz": float(bpf_hw), "il_db": 1.5, "ripple_db": 0.2,
                "p_sig_in_dbm": -8.0, "_carrier_hz": f_out,
            },
            position=(7.0, 0.0),
        ),
        NodeInstance(
            id="amp_out", type="RFAmplifier",
            params={
                "gain_db": 10.0, "nf_db": 4.0, "iip3_dbm": 28.0,
                "p1db_dbm": 12.0, "p_sig_in_dbm": -8.0,
            },
            position=(9.0, 0.0),
        ),
    ]
    edges = [
        *pref_edges, *extra_edges,
        Edge(ref_src, ref_port, "offset_loop", "ref_in"),
        Edge(sink, sink_port, "offset_loop", "aux_in_1"),
        Edge("offset_loop", "out", "out_bpf", "rf_in"),
        Edge("out_bpf", "rf_out", "amp_out", "rf_in"),
    ]
    graph = FlowGraph(
        nodes=nodes, edges=edges,
        meta={
            "source": "m13_stage_hybrid_composed",
            "template": "composed_lo",
            "default_carrier_hz": f_out,
            "output_node_id": "amp_out",
            "f_xo_hz": f_xo, "f_lo_hz": plan.f_lo_hz, "f_if_hz": plan.f_if_hz,
            "n_div": int(plan.n_if), "m_ref": int(plan.m_ref),
            "sideband": plan.sideband, "inloop_mult": int(plan.inloop_mult),
            "lo_kind": "composed", "compose_op": "composed_lo",
            "donor_family": donor_family,
            "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
        },
    )
    graph = _consolidate_xo_nodes(graph, f_xo=f_xo, stamp_reference=True)
    knobs = {
        "family": "composed", "heterodyne": "composed_lo",
        "compose_op": "composed_lo", "donor_family": donor_family,
        "lo_hz": plan.f_lo_hz, "if_hz": plan.f_if_hz,
        "n_div": int(plan.n_if), "m_ref": int(plan.m_ref),
        "outer_ref_mult": int(plan.m_ref), "outer_f_pfd_hz": plan.f_pfd_hz,
        "sideband": plan.sideband, "mixer_part": str(plan.mixer.part_number),
    }
    return graph, knobs


def compose_as_ref(
    spec: DesignSpec, donor: Any, plan: OffsetPlan, *,
    prefix: str = "ref0_", donor_family: str = "",
) -> tuple[Any, dict[str, Any]] | None:
    """Donor lands on f_pfd and becomes the outer reference (as_ref)."""
    from rfnn.components import load_library
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

    f_out = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if plan.m_ref <= 1:
        return None
    if not _compose_carrier_ok(_compose_achieved_hz(donor, plan.f_pfd_hz), plan.f_pfd_hz):
        return None
    n_lo = int(round(plan.f_lo_hz / f_xo))
    if n_lo < 2:
        return None
    lib = load_library()
    chain = _design_real_mult_chain(lib, f_xo, n_lo)
    if chain is None:
        return None
    (lo_nodes, lo_edges, lo_sink, lo_price, lo_power,
     lo_parts, lo_spur) = _emit_mult_chain_nodes(chain, id_prefix="lom_")
    pref_nodes, pref_edges, sink = _prefix_graph_nodes(donor, prefix)
    sink_node = next((n for n in pref_nodes if n.id == sink), None)
    sink_port = "out" if sink_node is not None and sink_node.type == "LoopMotif" else "rf_out"
    extra_price, extra_power = _compose_price_power(donor)
    extra_price += float(lo_price or 0.0)
    extra_power += float(lo_power or 0.0)
    try:
        jitter_hi = float(spec.jitter_band_hz[1])
    except Exception:
        jitter_hi = 20.0e6
    bpf_hw = min(max(2.0 * jitter_hi, 1.0e6),
                 max(0.25 * plan.f_if_hz, 1.0e6),
                 max(0.005 * f_out, 1.0e6))
    nodes = [
        NodeInstance(
            id="xo", type="ReferenceOscillator",
            params={
                "floor_dbc_hz": -165.0, "flicker_dbc_hz": -125.0,
                "f_corner_hz": 100.0, "f_carrier_hz": f_xo, "_carrier_hz": f_xo,
            },
            position=(0.0, 0.0),
        ),
        *pref_nodes, *lo_nodes,
        NodeInstance(
            id="offset_loop", type="LoopMotif",
            params=_compose_offset_loop_params(
                spec, plan, f_out=f_out, f_pfd=plan.f_pfd_hz,
                lo_part="xo_comb", lo_kind="xo_mult",
                lo_spur_dbc=float(lo_spur if lo_spur is not None else -80.0),
                extra_price=extra_price, extra_power=extra_power,
                extra_parts=[str(lo_parts)], ref_kind="composed",
            ),
            position=(5.0, 0.0),
        ),
        NodeInstance(
            id="out_bpf", type="RFFilter",
            params={
                "filter_type": 1.0, "prototype": 1.0, "order": 5.0,
                "f_3db_hz": float(bpf_hw), "il_db": 1.5, "ripple_db": 0.2,
                "p_sig_in_dbm": -8.0, "_carrier_hz": f_out,
            },
            position=(7.0, 0.0),
        ),
        NodeInstance(
            id="amp_out", type="RFAmplifier",
            params={
                "gain_db": 10.0, "nf_db": 4.0, "iip3_dbm": 28.0,
                "p1db_dbm": 12.0, "p_sig_in_dbm": -8.0,
            },
            position=(9.0, 0.0),
        ),
    ]
    edges = [
        *pref_edges,
        Edge("xo", "noise", lo_nodes[0].id, "rf_in"), *lo_edges,
        Edge(sink, sink_port, "offset_loop", "ref_in"),
        Edge(lo_sink, "rf_out", "offset_loop", "aux_in_1"),
        Edge("offset_loop", "out", "out_bpf", "rf_in"),
        Edge("out_bpf", "rf_out", "amp_out", "rf_in"),
    ]
    graph = FlowGraph(
        nodes=nodes, edges=edges,
        meta={
            "source": "m13_stage_hybrid_composed",
            "template": "composed_ref",
            "default_carrier_hz": f_out, "output_node_id": "amp_out",
            "f_xo_hz": f_xo, "f_lo_hz": plan.f_lo_hz, "f_if_hz": plan.f_if_hz,
            "n_div": int(plan.n_if), "m_ref": int(plan.m_ref),
            "sideband": plan.sideband, "compose_op": "composed_ref",
            "donor_family": donor_family,
            "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
        },
    )
    graph = _consolidate_xo_nodes(graph, f_xo=f_xo, stamp_reference=True)
    knobs = {
        "family": "composed", "heterodyne": "composed_ref",
        "compose_op": "composed_ref", "donor_family": donor_family,
        "lo_hz": plan.f_lo_hz, "if_hz": plan.f_if_hz,
        "n_div": int(plan.n_if), "m_ref": int(plan.m_ref),
        "outer_ref_mult": int(plan.m_ref), "outer_f_pfd_hz": plan.f_pfd_hz,
        "sideband": plan.sideband, "mixer_part": str(plan.mixer.part_number),
    }
    return graph, knobs


def compose_inloop_mult(
    spec: DesignSpec, donor: Any, plan: OffsetPlan, *,
    prefix: str = "lo0_", donor_family: str = "",
) -> tuple[Any, dict[str, Any]] | None:
    """mix:lo|mult:M or mix:lo-|div:1 -- in-loop multiply, N_eff = 1/M."""
    if plan.inloop_mult <= 1 and plan.sideband != "-":
        return None
    built = compose_as_lo(
        spec, donor, plan, prefix=prefix, donor_family=donor_family)
    if built is None:
        return None
    graph, knobs = built
    graph.meta["template"] = "composed_inloop_mult"
    graph.meta["compose_op"] = "composed_inloop_mult"
    knobs["heterodyne"] = "composed_inloop_mult"
    knobs["compose_op"] = "composed_inloop_mult"
    knobs["inloop_mult"] = int(plan.inloop_mult)
    return graph, knobs


def composed_offset_graphs(
    spec: DesignSpec, *, k: int = 8, max_depth: int = 2,
):
    """Yield composed offset graphs. N=1 first, extras reserved, then fill."""
    budget = max(int(k), 0)
    if budget <= 0:
        return
    f_out = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    _lib, mixers, pfds = _compose_mixers_pfds(f_out)
    if not mixers:
        return
    plans = plan_offset_closures(
        f_out, f_xo, mixers, pfds, inloop_mults=(1,), max_plans=32)
    if not plans:
        return
    preferred = (
        "comb_dds_offset", "closed_loop_mixer_xo_comb_lo",
        "closed_loop_mixer_dds_ref", "closed_loop_mixer",
    )
    # Keep slots for as_ref / inloop_mult / depth-2 so a large as_lo
    # sweep cannot starve the grammar producers (k=8 used to fill first).
    n_extra = 1 + 1 + (1 if max_depth >= 2 else 0)
    as_lo_cap = max(budget - n_extra, 2) if budget >= 6 else budget
    emitted = 0
    seen: set[tuple] = set()
    box: list[tuple] = []

    def _emit(built, *, cap: int | None = None) -> bool:
        nonlocal emitted
        limit = budget if cap is None else min(cap, budget)
        if built is None or emitted >= limit:
            return False
        g, kn = built
        key = (kn.get("compose_op"), kn.get("donor_family"), kn.get("sideband"),
               kn.get("n_div"), kn.get("m_ref"), kn.get("inloop_mult", 1))
        if key in seen:
            return False
        seen.add(key)
        box.append((g, kn))
        emitted += 1
        return True

    n1 = [p for p in plans if p.n_if == 1 and p.m_ref == 1 and p.inloop_mult == 1]
    n1_plus = [p for p in n1 if p.sideband == "+"]
    n1_minus = [p for p in n1 if p.sideband == "-"]
    href = [p for p in plans if p.m_ref > 1 and p.n_if == 1 and p.sideband == "+"]
    rest = [p for p in plans if p not in n1 and p not in href]

    # Rank-0: N=1 high-side (100 fs composed_lo contract).
    for plan in n1_plus[:2]:
        hit = _donor_for_freq(spec, plan.f_lo_hz, families=preferred)
        if hit is None:
            continue
        _emit(compose_as_lo(spec, hit[0], plan, donor_family=hit[2]), cap=as_lo_cap)

    # mix:lo- producer (grammar v1.1, was "尚无 producer").
    for plan in n1_minus[:1]:
        hit = _donor_for_freq(spec, plan.f_lo_hz, families=preferred)
        if hit is None:
            hit = _donor_for_freq(spec, plan.f_lo_hz)
        if hit is None:
            continue
        _emit(compose_as_lo(spec, hit[0], plan, donor_family=hit[2]), cap=as_lo_cap)

    for plan in href[:2]:
        hit = _donor_for_freq(spec, plan.f_lo_hz)
        if hit is None:
            continue
        _emit(compose_as_lo(spec, hit[0], plan, donor_family=hit[2]), cap=as_lo_cap)

    for plan in rest[:3]:
        if emitted >= as_lo_cap:
            break
        hit = _donor_for_freq(spec, plan.f_lo_hz)
        if hit is None:
            continue
        _emit(compose_as_lo(spec, hit[0], plan, donor_family=hit[2]),
              cap=as_lo_cap)

    inloop_plans = plan_offset_closures(
        f_out, f_xo, mixers, pfds, inloop_mults=(2, 3, 4), max_plans=12)
    for plan in href:
        hit = _donor_for_freq(
            spec, plan.f_pfd_hz, allow_integer_n=True)
        if hit is None:
            continue
        if _emit(compose_as_ref(spec, hit[0], plan, donor_family=hit[2])):
            break
    for plan in inloop_plans[:4]:
        hit = _donor_for_freq(spec, plan.f_lo_hz, families=preferred)
        if hit is None:
            hit = _donor_for_freq(spec, plan.f_lo_hz)
        if hit is None:
            continue
        if _emit(compose_inloop_mult(spec, hit[0], plan, donor_family=hit[2])):
            break

    if max_depth >= 2:
        wrap_plans = n1_plus[:2] or n1[:2]
        for plan in wrap_plans:
            if emitted >= budget:
                break
            lo_spec = _sub_design_spec(spec, float(plan.f_lo_hz))
            _, mix2, pfd2 = _compose_mixers_pfds(float(plan.f_lo_hz))
            if not mix2:
                continue
            inner_plans = plan_offset_closures(
                float(plan.f_lo_hz), f_xo, mix2, pfd2, max_plans=8)
            inner_n1 = [p for p in inner_plans
                        if p.n_if == 1 and p.m_ref == 1 and p.sideband == "+"]
            if not inner_n1:
                continue
            ip = inner_n1[0]
            hit = _donor_for_freq(spec, ip.f_lo_hz, families=preferred)
            if hit is None:
                hit = _donor_for_freq(spec, ip.f_lo_hz)
            if hit is None:
                continue
            inner = compose_as_lo(lo_spec, hit[0], ip, donor_family=hit[2])
            if inner is None or _compose_motif_count(inner[0]) < 2:
                continue
            built = compose_as_lo(
                spec, inner[0], plan, prefix="lo1_", donor_family="composed_lo")
            if built is None:
                continue
            g, kn = built
            g.meta["compose_depth"] = 2
            kn["compose_depth"] = 2
            _emit((g, kn))

    yield from box


def structural_mutants(
    parent: Any, spec: DesignSpec, *, max_n: int = 4,
) -> list[tuple[Any, dict[str, Any]]]:
    """Topology mutations. bw/k_phi/ref stay in the evo continuous half."""
    from rfnn.io.flow_graph import FlowGraph as FG

    if hasattr(parent, "graph_dict"):
        gd = parent.graph_dict
        knobs = dict(getattr(parent, "key_knobs", None) or {})
        try:
            graph = FG.from_dict(gd)
        except Exception:
            return []
    else:
        graph = parent
        knobs = dict(getattr(graph, "meta", None) or {})
    compose_op = str(knobs.get("compose_op") or graph.meta.get("compose_op") or "")
    if compose_op not in ("composed_lo", "composed_ref", "composed_inloop_mult"):
        return []
    f_out = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    try:
        f_lo = float(graph.meta.get("f_lo_hz") or knobs.get("lo_hz") or 0.0)
        f_if = float(graph.meta.get("f_if_hz") or knobs.get("if_hz") or 0.0)
        sideband = str(graph.meta.get("sideband") or knobs.get("sideband") or "+")
        n_if = int(graph.meta.get("n_div") or knobs.get("n_div") or 1)
        m_ref = int(graph.meta.get("m_ref") or knobs.get("m_ref") or 1)
    except (TypeError, ValueError):
        return []
    if f_lo <= 0 or f_if <= 0:
        return []
    _lib, mixers, pfds = _compose_mixers_pfds(f_out)
    out: list[tuple[Any, dict[str, Any]]] = []

    def _pfd_for(f_pfd: float):
        return next((p for p in pfds if float(p.f_pfd_max_hz) >= f_pfd), None)

    flipped = "-" if sideband == "+" else "+"
    new_lo = f_out - f_if if flipped == "+" else f_out + f_if
    mixer = next(
        (mx for mx in mixers
         if float(mx.lo_min_hz) <= new_lo <= float(mx.lo_max_hz)
         and float(mx.if_min_hz) <= f_if <= float(mx.if_max_hz)),
        None,
    )
    if mixer is not None and new_lo > 0:
        plan = OffsetPlan(
            sideband=flipped, n_if=n_if, m_ref=m_ref,
            f_pfd_hz=float(m_ref) * f_xo, f_if_hz=f_if, f_lo_hz=new_lo,
            mixer=mixer, pfd=_pfd_for(float(m_ref) * f_xo),
            on_comb_grid=abs(round(new_lo / f_xo) * f_xo - new_lo) <= 0.5,
        )
        lo_spec = _sub_design_spec(spec, new_lo)
        hit = _first_matching_donor(lo_spec, new_lo)
        if hit is not None:
            built = compose_as_lo(spec, hit[0], plan, donor_family=hit[2])
            if built is not None:
                g, kn = built
                kn["evolve_op"] = f"struct:sideband{flipped}"
                out.append((g, kn))

    if compose_op == "composed_lo" and len(out) < max_n:
        parent_fam = str(graph.meta.get("donor_family") or knobs.get("donor_family") or "")
        mixer = next(
            (mx for mx in mixers
             if str(mx.part_number) == str(knobs.get("mixer_part") or "")
             or (float(mx.lo_min_hz) <= f_lo <= float(mx.lo_max_hz)
                 and float(mx.if_min_hz) <= f_if <= float(mx.if_max_hz))),
            None,
        )
        if mixer is not None:
            plan = OffsetPlan(
                sideband=sideband, n_if=n_if, m_ref=m_ref,
                f_pfd_hz=float(m_ref) * f_xo, f_if_hz=f_if, f_lo_hz=f_lo,
                mixer=mixer, pfd=_pfd_for(float(m_ref) * f_xo),
                on_comb_grid=True,
            )
            hit = _donor_for_freq(spec, f_lo)
            if hit is not None and hit[2] != parent_fam:
                built = compose_as_lo(spec, hit[0], plan, donor_family=hit[2])
                if built is not None:
                    g, kn = built
                    kn["evolve_op"] = f"struct:donor:{hit[2]}"
                    out.append((g, kn))

    if compose_op == "composed_lo" and len(out) < max_n:
        for m_fb in (2, 3):
            f_if_m = f_xo / float(m_fb)
            f_lo_m = f_out - f_if_m
            mixer = next(
                (mx for mx in mixers
                 if float(mx.lo_min_hz) <= f_lo_m <= float(mx.lo_max_hz)
                 and float(mx.if_min_hz) <= f_if_m <= float(mx.if_max_hz)),
                None,
            )
            if mixer is None:
                continue
            plan = OffsetPlan(
                sideband="+", n_if=1, m_ref=1,
                f_pfd_hz=f_xo, f_if_hz=f_if_m, f_lo_hz=f_lo_m,
                mixer=mixer, pfd=_pfd_for(f_xo),
                on_comb_grid=True, inloop_mult=m_fb,
            )
            lo_spec = _sub_design_spec(spec, f_lo_m)
            hit = _first_matching_donor(lo_spec, f_lo_m)
            if hit is None:
                continue
            built = compose_inloop_mult(spec, hit[0], plan, donor_family=hit[2])
            if built is None:
                continue
            g, kn = built
            kn["evolve_op"] = f"struct:inloop_mult:{m_fb}"
            out.append((g, kn))
            break
    return out[:max_n]


def _stage_hybrid_composed_graphs(
    spec: DesignSpec,
    *,
    k: int = 8,
) -> list[tuple[Any, dict[str, Any]]]:
    """Cross-family composition engine: breed new architectures from the
    existing family injectors instead of hand-writing every hybrid.

    Composition operators, all scored on the same footing (no
    privileges -- physics decides):

    * **composed_lo / composed_ref / composed_inloop_mult** -- see
      :mod:`rfnn.search.compose` (as_lo on every leaf family, as_ref,
      ``mix:lo-``, ``mix:lo|mult:M``, recursive 2–3 motif cascade).
    * **composed_post_mult** -- a donor family realised at
      ``f_target / M`` followed by a real x``M`` multiplier chain
      (+20 log10 M on the donor's noise and spurs, honestly modelled).
    """
    from rfnn.components import load_library
    from rfnn.components.schema import MultiplierSpec
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

    f_target = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if f_target <= 0 or f_xo <= 0:
        return []

    lib = load_library()
    # Reserve post-mult slots at the production k=14 call site so the
    # expanded as_lo / as_ref / cascade budget cannot starve op 2.
    post_reserve = 4 if int(k) >= 12 else 0
    offset_k = max(int(k) - post_reserve, 1)
    out: list[tuple[Any, dict[str, Any]]] = list(
        composed_offset_graphs(spec, k=offset_k, max_depth=2)
    )

    # ------------------------------------- op 2: post-multiplied family
    # Donor family realised at f_target / M followed by a real xM
    # multiplier.  +20 log10 M lands on the donor's noise via the DAG
    # multiplier physics and on its spur priors via _post_mult_gain_db.
    active_mults = [
        m for m in lib.of_category("multiplier")
        if isinstance(m, MultiplierSpec)
        and str(m.topology) in ("active", "passive")
    ]
    for m_fac in (2, 3, 4):
        if len(out) >= int(k):
            break
        f_sub = f_target / float(m_fac)
        mult_spec = next(
            (m for m in sorted(
                active_mults,
                key=lambda s: (float(s.additive_pn_floor_dbc_hz),
                               str(s.part_number)))
             if int(m.multiplication_factor) == int(m_fac)
             and m.f_min_hz <= f_sub <= m.f_max_hz),
            None,
        )
        if mult_spec is None:
            continue
        sub_spec = _sub_design_spec(spec, f_sub)
        donors = []
        try:
            for g, kn in _stage_hybrid_comb_dds_offset_injected_graphs(
                    sub_spec, k=1):
                donors.append(("comb_dds_offset", g, kn))
        except Exception:  # noqa: BLE001
            pass
        try:
            for g, kn in _stage_hybrid_xo_comb_direct_injected_graphs(
                    sub_spec, k=1):
                donors.append(("xo_comb_direct", g, kn))
        except Exception:  # noqa: BLE001
            pass
        post_gain_db = 20.0 * math.log10(float(m_fac))
        for donor_family, donor_graph, donor_knobs in donors:
            if len(out) >= int(k):
                break
            # Grid-quantised donors can silently land off the requested
            # sub-band carrier (e.g. a comb-grid mixer loop asked for
            # 7.5185 GHz delivers 7.5 GHz); after xM that misses the
            # user's target.  Verify the donor's *analytical* carrier
            # before composing.
            try:
                from rfnn.search.scoring import _topo_carriers
                d_dict = donor_graph.to_dict()
                d_out, _, _ = _topo_carriers(d_dict)
                sink_id = str(
                    (d_dict.get("meta") or {}).get("output_node_id")
                    or d_dict["nodes"][-1]["id"])
                f_ach = float(d_out.get(sink_id, 0.0))
            except Exception:  # noqa: BLE001
                f_ach = f_sub
            if f_ach <= 0 or abs(m_fac * f_ach - f_target) > 1.0e-3 * f_target:
                continue
            sub_nodes, sub_edges, sub_sink = _prefix_graph_nodes(
                donor_graph, "sub_")
            # Donor spur priors must carry the +20 log10 M penalty.
            for n in sub_nodes:
                if (n.params or {}).get("_part_number") and n.type in (
                        "LoopMotif", "ClosedLoopPLL", "FrequencyMultiplier",
                        "Mixer"):
                    n.params["_post_mult_gain_db"] = post_gain_db
            nodes = [
                *sub_nodes,
                NodeInstance(
                    id="post_mult", type="FrequencyMultiplier",
                    params={
                        "multiplication_factor": float(m_fac),
                        "additive_floor_dbc_hz": float(
                            mult_spec.additive_pn_floor_dbc_hz),
                        "harmonic_suppression_db": float(
                            mult_spec.harmonic_suppression_db
                            if mult_spec.harmonic_suppression_db is not None
                            else 20.0),
                        "output_carrier_dbm": float(
                            mult_spec.output_power_dbm_typ or 0.0),
                        "_carrier_hz": f_target,
                        # Nearest unwanted harmonic sits a full f_sub away.
                        "_comb_line_spacing_hz": f_sub,
                        "_part_number": str(mult_spec.part_number),
                        "_manufacturer": str(mult_spec.manufacturer),
                        "_package": str(mult_spec.package),
                        "_price_usd": mult_spec.price_usd,
                        "_power_mw": float(mult_spec.total_power_mw_typ()),
                        "_fit_quality": "datasheet",
                    },
                    position=(14.0, 0.0),
                ),
                NodeInstance(
                    id="post_bpf", type="RFFilter",
                    params={
                        "filter_type": 1.0, "prototype": 1.0, "order": 5.0,
                        "f_3db_hz": 0.08 * f_target, "il_db": 2.0,
                        "ripple_db": 0.2, "p_sig_in_dbm": -8.0,
                        "_carrier_hz": f_target,
                    },
                    position=(16.0, 0.0),
                ),
                NodeInstance(
                    id="post_amp", type="RFAmplifier",
                    params={
                        "gain_db": 12.0, "nf_db": 4.5, "iip3_dbm": 28.0,
                        "p1db_dbm": 12.0, "p_sig_in_dbm": -8.0,
                    },
                    position=(18.0, 0.0),
                ),
            ]
            edges = [
                *sub_edges,
                Edge(sub_sink, "rf_out", "post_mult", "rf_in"),
                Edge("post_mult", "rf_out", "post_bpf", "rf_in"),
                Edge("post_bpf", "rf_out", "post_amp", "rf_in"),
            ]
            graph = FlowGraph(
                nodes=nodes, edges=edges,
                meta={
                    "source": "m14_stage_hybrid_composed",
                    "template": f"composed_post_mult_x{m_fac}_{donor_family}",
                    "default_carrier_hz": f_target,
                    "output_node_id": "post_amp",
                    "f_xo_hz": f_xo,
                    "f_sub_hz": f_sub,
                    "post_mult_factor": int(m_fac),
                    "offsets": {"f_min": 10.0, "f_max": 1.0e8,
                                "resolution": 256},
                },
            )
            graph = _consolidate_xo_nodes(
            graph, f_xo=f_xo, stamp_reference=True)
            out.append((graph, {
                "family": "composed",
                "compose_op": "composed_post_mult",
                "donor_family": donor_family,
                "post_mult_factor": int(m_fac),
                "post_mult_part": str(mult_spec.part_number),
                "f_sub_hz": f_sub,
            }))
    return out


def _stage_hybrid_discrete_pll_injected_graphs(
    spec: DesignSpec,
    *,
    k: int = 4,
) -> list[tuple[Any, dict[str, Any]]]:
    """Discrete integer-N PLL candidates: real VCO at the *target*
    frequency locked by a real PFD/CP chip (HMC439 / HMC440 / HMC3716
    class) with a real prescaler noise floor.

        XO --> LoopMotif(div:N, real VCO + real PFD) --> amp

    This is the classic discrete high-performance PLL the user expects
    next to single-chip PLLs and mixer loops: the VCO never appears
    free-running, it is always disciplined by a phase detector.
    """
    from rfnn.components import load_library
    from rfnn.components.factory import from_datasheet
    from rfnn.components.schema import PhaseDetectorSpec, VcoSpec
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance
    from rfnn.search.real_cell_ops import ComponentOutOfBandError

    f_target = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if f_target <= 0 or f_xo <= 0:
        return []
    n_div = int(round(f_target / f_xo))
    if n_div < 2 or abs(n_div * f_xo - f_target) / f_target > 0.01:
        return []

    lib = load_library()
    pfds = [
        p for p in lib.of_category("phase_detector")
        if isinstance(p, PhaseDetectorSpec)
        and p.fom_dbc_hz is not None
        and float(p.f_pfd_max_hz) >= f_xo
    ]
    pfds.sort(key=lambda p: (
        float(p.fom_dbc_hz), -float(p.f_pfd_max_hz), str(p.part_number),
    ))
    vcos = [
        v for v in lib.of_category("vco")
        if isinstance(v, VcoSpec)
        and v.f_tune_min_hz <= f_target <= v.f_tune_max_hz
    ]
    vcos.sort(key=lambda v: (
        _pn_table_score(v.phase_noise),
        float(v.total_power_mw_typ()),
        str(v.part_number),
    ))
    if not pfds or not vcos:
        return []

    div_floor, div_part = -150.0, None
    for d in lib.of_category("divider"):
        try:
            if float(d.f_in_max_hz) < f_target:
                continue
            fl = float(d.additive_pn_floor_dbc_hz)
        except (TypeError, ValueError, AttributeError):
            continue
        if div_part is None or fl < div_floor:
            div_floor, div_part = fl, str(d.part_number)

    out: list[tuple[Any, dict[str, Any]]] = []
    for vco_spec in vcos:
        if len(out) >= int(k):
            break
        try:
            cn = from_datasheet(vco_spec, target_hz=f_target, batch=1, library=lib)
        except ComponentOutOfBandError:
            continue
        node = cn.node
        for pfd in pfds[: max(1, int(k) // max(len(vcos), 1))]:
            if len(out) >= int(k):
                break
            parts = [str(vco_spec.part_number), str(pfd.part_number)]
            if div_part:
                parts.append(div_part)
            prices = [
                float(p) for p in (vco_spec.price_usd, pfd.price_usd)
                if p is not None
            ]
            cp_ua = 100.0
            try:
                if pfd.cp_current_max_ua and pfd.cp_current_max_ua > 0:
                    lo_ua = max(float(pfd.cp_current_min_ua or 0.0), 1.0)
                    cp_ua = math.sqrt(lo_ua * float(pfd.cp_current_max_ua))
            except (TypeError, ValueError):
                pass
            k_phi = min(max(cp_ua * 1e-6 / (2.0 * math.pi), 1.0e-6), 5.0e-3)
            k_vco = min(max(
                float(node.get_param_value("k_vco_hz_per_v")), 1.0e5), 1.0e9)
            lf_r, lf_c1, lf_c2 = _design_type2_loop_filter(
                k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
                n_eff=float(n_div), f_bw_hz=50.0e3,
            )
            loop_params: dict[str, Any] = {
                "recipe": f"div:{n_div}",
                "vco_carrier_hz": f_target,
                "f_pfd_hz": f_xo,
                "k_phi_a_per_rad": k_phi,
                "k_vco_hz_per_v": k_vco,
                "lf_r_ohm": lf_r,
                "lf_c1_f": lf_c1,
                "lf_c2_f": lf_c2,
                "vco_q": min(max(float(node.get_param_value("q_loaded")), 5.0), 5000.0),
                "vco_nf_db": min(
                    max(float(node.get_param_value("noise_figure_db")), 0.0),
                    25.0,
                ),
                "vco_corner_hz": min(
                    max(float(node.get_param_value("f_corner_hz")), 1.0e3),
                    1.0e7,
                ),
                "pfd_fom_dbc_hz": float(pfd.fom_dbc_hz),
                "div_floor_dbc_hz": float(div_floor),
                "n_div": float(n_div),
                "carrier_hz": f_target,
                "_carrier_hz": f_target,
                "_part_number": "+".join(parts),
                "_part_numbers": parts,
                "_manufacturer": "composite",
                "_package": "macro",
                "_price_usd": (sum(prices) if prices else None),
                "_power_mw": (
                    float(vco_spec.total_power_mw_typ())
                    + float(pfd.total_power_mw_typ())
                ),
                "_fit_quality": cn.fit_quality,
                "_loop_kind": "discrete_pll",
                "_vco_part_number": str(vco_spec.part_number),
                "_pfd_part_number": str(pfd.part_number),
            }
            if pfd.flicker_dbc_hz is not None:
                loop_params["pfd_flicker_dbc_hz"] = float(pfd.flicker_dbc_hz)
            graph = FlowGraph(
                nodes=[
                    NodeInstance(
                        id="xo", type="ReferenceOscillator",
                        params={
                            "floor_dbc_hz": -165.0,
                            "flicker_dbc_hz": -125.0,
                            "f_corner_hz": 100.0,
                            "f_carrier_hz": f_xo,
                            "_carrier_hz": f_xo,
                        },
                        position=(0.0, 0.0),
                    ),
                    NodeInstance(
                        id="core_pll", type="LoopMotif",
                        params=loop_params, position=(4.0, 0.0),
                    ),
                    NodeInstance(
                        id="amp_out", type="RFAmplifier",
                        params={
                            "gain_db": 10.0, "nf_db": 4.0, "iip3_dbm": 28.0,
                            "p1db_dbm": 12.0, "p_sig_in_dbm": -8.0,
                        },
                        position=(7.0, 0.0),
                    ),
                ],
                edges=[
                    Edge("xo", "noise", "core_pll", "ref_in"),
                    Edge("core_pll", "out", "amp_out", "rf_in"),
                ],
                meta={
                    "source": "m14_stage_hybrid_forced_discrete_pll",
                    "template": "discrete_pll",
                    "default_carrier_hz": f_target,
                    "output_node_id": "amp_out",
                    "f_xo_hz": f_xo,
                    "n_div": int(n_div),
                    "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
                },
            )
            knobs = {
                "family": "discrete_pll",
                "n_div": int(n_div),
                "vco_part": str(vco_spec.part_number),
                "pfd_part": str(pfd.part_number),
            }
            if div_part:
                knobs["div_part"] = div_part
            graph = _stamp_graph_reference(graph, f_xo, policy="cheapest")
            out.append((graph, knobs))
    return out


def _stage_hybrid_high_pfd_ref_graphs(
    spec: DesignSpec,
    *,
    k: int = 6,
) -> list[tuple[Any, dict[str, Any]]]:
    """Multiplied-reference HIGH-PFD discrete PLL: sweep f_pfd as an
    *independent design variable* instead of inheriting f_xo.

        XO --> real mult chain (xM) --> BPF --> LoopMotif(div:N/M,
                     f_pfd = M*f_xo, real VCO + GHz-class PFD) --> amp

    Physics: the PFD in-band plateau at the output is
    ``FOM + 10 log10(f_pfd) + 20 log10(N_fb)``.  Multiplying the
    reference by M raises f_pfd by +10 log10 M but cuts the feedback
    ratio N by -20 log10 M -- a net -10 log10 M on the plateau, which
    is why instrument-grade synthesisers run GHz comparison rates on
    HMC439/HMC440/HMC3716-class PFDs.  The cost side is honest: the
    reference chain's own +20 log10 M and its additive floors ride
    into the loop via the DAG (the chain is real comb/MMIC parts), so
    a noisy chain CAN lose to the plain f_xo PLL -- scoring decides.

    Sweeps two variables per emission:
    * ``M``      -- reference multiplication (divisor of N_total, capped
      by the best PFD's f_pfd_max);
    * ``f_bw``   -- loop bandwidth (higher plateaus afford wider loops).
    """
    from rfnn.components import load_library
    from rfnn.components.factory import from_datasheet
    from rfnn.components.schema import PhaseDetectorSpec, VcoSpec
    from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance
    from rfnn.search.real_cell_ops import ComponentOutOfBandError

    f_target = float(spec.f_carrier_hz)
    f_xo = float(getattr(spec, "f_xo_hz", 100.0e6) or 100.0e6)
    if f_target <= 0 or f_xo <= 0:
        return []
    n_total = int(round(f_target / f_xo))
    if n_total < 4 or abs(n_total * f_xo - f_target) / f_target > 0.01:
        return []

    lib = load_library()
    pfds = [
        p for p in lib.of_category("phase_detector")
        if isinstance(p, PhaseDetectorSpec) and p.fom_dbc_hz is not None
    ]
    if not pfds:
        return []
    f_pfd_cap = max(float(p.f_pfd_max_hz) for p in pfds)
    vcos = [
        v for v in lib.of_category("vco")
        if isinstance(v, VcoSpec)
        and v.f_tune_min_hz <= f_target <= v.f_tune_max_hz
    ]
    vcos.sort(key=lambda v: (
        _pn_table_score(v.phase_noise),
        float(v.total_power_mw_typ()),
        str(v.part_number),
    ))
    if not vcos:
        return []
    vco_spec = vcos[0]
    try:
        cn = from_datasheet(vco_spec, target_hz=f_target, batch=1, library=lib)
    except ComponentOutOfBandError:
        return []
    node = cn.node

    div_floor, div_part = -150.0, None
    for d in lib.of_category("divider"):
        try:
            if float(d.f_in_max_hz) < f_target:
                continue
            fl = float(d.additive_pn_floor_dbc_hz)
        except (TypeError, ValueError, AttributeError):
            continue
        if div_part is None or fl < div_floor:
            div_floor, div_part = fl, str(d.part_number)

    # M sweep: divisors of N_total, real-chain-realisable, PFD-rated.
    # Highest f_pfd first (that is the novel region the plain
    # discrete_pll family cannot reach).
    m_opts = sorted(
        {
            m for m in range(2, n_total // 2 + 1)
            if n_total % m == 0
            and m * f_xo <= f_pfd_cap
            and n_total // m >= 2
        },
        reverse=True,
    )[:4]

    out: list[tuple[Any, dict[str, Any]]] = []
    for m_ref in m_opts:
        if len(out) >= int(k):
            break
        f_pfd = float(m_ref) * f_xo
        n_fb = n_total // m_ref
        ref_chain = _design_real_mult_chain(lib, f_xo, m_ref)
        if ref_chain is None:
            continue
        pfd = next(
            (p for p in sorted(
                pfds, key=lambda p: (float(p.fom_dbc_hz),
                                     -float(p.f_pfd_max_hz),
                                     str(p.part_number)))
             if float(p.f_pfd_max_hz) >= f_pfd),
            None,
        )
        if pfd is None:
            continue
        (ref_nodes, ref_edges, ref_sink, ref_price, ref_power,
         ref_parts, _ref_spur) = _emit_mult_chain_nodes(
            ref_chain, id_prefix="ref_", lib=lib)

        cp_ua = 100.0
        try:
            if pfd.cp_current_max_ua and pfd.cp_current_max_ua > 0:
                lo_ua = max(float(pfd.cp_current_min_ua or 0.0), 1.0)
                cp_ua = math.sqrt(lo_ua * float(pfd.cp_current_max_ua))
        except (TypeError, ValueError):
            pass
        k_phi = min(max(cp_ua * 1e-6 / (2.0 * math.pi), 1.0e-6), 5.0e-3)
        k_vco = min(max(
            float(node.get_param_value("k_vco_hz_per_v")), 1.0e5), 1.0e9)

        # Loop-bandwidth sweep: the second independent variable.  The
        # higher plateau bought by f_pfd only pays off if the loop is
        # wide enough to hold the VCO down across the jitter band.
        for f_bw in (50.0e3, 300.0e3, 1.0e6):
            if len(out) >= int(k):
                break
            if f_bw > 0.05 * f_pfd:  # classic stability rule of thumb
                continue
            lf_r, lf_c1, lf_c2 = _design_type2_loop_filter(
                k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
                n_eff=float(n_fb), f_bw_hz=f_bw,
            )
            parts = [
                *[str(st["spec"].part_number) for st in ref_chain],
                str(vco_spec.part_number), str(pfd.part_number),
            ]
            if div_part:
                parts.append(div_part)
            prices = [
                float(p) for p in (ref_price or None, vco_spec.price_usd,
                                   pfd.price_usd)
                if p is not None
            ]
            loop_params: dict[str, Any] = {
                "recipe": f"div:{n_fb}",
                "vco_carrier_hz": f_target,
                "f_pfd_hz": f_pfd,
                "k_phi_a_per_rad": k_phi,
                "k_vco_hz_per_v": k_vco,
                "lf_r_ohm": lf_r,
                "lf_c1_f": lf_c1,
                "lf_c2_f": lf_c2,
                "vco_q": min(max(float(node.get_param_value("q_loaded")), 5.0), 5000.0),
                "vco_nf_db": min(
                    max(float(node.get_param_value("noise_figure_db")), 0.0),
                    25.0,
                ),
                "vco_corner_hz": min(
                    max(float(node.get_param_value("f_corner_hz")), 1.0e3),
                    1.0e7,
                ),
                "pfd_fom_dbc_hz": float(pfd.fom_dbc_hz),
                "div_floor_dbc_hz": float(div_floor),
                "n_div": float(n_fb),
                "carrier_hz": f_target,
                "_carrier_hz": f_target,
                "_part_number": "+".join(
                    [ref_parts, str(vco_spec.part_number),
                     str(pfd.part_number)]),
                "_part_numbers": parts,
                "_manufacturer": "composite",
                "_package": "macro",
                "_price_usd": (sum(prices) if prices else None),
                "_power_mw": (
                    float(ref_power)
                    + float(vco_spec.total_power_mw_typ())
                    + float(pfd.total_power_mw_typ())
                ),
                "_fit_quality": cn.fit_quality,
                "_loop_kind": "high_pfd_ref",
                "_ref_mult_factor": float(m_ref),
                "_vco_part_number": str(vco_spec.part_number),
                "_pfd_part_number": str(pfd.part_number),
            }
            if pfd.flicker_dbc_hz is not None:
                loop_params["pfd_flicker_dbc_hz"] = float(pfd.flicker_dbc_hz)
            graph = FlowGraph(
                nodes=[
                    NodeInstance(
                        id="xo", type="ReferenceOscillator",
                        params={
                            "floor_dbc_hz": -165.0,
                            "flicker_dbc_hz": -125.0,
                            "f_corner_hz": 100.0,
                            "f_carrier_hz": f_xo,
                            "_carrier_hz": f_xo,
                        },
                        position=(0.0, 0.0),
                    ),
                    *ref_nodes,
                    NodeInstance(
                        id="core_pll", type="LoopMotif",
                        params=loop_params, position=(8.0, 0.0),
                    ),
                    NodeInstance(
                        id="amp_out", type="RFAmplifier",
                        params={
                            "gain_db": 10.0, "nf_db": 4.0, "iip3_dbm": 28.0,
                            "p1db_dbm": 12.0, "p_sig_in_dbm": -8.0,
                        },
                        position=(11.0, 0.0),
                    ),
                ],
                edges=[
                    Edge("xo", "noise", ref_nodes[0].id, "rf_in"),
                    *ref_edges,
                    Edge(ref_sink, "rf_out", "core_pll", "ref_in"),
                    Edge("core_pll", "out", "amp_out", "rf_in"),
                ],
                meta={
                    "source": "m14_stage_hybrid_high_pfd_ref",
                    "template": "high_pfd_ref",
                    "default_carrier_hz": f_target,
                    "output_node_id": "amp_out",
                    "f_xo_hz": f_xo,
                    "f_pfd_hz": f_pfd,
                    "ref_mult": int(m_ref),
                    "n_div": int(n_fb),
                    "loop_bw_hz": f_bw,
                    "offsets": {"f_min": 10.0, "f_max": 1.0e8,
                                "resolution": 256},
                },
            )
            knobs = {
                "family": "high_pfd_ref",
                "f_pfd_hz": f_pfd,
                "ref_mult": int(m_ref),
                "n_div": int(n_fb),
                "loop_bw_hz": f_bw,
                "vco_part": str(vco_spec.part_number),
                "pfd_part": str(pfd.part_number),
                "ref_chain": ref_parts,
            }
            if div_part:
                knobs["div_part"] = div_part
            graph = _stamp_graph_reference(graph, f_xo, policy="cheapest")
            out.append((graph, knobs))
    return out


def _evolution_mutants(
    parent: Any,
    spec: DesignSpec,
    *,
    fine: bool = False,
) -> list[tuple[Any, dict[str, Any]]]:
    """Breed graph-level mutants from a scored parent (M14.22).

    This is the mutation half of the evolutionary outer loop: the
    injectors propose architectures once, scoring ranks them, and the
    survivors come back through here with their *continuous* design
    variables perturbed -- so the system hill-climbs on the score
    signal instead of being limited to the injectors' hand-picked
    design points.

    Operators (all act on the output-side LoopMotif, the loop whose
    self-noise dominates the ranking):

    * ``bw:xF``   -- re-design the type-2 loop filter at F x the
      current bandwidth (derived from the filter components via
      f_bw = R * K_phi * K_vco / N, the inverse of the design rule).
      Two generations of x1/3 / x3 moves give an effective log-grid
      walk over ~1 decade in each direction. Coarse mode also tries
      1 MHz outright, which is where a crystal reference and a
      microwave VCO usually cross.
    * ``kphi:xF`` -- scale the charge-pump gain and re-design the
      filter at the *same* bandwidth (changes loop peaking / gearing
      without moving the crossover).
    * ``ways:x2`` -- turn one output loop into a 2-way coherent array,
      or double an existing array. Uncorrelated PFD/VCO/divider noise
      drops 3 dB; the shared reference is left alone. Price and power
      double. Stops at 8 ways.
    * ``refavg:x2`` -- average two independent copies of the current
      reference (equal-weight combine). Floor and flicker both drop
      3 dB; price and power double. Stops at 4 references.
    * ``ref:PART`` -- swap the reference oscillator for a *real* OCXO
      from the library (only parts whose rated frequency matches the
      graph's XO). The swap is offered when 1 kHz is quieter, and the
      part's price and power ride along.
    """
    from rfnn.io.flow_graph import FlowGraph

    gd = parent.graph_dict
    if not isinstance(gd, dict) or not gd.get("nodes"):
        return []
    f_target = float(spec.f_carrier_hz)
    out: list[tuple[Any, dict[str, Any]]] = []

    def _clone() -> Any:
        return FlowGraph.from_dict(gd)

    def _tunable_loops(graph: Any) -> list[Any]:
        """All loops with explicit type-2 filter design (up to two:
        outer offset loop at f_target and inner DDS loop at f_lo).

        Covers both ``LoopMotif`` macros AND ``ClosedLoopPLL`` chip
        macros: the latter carry the same (k_phi, k_vco, N, R/C1/C2)
        parameter set and are exactly the nodes the winning direct-PLL
        and offset-LO architectures are built from -- restricting the
        bw/kphi operators to LoopMotif used to leave every
        ClosedLoopPLL-based parent with zero mutants (evolved_scored=0).
        """
        loops = [
            n for n in graph.nodes
            if n.type in ("LoopMotif", "ClosedLoopPLL")
            and (n.params or {}).get("k_phi_a_per_rad") is not None
            and (n.params or {}).get("lf_r_ohm") is not None
        ]
        loops.sort(key=lambda n: abs(
            float((n.params or {}).get("vco_carrier_hz", 0.0)) - f_target))
        return loops[:2]

    def _loop_by_id(graph: Any, loop_id: str) -> Any | None:
        return next((n for n in graph.nodes if n.id == loop_id), None)

    base_knobs = dict(parent.key_knobs or {})
    base_knobs.pop("source", None)
    base_knobs.pop("topology_signature", None)

    # Structural variants (sideband / in-loop mult / donor).  Continuous
    # knobs below stay the differentiable-search surface; this is the
    # discrete family-algebra half of evolution.
    try:
        for sg, sk in structural_mutants(parent, spec):
            out.append((sg, {**base_knobs, **sk}))
    except Exception:  # noqa: BLE001
        pass

    # ---------------------------------------- bw / k_phi perturbations
    for probe in _tunable_loops(_clone()):
        p0 = probe.params or {}
        loop_id = probe.id
        try:
            k_phi = float(p0["k_phi_a_per_rad"])
            k_vco = float(p0["k_vco_hz_per_v"])
            n_div = max(float(p0.get("n_div", 1.0)), 1.0)
            lf_r = float(p0["lf_r_ohm"])
            # ClosedLoopPLL nodes don't carry f_pfd_hz; derive it from
            # the frequency plan so the bandwidth cap stays physical.
            f_pfd_raw = p0.get("f_pfd_hz")
            if f_pfd_raw is None:
                f_vco = float(p0.get("vco_carrier_hz", 0.0) or 0.0)
                f_pfd_raw = f_vco / n_div if f_vco > 0 else 100.0e6
            f_pfd = float(f_pfd_raw)
        except (KeyError, TypeError, ValueError):
            continue
        if k_phi <= 0:
            continue
        f_bw_cur = lf_r * k_phi * k_vco / n_div
        bw_cap = min(0.05 * f_pfd, 8.0e6)
        bw_factors = (0.55, 0.75, 1.35, 1.8) if fine else (1.0 / 3.0, 3.0)
        bw_targets: list[tuple[str, float]] = []
        for fac in bw_factors:
            f_try = min(max(f_bw_cur * fac, 2.0e3), bw_cap)
            if abs(f_try - f_bw_cur) >= 0.1 * max(f_bw_cur, 1.0):
                bw_targets.append((f"x{fac:g}", f_try))
        if not fine:
            f_cross = min(max(1.0e6, 2.0e3), bw_cap)
            if abs(f_cross - f_bw_cur) >= 0.1 * max(f_bw_cur, 1.0):
                bw_targets.append(("cross1e6", f_cross))
        for tag, f_bw_new in bw_targets:
            g = _clone()
            node = _loop_by_id(g, loop_id)
            if node is None:
                continue
            r, c1, c2 = _design_type2_loop_filter(
                k_phi_a_per_rad=k_phi, k_vco_hz_per_v=k_vco,
                n_eff=n_div, f_bw_hz=f_bw_new, alpha=6.0,
            )
            node.params["lf_r_ohm"] = r
            node.params["lf_c1_f"] = c1
            node.params["lf_c2_f"] = c2
            out.append((g, {
                **base_knobs,
                "evolve_op": f"bw:{loop_id}:{tag}",
                "loop_bw_hz": f_bw_new,
                "loop_id": loop_id,
            }))
        kphi_factors = (0.5, 2.0) if fine else (0.25, 4.0)
        for fac in kphi_factors:
            k_new = min(max(k_phi * fac, 1.0e-6), 5.0e-3)
            if abs(k_new - k_phi) < 0.1 * k_phi:
                continue
            g = _clone()
            node = _loop_by_id(g, loop_id)
            if node is None:
                continue
            r, c1, c2 = _design_type2_loop_filter(
                k_phi_a_per_rad=k_new, k_vco_hz_per_v=k_vco,
                n_eff=n_div, f_bw_hz=max(f_bw_cur, 2.0e3), alpha=6.0,
            )
            node.params["k_phi_a_per_rad"] = k_new
            node.params["lf_r_ohm"] = r
            node.params["lf_c1_f"] = c1
            node.params["lf_c2_f"] = c2
            out.append((g, {
                **base_knobs,
                "evolve_op": f"kphi:{loop_id}:x{fac:g}",
                "loop_id": loop_id,
            }))

    # -------------------------------------------- array-ways doubling
    # A single loop (no ``_array_ways`` yet) is one branch. Doubling it
    # is how a coherent array appears without a hand-written donor.
    g = _clone()
    loops = _tunable_loops(g)
    node = loops[0] if loops else None
    if node is not None:
        p = node.params
        ways = int(float(p.get("_array_ways", 0.0) or 0.0))
        if ways < 2:
            ways = 1
        if ways <= 4:
            delta = 10.0 * math.log10(2.0)

            def _lower(key: str, floor: float) -> None:
                if key in p:
                    p[key] = max(float(p[key]) - delta, floor)

            _lower("pfd_fom_dbc_hz", -240.0)
            _lower("pfd_flicker_dbc_hz", -200.0)
            _lower("mixer_floor_dbc_hz", -200.0)
            _lower("div_floor_dbc_hz", -200.0)
            if "vco_nf_db" in p:
                p["vco_nf_db"] = max(float(p["vco_nf_db"]) - delta, 0.05)
            if isinstance(p.get("_price_usd"), (int, float)):
                p["_price_usd"] = float(p["_price_usd"]) * 2.0 + 60.0
            if isinstance(p.get("_power_mw"), (int, float)):
                p["_power_mw"] = float(p["_power_mw"]) * 2.0
            new_ways = ways * 2
            p["_array_ways"] = new_ways
            # Chip PLLs are looked up by ``_part_number``. Keep that id
            # and record the array on ``_array_ways`` only.
            if node.type == "LoopMotif":
                p["_part_number"] = (
                    f"{p.get('_part_number', 'loop')}+x2_evolved"
                )
            g.meta["coherent_array_ways"] = new_ways
            out.append((g, {
                **base_knobs,
                "evolve_op": "ways:x2",
                "array_ways": new_ways,
            }))

    # ------------------------------------ independent reference average
    g = _clone()
    xos = [n for n in g.nodes if n.type == "ReferenceOscillator"]
    if xos and "floor_dbc_hz" in (xos[0].params or {}):
        ways = int(float((xos[0].params or {}).get("_ref_ways", 1) or 1))
        if ways < 4:
            delta = 10.0 * math.log10(2.0)
            for n in xos:
                rp = n.params
                for key in ("floor_dbc_hz", "flicker_dbc_hz"):
                    if key in rp:
                        rp[key] = max(float(rp[key]) - delta, -210.0)
                if isinstance(rp.get("_price_usd"), (int, float)):
                    rp["_price_usd"] = float(rp["_price_usd"]) * 2.0
                if isinstance(rp.get("_power_mw"), (int, float)):
                    rp["_power_mw"] = float(rp["_power_mw"]) * 2.0
                rp["_ref_ways"] = ways * 2
            g.meta["ref_average_ways"] = ways * 2
            out.append((g, {
                **base_knobs,
                "evolve_op": "refavg:x2",
                "ref_ways": ways * 2,
            }))

    # ------------------------------------ spur-directed BPF sharpening
    has_dds = any(n.get("type") == "DDS" for n in gd.get("nodes", []))
    if has_dds:
        g = _clone()
        if_bpf = next((n for n in g.nodes if n.id == "if_bpf"), None)
        if if_bpf is not None:
            f3 = float((if_bpf.params or {}).get("f_3db_hz", 1.0e6))
            if_bpf.params["f_3db_hz"] = max(f3 * 0.45, 0.15 * f3)
            if_bpf.params["order"] = min(
                float((if_bpf.params or {}).get("order", 5.0)) + 1.0, 9.0)
            for n in g.nodes:
                if n.type == "LoopMotif" and "_dds_spur_dbc" in (n.params or {}):
                    n.params["_dds_spur_dbc"] = float(
                        n.params["_dds_spur_dbc"]) - 4.0
            out.append((g, {
                **base_knobs,
                "evolve_op": "spur:if_bpf_tight",
            }))
    try:
        spur_gap = float(parent.max_spur_dbc) - float(
            spec.max_spur_dbc_target)
    except (TypeError, ValueError, AttributeError):
        spur_gap = float("-inf")
    if math.isfinite(spur_gap) and spur_gap > -3.0:
        g = _clone()
        bpfs = [
            n for n in g.nodes
            if n.type == "RFFilter"
            and float((n.params or {}).get("filter_type", 0.0)) >= 0.5
        ]
        if bpfs:
            tgt = max(bpfs, key=lambda n: float(n.params.get("order", 3.0)))
            order = float(tgt.params.get("order", 3.0))
            if order < 11.0:
                tgt.params["order"] = min(order + 2.0, 11.0)
                tgt.params["il_db"] = float(
                    tgt.params.get("il_db", 1.0)) + 0.7
                out.append((g, {
                    **base_knobs,
                    "evolve_op": f"spur:bpf_order{tgt.params['order']:g}",
                }))

    # ------------------------------------- real-OCXO reference upgrade
    for ref_graph, ref_knobs in _reference_upgrade_mutants(gd, base_knobs):
        out.append((ref_graph, ref_knobs))

    # --------------------------------------- real PLL-chip alternatives
    # Swap each ClosedLoopPLL macro (main loop OR offset-LO loop) for
    # other catalogue PLL chips that cover the same frequency plan.  The
    # score decides whether the alternative's FOM / flicker / integrated
    # VCO actually pays off -- this is how the search explores "use the
    # other synthesizer chip as the LO" without a hand-written template.
    for chip_graph, chip_knobs in _pll_chip_swap_mutants(gd, base_knobs):
        out.append((chip_graph, chip_knobs))

    return out


def _pll_chip_swap_mutants(
    gd: dict[str, Any],
    base_knobs: dict[str, Any],
) -> list[tuple[Any, dict[str, Any]]]:
    """Swap ``ClosedLoopPLL`` nodes for alternative real PLL chips.

    For every ClosedLoopPLL in the parent graph (identified by a real
    ``_part_number``), offer up to two other library PLL chips that can
    realise the same ``f_vco = N x f_ref`` plan.  The replacement node is
    datasheet-fitted at the same carrier, its type-2 loop filter is
    re-designed at the parent's current loop bandwidth, and the graph
    topology / wiring stays untouched -- so the composite score compares
    chips on physics (FOM, flicker, integrated-VCO PN) at an equal
    design point.
    """
    from rfnn.components import load_library
    from rfnn.components.schema import PllChipSpec
    from rfnn.io.flow_graph import FlowGraph
    from rfnn.search.real_cell_ops import (
        ComponentOutOfBandError,
        RealPllChipOp,
    )

    pll_nodes = [
        n for n in gd.get("nodes", [])
        if n.get("type") == "ClosedLoopPLL"
    ]
    if not pll_nodes:
        return []

    lib = load_library()
    chips = [
        p for p in lib.of_category("pll_chip")
        if isinstance(p, PllChipSpec)
    ]
    chips.sort(key=lambda p: (
        float(p.fom_dbc_hz),
        float(p.flicker_dbc_hz if p.flicker_dbc_hz is not None else -110.0),
        str(p.part_number),
    ))

    out: list[tuple[Any, dict[str, Any]]] = []
    for nd in pll_nodes:
        p0 = nd.get("params") or {}
        cur_part = str(p0.get("_part_number", ""))
        try:
            f_vco = float(p0.get("vco_carrier_hz", 0.0) or 0.0)
            n_div = max(float(p0.get("n_div", 0.0) or 0.0), 1.0)
        except (TypeError, ValueError):
            continue
        if f_vco <= 0 or n_div < 1:
            continue
        f_ref = f_vco / n_div
        # Preserve the parent's current loop bandwidth (inverse of the
        # type-2 design rule) so the swap isolates the chip physics.
        try:
            f_bw = (float(p0["lf_r_ohm"]) * float(p0["k_phi_a_per_rad"])
                    * float(p0["k_vco_hz_per_v"]) / n_div)
        except (KeyError, TypeError, ValueError):
            f_bw = None

        emitted = 0
        for alt in chips:
            if emitted >= 2:
                break
            if str(alt.part_number) == cur_part:
                continue
            if not (alt.n_div_min <= int(round(n_div)) <= alt.n_div_max):
                continue
            try:
                op = RealPllChipOp(
                    alt, target_hz=f_vco, batch=1, f_ref_hz=f_ref,
                )
            except (ComponentOutOfBandError, ValueError,
                    KeyError, TypeError):
                continue
            new_node = op.export_node(
                str(nd.get("id", "pll")),
                tuple(nd.get("position") or (0.0, 0.0)),
            )
            if new_node is None:
                continue
            if f_bw is not None and f_bw > 0:
                _retune_pll_chip_loop_filter(
                    new_node, min(max(f_bw, 2.0e3), 8.0e6))
            g = FlowGraph.from_dict(gd)
            tgt = next(
                (n for n in g.nodes if n.id == nd.get("id")), None)
            if tgt is None:
                continue
            tgt.params = dict(new_node.params)
            out.append((g, {
                **base_knobs,
                "evolve_op": f"pllchip:{nd.get('id')}:{alt.part_number}",
                "pll_swap_node": str(nd.get("id")),
                "pll_swap_part": str(alt.part_number),
            }))
            emitted += 1
    return out


def _reference_upgrade_mutants(
    gd: dict[str, Any],
    base_knobs: dict[str, Any],
) -> list[tuple[Any, dict[str, Any]]]:
    """Swap the graph's reference oscillator for real library OCXOs.

    Only parts whose rated output frequency matches the XO node's
    carrier are offered; the part's datasheet phase-noise table is
    condensed to the (floor, flicker, corner) triple the
    ReferenceOscillator node model consumes.  Price / power ride along
    so a Wenzel-class reference has to *earn* its BOM delta in the
    composite score.
    """
    from rfnn.components import load_library
    from rfnn.io.flow_graph import FlowGraph

    lib = load_library()
    try:
        refs = lib.of_category("reference")
    except Exception:  # noqa: BLE001
        refs = []
    if not refs:
        return []

    xo_nodes = [
        n for n in gd.get("nodes", [])
        if n.get("type") == "ReferenceOscillator"
    ]
    if not xo_nodes:
        return []
    f_xo = float(
        (xo_nodes[0].get("params") or {}).get("f_carrier_hz", 0.0) or 0.0)
    if f_xo <= 0:
        return []

    cur = xo_nodes[0].get("params") or {}
    cur_part = str(cur.get("_part_number", ""))
    cur_pn = _ref_model_dbc(
        float(cur.get("floor_dbc_hz", -165.0)),
        float(cur.get("flicker_dbc_hz", cur.get("floor_dbc_hz", -165.0))),
        float(cur.get("f_corner_hz", 100.0)),
        1.0e3,
    )
    out: list[tuple[Any, dict[str, Any]]] = []
    for spec_ref in refs:
        try:
            if abs(float(spec_ref.f_out_hz) - f_xo) > 1.0e-3 * f_xo:
                continue
            if str(spec_ref.part_number) == cur_part:
                continue
            floor, flicker, corner = _fit_ref_pn_triple(spec_ref)
            if _ref_model_dbc(floor, flicker, corner, 1.0e3) >= cur_pn - 0.5:
                continue
        except (TypeError, ValueError, AttributeError):
            continue
        g = FlowGraph.from_dict(gd)
        for n in g.nodes:
            if n.type != "ReferenceOscillator":
                continue
            n.params.update({
                "floor_dbc_hz": floor,
                "flicker_dbc_hz": flicker,
                "f_corner_hz": corner,
                "_part_number": str(spec_ref.part_number),
                "_manufacturer": str(spec_ref.manufacturer),
                "_package": str(spec_ref.package),
                "_price_usd": spec_ref.price_usd,
                "_power_mw": float(spec_ref.total_power_mw_typ()),
                "_fit_quality": "datasheet",
            })
        out.append((g, {
            **base_knobs,
            "evolve_op": f"ref:{spec_ref.part_number}",
            "ref_part": str(spec_ref.part_number),
        }))
    return out


def _stage_hybrid_coherent_array_graphs(
    spec: DesignSpec,
    *,
    k: int = 8,
    donor_pool: list[tuple[Any, dict[str, Any]]] | None = None,
) -> list[tuple[Any, dict[str, Any]]]:
    """K-way *coherent combining* arrays: exploit noise NON-correlation.

    Physics (the user's "利用噪声的非相关性" request): run K identical
    copies of a synthesis loop from ONE shared reference / LO chain and
    sum their outputs in-phase in a Wilkinson combiner tree.  The
    carriers add coherently (voltage x K -> power x K^2 / K ways =
    +10 log10 K per branch input), while each branch's *self* noise --
    PFD/CP charge noise, VCO thermal noise, divider and feedback-mixer
    floors -- is statistically independent between branches and only
    adds as power.  Net: the UNCORRELATED noise terms drop by
    10 log10 K dB relative to the carrier; the CORRELATED terms (shared
    XO reference, shared LO chain, shared DDS -- identical deterministic
    truncation spurs) do NOT improve and are left untouched.  This is
    the classic multi-PLL combining trick (e.g. 4x PLL array -> -6 dB
    in-band PN) used in ultra-low-jitter instrumentation.

    Model realisation: we keep the donor graph (one representative
    branch is what the executor evaluates) and rewrite the output-side
    LoopMotif's *per-branch* noise parameters by -10 log10 K:

    * ``pfd_fom_dbc_hz`` / ``pfd_flicker_dbc_hz``  (PFD/CP self noise)
    * ``mixer_floor_dbc_hz`` / ``div_floor_dbc_hz`` (feedback path floors)
    * ``vco_nf_db``  (Leeson VCO PSD scales linearly with NF)

    The reference input spectrum (``ref_in``) and the LO port
    (``aux_in_1``) are deliberately NOT scaled -- they are common-mode
    across branches.  BOM price / power of the loop macro are multiplied
    by K and a passive combiner (insertion ~0.5 dB, negligible additive
    PN) plus a K-way splitter for the shared LO are added, so the cost
    axes stay honest.  Spur estimates are unchanged (deterministic spurs
    are correlated and combine coherently -- no free spur reduction).
    """
    from rfnn.io.flow_graph import FlowGraph

    f_target = float(spec.f_carrier_hz)
    if f_target <= 0:
        return []

    # Donor families worth arraying: every injected family whose output
    # stage is a LoopMotif at the target (self-noise-dominated designs
    # benefit the most; XO-comb-direct has no output loop so is skipped).
    # Ordered best-donor-first so the strongest architectures are arrayed
    # even under a tight emission budget ``k``.
    donors: list[tuple[str, Any, dict[str, Any]]] = []
    # Score-based donor selection -- the "pass the winner forward" link
    # between composition operators.  When the caller hands over the
    # already-generated composed candidates, rank the composed_lo
    # variants by *evaluated jitter* and array the best two, instead of
    # blindly replicating whichever plan happened to be emitted first
    # (observed failure: arrays kept cloning the f_pfd=100 MHz baseline
    # after the GHz-comparison-rate variants had overtaken it).
    if donor_pool:
        from rfnn.server.evaluate import evaluate_flow_graph
        pool_scored: list[tuple[float, Any, dict[str, Any]]] = []
        for g, kn in donor_pool:
            if kn.get("compose_op") != "composed_lo":
                continue
            try:
                mt = evaluate_flow_graph(
                    g.to_dict(), resolution=96)["metrics"]
                jit = float(mt.get("jitter_seconds") or 1.0)
            except Exception:  # noqa: BLE001
                continue
            if not (jit > 0 and math.isfinite(jit)):
                continue
            pool_scored.append((jit, g, kn))
        pool_scored.sort(key=lambda t: t[0])
        for _jit, g, kn in pool_scored[:2]:
            donors.append(("composed_lo", g, kn))
    if not donors:
        try:
            for g, kn in _stage_hybrid_composed_graphs(spec, k=2):
                if kn.get("compose_op") == "composed_lo":
                    donors.append(("composed_lo", g, kn))
                    break
        except Exception:  # noqa: BLE001
            pass
    try:
        for g, kn in _stage_hybrid_closed_loop_mixer_injected_graphs(
                spec, k=32):
            if kn.get("heterodyne") == "closed_loop_mixer_xo_comb_lo":
                donors.append(("closed_loop_mixer_xo_comb_lo", g, kn))
                break
    except Exception:  # noqa: BLE001
        pass
    try:
        for g, kn in _stage_hybrid_comb_dds_offset_injected_graphs(spec, k=1):
            donors.append(("comb_dds_offset", g, kn))
    except Exception:  # noqa: BLE001
        pass
    try:
        for g, kn in _stage_hybrid_discrete_pll_injected_graphs(spec, k=1):
            donors.append(("discrete_pll", g, kn))
    except Exception:  # noqa: BLE001
        pass
    if not donors:
        return []

    out: list[tuple[Any, dict[str, Any]]] = []
    for donor_family, donor_graph, donor_knobs in donors:
        for ways in (2, 4):
            if len(out) >= int(k):
                return out
            g = FlowGraph.from_dict(donor_graph.to_dict())
            gain_db = 10.0 * math.log10(float(ways))
            # The *output* loop is the one replicated per branch: pick
            # the LoopMotif whose VCO runs at the target carrier.  Any
            # LO-side loops (prefixed donor graphs, discrete-PLL LOs)
            # are shared hardware -> correlated -> untouched.
            target_loop = None
            for n in g.nodes:
                if n.type not in ("LoopMotif", "ClosedLoopPLL"):
                    continue
                f_vco = float((n.params or {}).get("vco_carrier_hz", 0.0))
                if abs(f_vco - f_target) <= 0.02 * f_target:
                    target_loop = n
                    break
            if target_loop is None:
                break
            p = target_loop.params

            def _lower(key: str, floor: float) -> None:
                if key in p:
                    p[key] = max(float(p[key]) - gain_db, floor)

            _lower("pfd_fom_dbc_hz", -240.0)
            _lower("pfd_flicker_dbc_hz", -200.0)
            _lower("mixer_floor_dbc_hz", -200.0)
            _lower("div_floor_dbc_hz", -200.0)
            if "vco_nf_db" in p:
                p["vco_nf_db"] = max(float(p["vco_nf_db"]) - gain_db, 0.05)

            # Honest BOM: K copies of the loop hardware + passive
            # splitter/combiner tier (Wilkinson boards, ~zero power).
            if isinstance(p.get("_price_usd"), (int, float)):
                p["_price_usd"] = float(p["_price_usd"]) * ways + 60.0
            if isinstance(p.get("_power_mw"), (int, float)):
                p["_power_mw"] = float(p["_power_mw"]) * ways
            p["_array_ways"] = int(ways)
            p["_part_number"] = (
                f"{p.get('_part_number', 'loop')}+x{ways}_coherent_array"
            )
            parts = p.get("_part_numbers")
            if isinstance(parts, list):
                p["_part_numbers"] = [
                    *parts, f"wilkinson_combiner_x{ways}",
                ]

            meta = dict(g.meta or {})
            meta["coherent_array_ways"] = int(ways)
            meta["source"] = "m14_stage_hybrid_coherent_array"
            g = FlowGraph(nodes=g.nodes, edges=g.edges, meta=meta)

            knobs = {
                **donor_knobs,
                "family": "coherent_array",
                "donor_family": donor_family,
                "array_ways": int(ways),
            }
            out.append((g, knobs))
    return out


# ----------------------------------------------------------------- result


@dataclass
class ArchitectureSearchResult:
    """Output of :func:`run_architecture_search`."""

    spec:          DesignSpec
    top:           list[CandidateScore]            # length <= spec.top_k
    pareto:        list[CandidateScore]            # full Pareto front
    all_evaluated: list[CandidateScore]            # every scored candidate
    elapsed_s:     float
    mode:          str = "templated"
    n_skipped:     int = 0
    skip_reasons:  list[str] = field(default_factory=list)
    mode_logs:     dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec":          self.spec.to_dict(),
            "mode":          str(self.mode),
            "elapsed_s":     float(self.elapsed_s),
            "n_evaluated":   len(self.all_evaluated),
            "n_pareto":      len(self.pareto),
            "n_skipped":     int(self.n_skipped),
            "skip_reasons":  list(self.skip_reasons),
            "top":           [c.to_dict() for c in self.top],
            "pareto":        [c.to_dict() for c in self.pareto],
            "mode_logs":     dict(self.mode_logs),
        }


# ----------------------------------------------------------------- main


def run_architecture_search(
    spec: DesignSpec,
    *,
    resolution: int = 256,
    mode: str = "templated",
    n_steps: int = 200,
    seed: int | None = 42,
    use_real_parts: bool = False,
    catalog_only: bool = False,
    open_dag_n_seeds: int | None = None,
    open_dag_n_samples_per_seed: int | None = None,
    stage_hybrid_n_seeds: int | None = None,
    stage_hybrid_n_samples_per_seed: int | None = None,
    search_budget: str = "normal",
    diversity: str = "archetype",
    enable_deterministic_injections: bool = True,
    enable_evolution: bool = True,
    fast_cache: bool | None = None,
    force_refresh: bool = False,
    neighbor_borrow: bool = True,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> ArchitectureSearchResult:
    """Spec -> top-K Pareto candidate FlowGraphs.

    Parameters
    ----------
    spec:
        Target jitter / spur / carrier and per-objective weights.
    resolution:
        Offset-grid points for the inner evaluator (256 is plenty for
        ranking; the GUI re-evaluates at 1024 once the user picks one).
    mode:
        ``"templated"`` (M11), ``"macro_gumbel"`` / ``"cell_gumbel"``
        (M12), or ``"auto"`` (run all and merge Pareto fronts).
    n_steps:
        Bilevel-train step count for the M12 modes; ignored for
        ``"templated"``. Default 200 (~5-10 s).
    seed:
        Optional seed for the Gumbel sampler in M12 modes.
    fast_cache:
        M1 fast cache (stage_hybrid only): reuse cached supernet exports
        and deterministic injection graphs when the full cache key
        (spec + budget + seed + component-library fingerprint +
        construction-code fingerprint) matches.  Hard evaluation and
        evolution always run live.  ``None`` (default) follows the
        ``RFNN_FAST_CACHE`` env var (on unless set to "0").
    force_refresh:
        Ignore existing cache entries and rebuild + re-store them.
    neighbor_borrow:
        M2 near-neighbour hot-start: on an exact-key miss, borrow the
        complete donor set from the nearest library frequency inside
        the carrier tolerance, score it live and gate on carrier
        closure (fall back to full search when the gate fails).  Set
        False when building the library so every grid point
        materialises its own entries.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {VALID_MODES}")
    budget = str(search_budget or "normal").strip().lower()
    if budget not in ("quick", "normal", "thorough"):
        raise ValueError("search_budget must be one of: quick, normal, thorough")

    t0 = time.perf_counter()

    # M14.10: a no-op default progress sink so internal call sites can
    # always invoke ``on_progress({"phase": ...})`` without guarding on
    # ``if on_progress is not None``.
    def _emit(ev: dict[str, Any]) -> None:
        if on_progress is not None:
            try:
                on_progress(ev)
            except Exception:  # noqa: BLE001
                # Never let progress reporting tear down the search.
                pass

    _emit({"phase": "search_started", "mode": mode,
           "f_target_hz": float(spec.f_carrier_hz),
           "n_steps": int(n_steps),
           "search_budget": budget})

    if mode == "templated":
        scored, skipped, skip_reasons = _run_templated(spec, resolution=resolution)
        mode_logs: dict[str, Any] = {}
    elif mode == "macro_gumbel":
        scored, mode_logs = _run_macro_gumbel(spec, resolution=resolution,
                                              n_steps=n_steps, seed=seed)
        skipped, skip_reasons = 0, []
    elif mode == "cell_gumbel":
        scored, mode_logs = _run_cell_gumbel(spec, resolution=resolution,
                                             n_steps=n_steps, seed=seed)
        skipped, skip_reasons = 0, []
    elif mode == "open_dag":
        od_kw: dict[str, Any] = {}
        if open_dag_n_seeds is not None:
            od_kw["n_seeds"] = int(open_dag_n_seeds)
        if open_dag_n_samples_per_seed is not None:
            od_kw["n_samples_per_seed"] = int(open_dag_n_samples_per_seed)
        scored, mode_logs = _run_open_dag(
            spec, resolution=resolution, n_steps=n_steps, seed=seed,
            use_real_parts=use_real_parts, catalog_only=catalog_only,
            on_progress=_emit,
            **od_kw,
        )
        skipped, skip_reasons = 0, []
    elif mode == "stage_hybrid":
        # Explicit knob overrides win over the coarse search_budget tier;
        # the m15 budget-calibration path uses them to align actual hard
        # evaluation consumption with the research budget tiers.
        sh_kw = _stage_hybrid_budget_kwargs(budget)
        if stage_hybrid_n_seeds is not None:
            sh_kw["n_seeds"] = int(stage_hybrid_n_seeds)
        if stage_hybrid_n_samples_per_seed is not None:
            sh_kw["n_samples_per_seed"] = int(stage_hybrid_n_samples_per_seed)
        scored, mode_logs = _run_stage_hybrid(
            spec, resolution=resolution, n_steps=n_steps, seed=seed,
            use_real_parts=use_real_parts, on_progress=_emit,
            enable_deterministic_injections=enable_deterministic_injections,
            enable_evolution=enable_evolution,
            fast_cache=fast_cache, force_refresh=force_refresh,
            neighbor_borrow=neighbor_borrow,
            **sh_kw,
        )
        skipped, skip_reasons = 0, []
    else:  # auto
        scored, mode_logs, skipped, skip_reasons = _run_auto(
            spec, resolution=resolution, n_steps=n_steps, seed=seed,
            use_real_parts=use_real_parts, on_progress=_emit,
            search_budget=budget,
            fast_cache=fast_cache, force_refresh=force_refresh,
            neighbor_borrow=neighbor_borrow,
        )

    _emit({"phase": "scoring_complete", "n_evaluated": len(scored)})

    pareto = filter_pareto(scored)
    pareto.sort(key=lambda s: s.composite_score)

    # M14.13-fix: drop candidates whose actual carrier is way past the
    # user's tolerance band before we slice into top-K.  Until this fix
    # the top-5 for a 2.4 GHz / ±5 % tolerance request commonly held
    # candidates landing at 1.5-2.05 GHz (14-37 % off!) — the
    # composite-score weighting of carrier_mismatch is large but not
    # large enough to push them out by itself, so they hogged the top
    # spots while no candidate that actually hit the target ever made
    # it through.  We allow a 1.5x slack on tolerance so candidates
    # that *almost* meet the spec still surface (the user can see how
    # close the search came), but candidates in "totally different
    # band" territory get filtered.  If the filter would empty the
    # entire pool we keep everything (so the user sees *something*
    # plus a warning in mode_logs).
    # M14.14: in *range mode* the user's tolerance must enclose the band,
    # otherwise candidates that legitimately cover the requested range
    # (carrier ≈ band centre but off by half-bandwidth) get filtered.
    eff_tol = float(spec.effective_tolerance())
    tol = eff_tol if eff_tol > 0 else 0.05
    drop_threshold = tol * 1.5
    target_hz = float(spec.f_carrier_hz)

    def _carrier_off_frac(c) -> float:
        # M14.14-fix Bug G1: previously this short-circuited on
        # ``not getattr(c, "f_carrier_actual", 0)`` -- which evaluated to
        # True for BOTH "missing attribute" AND "value is exactly 0.0",
        # silently classifying degenerate-carrier candidates (e.g. a
        # mixer with both inputs wired to the same source produces
        # |f - f| = 0) as "perfect match" and promoting them into the
        # in-band Pareto pool.  We now strictly distinguish the two:
        # missing attribute -> 0 (no metric to compare); zero or
        # negative carrier -> 1.0 (100 % miss so the candidate is
        # filtered out of the top-K just like any other out-of-band
        # design).
        if not target_hz:
            return 0.0
        f_act = getattr(c, "f_carrier_actual", None)
        if f_act is None:
            return 0.0
        f_act = float(f_act)
        if f_act <= 0:
            return 1.0
        return abs(f_act - target_hz) / target_hz

    in_band_pareto = [c for c in pareto if _carrier_off_frac(c) <= drop_threshold]
    in_band_pool   = [c for c in scored if _carrier_off_frac(c) <= drop_threshold]
    n_dropped_carrier = len(pareto) - len(in_band_pareto)
    n_archetypes_pool = 0
    if in_band_pool:
        # M14.13-fix-redux3: feed the diverse top-K filter from a
        # **per-archetype best representative** pool drawn from ALL
        # in-band candidates -- not just the strict Pareto front.
        #
        # Why this matters for the multi-equivalent-architecture case:
        # for a 2.4 GHz target the bilevel search legitimately finds
        # *several* N=24 forms (``mult_24`` direct multiplier,
        # ``loop_div_24`` integer-N PLL, ``loop_mult_1_div_24``,
        # ``loop_mix_lo|div_N`` translation loop, ...).  All of them
        # land at fc = 2.4 GHz, but the direct multiplier
        # (``mult_24``) wins on jitter (8 fs vs 30+ fs) and cost (1
        # node vs 1 macro), so it Pareto-*dominates* every PLL-form
        # equivalent.  The user, however, asked for diverse
        # architectures: showing only ``mult_24`` defeats the point.
        # By picking the best-composite candidate per
        # :func:`topology_signature` from the in-band pool, equivalent
        # archetypes survive the dominance collapse and reach
        # ``pick_diverse_topk`` so the user sees one representative of
        # each.  ``pareto`` itself (returned to the caller) is left
        # untouched so legacy consumers still see the strict front.
        by_sig: dict[str, CandidateScore] = {}
        for s in in_band_pool:
            sig = topology_signature(s.graph_dict)
            cur = by_sig.get(sig)
            if cur is None or s.composite_score < cur.composite_score:
                by_sig[sig] = s
        pareto_for_top = sorted(by_sig.values(), key=lambda x: x.composite_score)
        n_archetypes_pool = len(pareto_for_top)
        fallback_used = False
    else:
        # M14.13-fix-redux: previously we fell back to the FULL Pareto
        # here, which silently re-introduced every off-band candidate
        # the user explicitly said they didn't want.  Now we keep only
        # the SINGLE closest-to-target attempt and tag it as a fallback
        # so the GUI / manifest can flag the entire run as "search
        # failed to land in band".  Showing more than one fallback
        # candidate just creates noise: they're all wrong.
        candidates = scored or pareto
        if candidates:
            closest = min(candidates, key=_carrier_off_frac)
            pareto_for_top = [closest]
        else:
            pareto_for_top = []
        fallback_used = True
    mode_logs = dict(mode_logs)
    mode_logs.setdefault("n_dropped_carrier", n_dropped_carrier)
    mode_logs.setdefault("n_in_band_total", len(in_band_pool))
    mode_logs.setdefault("n_archetypes_in_band", n_archetypes_pool)
    mode_logs.setdefault("carrier_drop_threshold_frac", drop_threshold)
    mode_logs.setdefault("any_in_band", bool(in_band_pool))
    mode_logs.setdefault("fallback_used", fallback_used)
    if fallback_used and pareto_for_top:
        mode_logs.setdefault(
            "fallback_best_mismatch_frac",
            float(_carrier_off_frac(pareto_for_top[0])),
        )

    # Real-part mode is a procurement-facing request, not just "append a
    # few datasheet ops to the abstract pool".  Without this guard the
    # differentiable modes can still surface abstract-dominant graphs
    # because the idealized multiplier / LoopMotif models often dominate
    # on jitter and cost.  ``real_parts_count > 0`` alone is not enough:
    # a candidate with only a real output amplifier is still an abstract
    # frequency synthesizer.  Prefer in-band candidates whose synthesis
    # core itself carries datasheet metadata; if none exist, fall back to
    # any datasheet-backed candidate and record an explicit warning.
    if use_real_parts:
        real_in_band_pool = [
            s for s in in_band_pool
            if int(getattr(s, "real_parts_count", 0)) > 0
        ]
        real_for_top = [
            s for s in pareto_for_top
            if int(getattr(s, "real_parts_count", 0)) > 0
        ]
        real_core_in_band_pool = [
            s for s in in_band_pool
            if _has_real_synthesis_core(s)
        ]
        real_core_for_top = [
            s for s in pareto_for_top
            if _has_real_synthesis_core(s)
        ]
        mode_logs.setdefault("real_part_mode", True)
        mode_logs.setdefault("n_real_in_band_total", len(real_in_band_pool))
        mode_logs.setdefault("n_real_archetypes_for_top", len(real_for_top))
        mode_logs.setdefault("n_real_synthesis_core_in_band_total", len(real_core_in_band_pool))
        mode_logs.setdefault("n_real_synthesis_core_archetypes_for_top", len(real_core_for_top))
        if real_core_for_top:
            pareto_for_top = real_core_for_top
            mode_logs.setdefault("abstract_or_output_only_topk_suppressed", True)
        elif real_for_top:
            pareto_for_top = real_for_top
            mode_logs.setdefault("abstract_only_topk_suppressed", True)
            mode_logs.setdefault(
                "real_part_warning",
                "use_real_parts=True found datasheet-backed candidates, but "
                "none had datasheet metadata on the frequency-synthesis core; "
                "returned candidates may only have real output/support parts.",
            )
        else:
            mode_logs.setdefault(
                "real_part_warning",
                "use_real_parts=True but no in-band candidates with datasheet "
                "metadata reached top-K selection; returned candidates may be "
                "abstract fallbacks.",
            )

    # M14.7: pick a diverse top-K from the Pareto front so the GUI surfaces
    # multiple distinct topology *families* (offset PLL, ÷N PLL, DDS-divider
    # PLL, heterodyne, ...).  ``diversity="archetype"`` buckets candidates
    # by :func:`topology_signature`; ``"family"`` buckets by macro
    # architecture (composed, comb+DDS, coherent array, ...);
    # ``"global"`` falls back to the legacy pure-sort.
    top = pick_diverse_topk(pareto_for_top, spec.top_k, diversity=diversity)
    mode_logs.setdefault("diversity_mode", diversity)
    if diversity == "family":
        mode_logs.setdefault(
            "n_architecture_families_in_top",
            len({architecture_family_key(s) for s in top}),
        )
    if len(top) < spec.top_k:
        # Backfill ONLY from candidates that are within the carrier
        # band.  Out-of-band candidates are intentionally kept out of
        # the top-K (this is the whole point of M14.13-fix Improvement
        # D).  When ``fallback_used`` is True the pool only contains
        # the single closest attempt, so backfill is a no-op and the
        # returned ``top`` is shorter than ``spec.top_k`` -- that
        # short list is itself a signal to the user that the search
        # failed to satisfy the spec.
        leftover_in = [s for s in pareto_for_top if s not in top]
        leftover_in.sort(key=lambda s: s.composite_score)
        top.extend(leftover_in[: spec.top_k - len(top)])

    # In real-part discovery runs, a closed-loop mixer driven by a low-noise
    # VCO is an important architecture family even when it loses narrowly on
    # the scalar score (typically because the heuristic spur prior is a few dB
    # worse than the best single-chip PLL).  Ensure the GUI surfaces one
    # representative when the scorer actually evaluated such candidates.
    # Skipped when ``diversity="family"`` because family bucketing already
    # reserves a slot per macro architecture.
    if use_real_parts and spec.top_k > 0 and diversity != "family":
        def _is_vco_lo_mixer(s: CandidateScore) -> bool:
            return s.key_knobs.get("heterodyne") == "closed_loop_mixer_vco_lo"

        if not any(_is_vco_lo_mixer(s) for s in top):
            vco_mixers = [s for s in pareto_for_top if _is_vco_lo_mixer(s)]
            if not vco_mixers:
                vco_mixers = [
                    s for s in in_band_pool
                    if _is_vco_lo_mixer(s) and _has_real_synthesis_core(s)
                ]
            if vco_mixers:
                representative = min(vco_mixers, key=lambda s: s.composite_score)
                if representative not in top:
                    if len(top) < spec.top_k:
                        top.append(representative)
                    else:
                        worst_idx = max(
                            range(len(top)),
                            key=lambda i: top[i].composite_score,
                        )
                        top[worst_idx] = representative
                    top.sort(key=lambda s: s.composite_score)
                    mode_logs.setdefault("closed_loop_mixer_representative_forced", True)
                    mode_logs.setdefault(
                        "closed_loop_mixer_representative_score",
                        float(representative.composite_score),
                    )

    for s in top:
        s.eval_pn = _attach_pn_curve(s, spec, resolution)
        s.key_knobs = dict(s.key_knobs or {})
        s.key_knobs.setdefault(
            "topology_signature", topology_signature(s.graph_dict),
        )
        s.key_knobs.setdefault(
            "architecture_family", architecture_family_key(s),
        )

    elapsed = time.perf_counter() - t0
    _emit({"phase": "search_complete",
           "elapsed_s": float(elapsed),
           "n_top": len(top), "n_pareto": len(pareto),
           "best_score": float(top[0].composite_score) if top else None})
    return ArchitectureSearchResult(
        spec=spec, top=top, pareto=pareto, all_evaluated=scored,
        elapsed_s=elapsed, mode=mode,
        n_skipped=skipped, skip_reasons=skip_reasons,
        mode_logs=mode_logs,
    )


# ----------------------------------------------------------------- modes


def _run_templated(
    spec: DesignSpec, *, resolution: int,
) -> tuple[list[CandidateScore], int, list[str]]:
    t0 = time.perf_counter()
    candidates = generate_candidates(spec)
    scored: list[CandidateScore] = []
    skipped = 0
    skip_reasons: list[str] = []

    for cand in candidates:
        if time.perf_counter() - t0 > spec.time_budget_s:
            skip_reasons.append(
                f"time-budget exhausted after {len(scored)}/{len(candidates)} "
                f"candidates"
            )
            skipped = len(candidates) - len(scored)
            break
        try:
            scored.append(evaluate_and_score(
                cand, spec, resolution=resolution, keep_pn_curve=False,
            ))
        except Exception as exc:  # noqa: BLE001
            skipped += 1
            skip_reasons.append(f"{cand.name}: {type(exc).__name__}: {exc}")
    return scored, skipped, skip_reasons


def _run_macro_gumbel(
    spec: DesignSpec, *, resolution: int, n_steps: int, seed: int | None,
) -> tuple[list[CandidateScore], dict[str, Any]]:
    """Train the macro super-net and score *every* family's exported graph."""
    from rfnn.search.graph_supernet import MacroSuperNet, bilevel_train

    if seed is not None:
        torch.manual_seed(int(seed))
    net = MacroSuperNet(spec)
    history = bilevel_train(net, n_steps=n_steps, seed=seed)

    scored: list[CandidateScore] = []
    for i, fam in enumerate(net.families):
        graph = net.sims[i].to_flow_graph()
        cand = Candidate(
            family=fam, name=f"macro:{fam}", graph=graph,
            key_knobs={"alpha": float(history.final_alpha[i]),
                       "winner": history.winner == fam},
        )
        try:
            scored.append(evaluate_and_score(
                cand, spec, resolution=resolution, keep_pn_curve=False,
            ))
        except Exception:  # noqa: BLE001
            continue

    logs = {
        "winner":         history.winner,
        "final_alpha":    history.final_alpha,
        "final_loss":     history.losses[-1] if history.losses else None,
        "loss_curve":     history.losses,
        "tau_curve":      history.taus,
        "families":       net.families,
        "n_steps":        int(n_steps),
    }
    return scored, logs


def _run_cell_gumbel(
    spec: DesignSpec, *, resolution: int, n_steps: int, seed: int | None,
) -> tuple[list[CandidateScore], dict[str, Any]]:
    """Train the cell super-net and score the discretised graph."""
    from rfnn.search.cell_supernet import DAGCellSuperNet, train_cell_supernet

    if seed is not None:
        torch.manual_seed(int(seed))
    net = DAGCellSuperNet(spec)
    history = train_cell_supernet(net, n_steps=n_steps, seed=seed)
    graph = net.export_flow_graph()
    cand = Candidate(
        family="cell_gumbel", name="cell:argmax", graph=graph,
        key_knobs=dict(history.final_summary),
    )
    scored: list[CandidateScore] = []
    try:
        scored.append(evaluate_and_score(
            cand, spec, resolution=resolution, keep_pn_curve=False,
        ))
    except Exception as exc:  # noqa: BLE001
        return [], {
            "error": f"{type(exc).__name__}: {exc}",
            "summary": dict(history.final_summary),
        }

    logs = {
        "summary":        dict(history.final_summary),
        "final_loss":     history.final_loss,
        "loss_curve":     history.losses,
        "tau_curve":      history.taus,
        "n_steps":        int(n_steps),
    }
    return scored, logs


def _run_open_dag(
    spec: DesignSpec, *, resolution: int, n_steps: int, seed: int | None,
    n_slots: int = 5, n_seeds: int = 3,
    n_samples_per_seed: int = 6,
    sample_temperatures: tuple[float, ...] = (0.5, 1.0, 1.5),
    enable_second_source: bool = True,
    enable_depth_gumbel:  bool = True,
    use_real_parts: bool = False,
    catalog_only: bool = False,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[CandidateScore], dict[str, Any]]:
    """Train the open-DAG super-net (M13.1 + M13.2 + M13.4 + M13.5) and
    harvest a pool of argmax + sampled discrete configurations per seed
    (M14.7-fix Bug 3).

    Each restart trains its own random super-net.  From every trained
    super-net we export the argmax graph *and* ``n_samples_per_seed``
    categorical samples from the trained α distributions; candidates
    are deduplicated by :func:`topology_signature` before scoring.
    Different seeds tend to land on different topology basins, and the
    within-seed samples surface competitive #2/#3 α choices that the
    argmax-only export would hide.

    M13.4 features (second source + depth Gumbel) are on by default;
    set them to False for ablation experiments.
    """
    from rfnn.search.open_dag_supernet import (
        OpenDAGCellSuperNet,
        train_open_dag_supernet,
    )

    base_seed = int(seed) if seed is not None else 0
    scored: list[CandidateScore] = []
    histories: list[dict[str, Any]] = []
    novelty_set: set[str] = set()
    seen_signatures: set[str] = set()

    def _emit(ev: dict[str, Any]) -> None:
        if on_progress is not None:
            try:
                on_progress(ev)
            except Exception:  # noqa: BLE001
                pass

    _emit({"phase":              "open_dag_started",
           "n_seeds":            int(n_seeds),
           "n_slots":            int(n_slots),
           "n_samples_per_seed": int(n_samples_per_seed),
           "n_steps":            int(n_steps),
           "use_real_parts":     bool(use_real_parts)})

    def _score_graph(
        graph, *, source: str, local_seed: int, novelty: str, extra_knobs=None,
    ) -> None:
        sig = topology_signature(graph.to_dict())
        if sig in seen_signatures:
            return
        seen_signatures.add(sig)
        knobs = {
            "novelty": novelty, "seed": local_seed,
            "source": source, "topology_signature": sig,
        }
        if extra_knobs:
            knobs.update(extra_knobs)
        cand = Candidate(
            family="open_dag",
            name=f"open_dag:seed{local_seed}:{source}:{sig[:48]}",
            graph=graph, key_knobs=knobs,
        )
        try:
            scored.append(evaluate_and_score(
                cand, spec, resolution=resolution, keep_pn_curve=False,
            ))
            _emit({
                "phase":      "scored",
                "seed":       local_seed,
                "source":     source,
                "topology":   sig[:80],
                "n_scored":   len(scored),
                "best_score": min(s.composite_score for s in scored),
                "this_score": scored[-1].composite_score,
            })
        except Exception as exc:  # noqa: BLE001
            histories.append({
                "seed": local_seed, "source": source, "sig": sig,
                "error": f"{type(exc).__name__}: {exc}",
            })

    for k in range(int(n_seeds)):
        local_seed = base_seed + 1000 * k
        torch.manual_seed(local_seed)
        net = OpenDAGCellSuperNet(
            spec, n_slots=n_slots,
            enable_second_source=enable_second_source and not catalog_only,
            enable_depth_gumbel=enable_depth_gumbel,
            use_real_parts=use_real_parts,
            catalog_only=catalog_only,
        )
        _emit({
            "phase":    "training_seed",
            "seed":     local_seed,
            "seed_idx": k + 1,
            "of_seeds": int(n_seeds),
            "n_steps":  int(n_steps),
        })
        history = train_open_dag_supernet(net, n_steps=n_steps, seed=local_seed)
        novelty_set.add(history.novelty)
        _emit({
            "phase":      "trained_seed",
            "seed":       local_seed,
            "seed_idx":   k + 1,
            "of_seeds":   int(n_seeds),
            "novelty":    history.novelty[:80],
            "final_loss": float(history.final_loss),
        })

        try:
            argmax_graph = net.export_flow_graph()
            _score_graph(
                argmax_graph, source="argmax",
                local_seed=local_seed, novelty=history.novelty,
                extra_knobs={
                    "final_loss": history.final_loss,
                    "f_carrier_hz": _safe_float(
                        history.final_summary.get("f_carrier_hz")),
                },
            )
        except Exception as exc:  # noqa: BLE001
            histories.append({
                "seed": local_seed, "novelty": history.novelty,
                "argmax_error": f"{type(exc).__name__}: {exc}",
            })

        sample_gen = torch.Generator()
        sample_gen.manual_seed(local_seed + 7919)
        for s_idx in range(int(n_samples_per_seed)):
            temp = sample_temperatures[s_idx % len(sample_temperatures)]
            try:
                g = net.sample_and_export(
                    generator=sample_gen, temperature=float(temp),
                )
            except Exception as exc:  # noqa: BLE001
                histories.append({
                    "seed": local_seed, "sample_idx": s_idx,
                    "sample_error": f"{type(exc).__name__}: {exc}",
                })
                continue
            _score_graph(
                g, source=f"sample_t{temp:.1f}_n{s_idx}",
                local_seed=local_seed, novelty=history.novelty,
                extra_knobs={"temperature": float(temp)},
            )

        histories.append({
            "seed":        local_seed,
            "novelty":     history.novelty,
            "final_loss":  history.final_loss,
            "summary":     dict(history.final_summary),
        })

    logs = {
        "n_steps":             int(n_steps),
        "n_seeds":             int(n_seeds),
        "n_slots":             int(n_slots),
        "n_samples_per_seed":  int(n_samples_per_seed),
        "sample_temperatures": list(sample_temperatures),
        "second_source":       bool(enable_second_source),
        "depth_gumbel":        bool(enable_depth_gumbel),
        "use_real_parts":      bool(use_real_parts),
        "unique_topos":        sorted(novelty_set),
        "unique_signatures":   len(seen_signatures),
        "scored_graphs":       len(scored),
        "histories":           histories,
    }
    return scored, logs


def _run_stage_hybrid(
    spec: DesignSpec, *, resolution: int, n_steps: int, seed: int | None,
    n_seeds: int = 4,
    n_samples_per_seed: int = 6,
    sample_temperatures: tuple[float, ...] = (0.5, 1.0, 1.5),
    use_real_parts: bool = False,
    enable_deterministic_injections: bool = True,
    enable_evolution: bool = True,
    fast_cache: bool | None = None,
    force_refresh: bool = False,
    neighbor_borrow: bool = True,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[CandidateScore], dict[str, Any]]:
    """Train the 3-stage hybrid super-net (M13.3) and harvest a pool of
    discrete candidates per seed (M14.7-fix Bug 3).

    For every trained super-net we emit:

    * 1 argmax graph (the highest-probability discretisation),
    * ``n_samples_per_seed`` sampled graphs drawn at a mix of
      temperatures so the pool spans low-entropy "near-argmax" variants
      *and* higher-entropy "α-competitive" variants.  This surfaces
      LoopMotif / offset-PLL / DDS-in-feedback recipes that come in #2
      or #3 on the slot's α but lose to the argmax favourite -- exactly
      the candidates the diverse top-K Pareto filter needs to pick a
      varied top-K from.

    The ``n_seeds=4`` default trades ~2x wall time for a ~15x larger
    candidate pool (≈28 scored graphs per run vs 2 before the fix),
    which the :func:`pick_diverse_topk` filter then compresses back to
    the user's ``spec.top_k``.
    """
    from rfnn.search.stage_hybrid import (
        StageHybridSuperNet,
        train_stage_hybrid_supernet,
    )

    base_seed = int(seed) if seed is not None else 0
    scored: list[CandidateScore] = []
    histories: list[dict[str, Any]] = []
    novelty_set: set[str] = set()
    seen_topology_signatures: set[str] = set()

    # M0 phase-timing baseline (fast-inference plan): attribute wall time
    # to train / supernet export / initial injection / evolution
    # construction / hard eval, so cache-vs-retrain optimisations have a
    # measured denominator instead of a guessed one.
    _t_run_start = time.perf_counter()
    _phase_acc: dict[str, float] = {}

    def _acc_phase(key: str, dt: float) -> None:
        _phase_acc[key] = _phase_acc.get(key, 0.0) + float(dt)

    # M1 fast cache (docs/RFNN_FAST_INFERENCE_OPTIMIZATION_PLAN.md 4.1):
    # supernet exports and deterministic injections are pure functions of
    # (spec, budget, seed, library, code) -- cache the *produced graphs*
    # and replay them through the live scoring stack.  Hard evaluation
    # and evolution always run fresh, so results stay bit-identical.
    from rfnn.io.flow_graph import FlowGraph as _FG
    from rfnn.search import run_cache as _rc

    _cache_on = (_rc.cache_enabled() if fast_cache is None
                 else bool(fast_cache))
    _force_refresh = bool(force_refresh)
    # Key on the construction-relevant projection only: scoring-side
    # knobs (jitter/spur targets, weights, top_k, ...) don't change the
    # generated graphs, so tweaking them must still hit the cache.
    _spec_dict = _rc.construction_spec_projection(spec.to_dict())
    _cache_hits: list[str] = []
    _cache_misses: list[str] = []

    def _inject_cached(family: str, k_emit: int, builder):
        """Disk-cached deterministic injector -> list[(FlowGraph, knobs)]."""
        key = None
        if _cache_on:
            try:
                key = _rc.make_key("inject", _spec_dict,
                                   {"family": family, "k": int(k_emit)})
            except Exception:  # noqa: BLE001
                key = None
        if key is not None and not _force_refresh:
            payload = _rc.load("inject", key)
            if payload is not None:
                try:
                    rows = [
                        (_FG.from_dict(r["graph"]),
                         dict(r.get("knobs") or {}))
                        for r in payload.get("rows", [])
                    ]
                    _cache_hits.append(f"inject:{family}")
                    return rows
                except Exception:  # noqa: BLE001
                    pass  # corrupt entry -> rebuild below
        rows = builder()
        _cache_misses.append(f"inject:{family}")
        if key is not None:
            try:
                _rc.store("inject", key, {"rows": [
                    {"graph": g.to_dict(), "knobs": dict(kn)}
                    for g, kn in rows
                ]}, meta={
                    "f_carrier_hz": _spec_dict.get("f_carrier_hz"),
                    "f_xo_hz": _spec_dict.get("f_xo_hz"),
                    "family": family,
                })
            except Exception:  # noqa: BLE001
                pass
        return rows

    def _emit(ev: dict[str, Any]) -> None:
        if on_progress is not None:
            try:
                on_progress(ev)
            except Exception:  # noqa: BLE001
                pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _emit({"phase": "stage_hybrid_started",
           "n_seeds": int(n_seeds),
           "n_samples_per_seed": int(n_samples_per_seed),
           "n_steps": int(n_steps),
           "use_real_parts": bool(use_real_parts),
           "device": str(device)})

    # Buffer candidates and score in parallel (result-preserving):
    # same evaluate_and_score math, thread pool + in-run content cache.
    # Simple isomorphic PLL chains still use the tensor batch path.
    from rfnn.search.parallel_score import (
        score_candidates_parallel,
        score_workers_default,
    )
    _pending_batch: list[tuple[Candidate, dict[str, Any]]] = []
    _score_cache: dict[str, CandidateScore] = {}
    _SCORE_WORKERS = score_workers_default()
    _BATCH_FLUSH = max(8, _SCORE_WORKERS * 2)

    def _flush_score_batch() -> None:
        if not _pending_batch:
            return
        items = list(_pending_batch)
        _pending_batch.clear()
        _t_eval = time.perf_counter()
        rows = score_candidates_parallel(
            items, spec,
            resolution=resolution,
            cache=_score_cache,
            workers=_SCORE_WORKERS,
        )
        _acc_phase("hard_eval_s", time.perf_counter() - _t_eval)
        # Append in buffer order (not completion order) so ranking
        # tie-breaks that fall through to insertion order stay stable.
        for sc, meta, err in rows:
            if sc is None:
                if err:
                    histories.append({
                        "seed": meta.get("local_seed"),
                        "source": meta.get("source"),
                        "sig": meta.get("sig"),
                        "error": err,
                    })
                continue
            scored.append(sc)
            _emit({
                "phase": "scored",
                "seed": meta.get("local_seed"),
                "source": meta.get("source"),
                "topology": str(meta.get("sig", ""))[:80],
                "n_scored": len(scored),
                "best_score": min(s.composite_score for s in scored),
                "this_score": sc.composite_score,
                "parallel_workers": int(_SCORE_WORKERS),
            })

    def _score_graph(
        graph, *, source: str, local_seed: int, novelty: str, extra_knobs=None,
        force: bool = False,
    ) -> None:
        # M14.16 graph legalization: sampled graphs may contain bare
        # PLL-internal nodes (PfdChargePump mid-chain, naked LoopFilter).
        # Repair them into evaluable macros instead of throwing the whole
        # sample away -- this is what lets loop-bearing topologies
        # *emerge* from the sampler rather than only from injection.
        from rfnn.composer.graph_legalize import legalize_flow_graph

        _t_sg = time.perf_counter()
        repairs: list[str] = []
        try:
            graph, repairs = legalize_flow_graph(graph)
        except Exception:  # noqa: BLE001
            repairs = []
        # Deduplicate at the FlowGraph-dict level: topologically identical
        # samples from different temperatures / seeds are collapsed so we
        # don't pay for re-evaluation.  ``force=True`` bypasses the
        # collapse for evolutionary mutants: they intentionally share
        # the parent's topology and differ only in continuous knobs
        # (loop bandwidth, charge-pump gain, reference part), which the
        # signature deliberately ignores.
        sig = topology_signature(graph.to_dict())
        if sig in seen_topology_signatures and not force:
            _acc_phase("score_graph_overhead_s", time.perf_counter() - _t_sg)
            return
        seen_topology_signatures.add(sig)
        knobs = {
            "novelty":      novelty,
            "seed":         local_seed,
            "source":       source,
            "topology_signature": sig,
        }
        if repairs:
            knobs["legalized"] = list(repairs)
        if extra_knobs:
            knobs.update(extra_knobs)
        cand = Candidate(
            family="stage_hybrid",
            name=f"stage_hybrid:seed{local_seed}:{source}:{sig[:48]}",
            graph=graph,
            key_knobs=knobs,
        )
        meta = {
            "local_seed": local_seed,
            "source": source,
            "sig": sig,
        }
        _pending_batch.append((cand, meta))
        _acc_phase("score_graph_overhead_s", time.perf_counter() - _t_sg)
        if len(_pending_batch) >= _BATCH_FLUSH:
            _flush_score_batch()

    def _sn_params(local_seed: int) -> dict[str, Any]:
        """Supernet cache-key params (shared by exact + neighbour path)."""
        return {
            "local_seed": int(local_seed),
            "n_steps": int(n_steps),
            "n_samples_per_seed": int(n_samples_per_seed),
            "temperatures": [float(t) for t in sample_temperatures],
            "use_real_parts": bool(use_real_parts),
            "device": str(device),
        }

    # Mirror of the (d) injection block: family, emit count, source
    # format, rank-knob name.  The neighbour pre-pass replays donor
    # entries with the same source strings so provenance / dedup
    # behave exactly like a live run.
    _inj_families: list[tuple[str, int, str, str]] = [
        ("closed_loop_mixer", 16 if n_samples_per_seed <= 2 else 32,
         "closed_loop_mixer_inject_n{j}", "closed_loop_mixer_inject_rank"),
        ("discrete_pll", 4, "discrete_pll_inject_n{j}",
         "discrete_pll_inject_rank"),
        ("high_pfd_ref", 6, "high_pfd_ref_inject_n{j}",
         "high_pfd_ref_inject_rank"),
        ("xo_comb_direct", 3, "xo_comb_direct_inject_n{j}",
         "xo_comb_inject_rank"),
        ("comb_dds_offset", 6, "comb_dds_offset_inject_n{j}",
         "comb_dds_offset_inject_rank"),
        ("composed", 14, "composed_n{j}", "composed_rank"),
        ("coherent_array", 10, "coherent_array_n{j}", "coherent_array_rank"),
        ("heterodyne", 8 if n_samples_per_seed <= 2 else 16,
         "heterodyne_inject_n{j}", "heterodyne_inject_rank"),
    ]

    def _neighbor_prepass() -> dict[str, Any] | None:
        """M2 near-neighbour hot-start (fast-inference plan 4.2 B1).

        When the exact key misses, borrow the COMPLETE donor set
        (supernet exports for every seed + all 8 injection families)
        from the nearest library frequency whose exact-delivery carrier
        still lies inside the user's tolerance.  Every borrowed graph
        is scored LIVE against the current spec, then a hard gate
        checks that at least one candidate actually lands within
        carrier tolerance -- otherwise we fall back to the full cold
        pipeline.  Quality redline intact: ranking always comes from
        the current hard evaluation, never from donor-time scores.
        """
        if not _cache_on or _force_refresh or not neighbor_borrow:
            return None
        f_q = float(spec.f_carrier_hz)
        if f_q <= 0:
            return None
        try:
            exact = _rc.load("supernet", _rc.make_key(
                "supernet", _spec_dict, _sn_params(base_seed)))
            if exact is not None:
                return None  # exact hot-start will serve this query
            metas = _rc.list_meta("supernet")
        except Exception:  # noqa: BLE001
            return None
        cand_fs = sorted(
            {float(m.get("f_carrier_hz") or 0.0) for m in metas} - {0.0},
            key=lambda f: abs(f - f_q))
        # Borrow the UNION of up to 3 donor pools, not just the nearest
        # one: architecture quality varies sharply with frequency
        # (measured 2026-08-04: the 15.0 GHz point's own best is 2.22
        # while 15.25 GHz reaches 1.54), so the nearest donor can be an
        # intrinsically hard point.  Replays are nearly free; the live
        # hard evaluation picks the winners from the union.
        #
        # M3: every borrowed graph is RETUNED to the query carrier
        # before scoring (retune_graph_inplace, the same architecture-
        # level mechanism range mode uses), so donors need not sit
        # inside the user's carrier tolerance -- a 10% relative window
        # suffices, and even tight-tolerance queries between library
        # grid points get exact-carrier candidates.  Physical
        # feasibility of the retuned graphs is judged live by the
        # datasheet auditor + hard evaluation (plan 4.2 B1 hard
        # feasibility filter).
        _NN_RETUNE_WINDOW = 0.10
        qualifying: list[tuple[float, list, list]] = []
        for f_d in cand_fs:
            if len(qualifying) >= 3:
                break
            if abs(f_d - f_q) <= 1e-3:
                continue
            rel = abs(f_d - f_q) / f_q
            if not (spec.carrier_in_tolerance(f_d)
                    or rel <= _NN_RETUNE_WINDOW):
                continue
            donor_spec = dict(_spec_dict, f_carrier_hz=float(f_d))
            try:
                sn_payloads: list[tuple[int, dict[str, Any]]] = []
                complete = True
                for kk in range(int(n_seeds)):
                    ls = base_seed + 1000 * kk
                    p = _rc.load("supernet", _rc.make_key(
                        "supernet", donor_spec, _sn_params(ls)))
                    if p is None:
                        complete = False
                        break
                    sn_payloads.append((ls, p))
                if not complete:
                    continue
                inj_payloads: list[tuple[str, str, str, dict[str, Any]]] = []
                if use_real_parts and enable_deterministic_injections:
                    for fam, k_emit, src_fmt, rank_key in _inj_families:
                        p = _rc.load("inject", _rc.make_key(
                            "inject", donor_spec,
                            {"family": fam, "k": int(k_emit)}))
                        if p is None:
                            complete = False
                            break
                        inj_payloads.append((fam, src_fmt, rank_key, p))
                    if not complete:
                        continue
            except Exception:  # noqa: BLE001
                continue
            qualifying.append((float(f_d), sn_payloads, inj_payloads))
        if not qualifying:
            return None
        donor_fs = [q[0] for q in qualifying]
        _emit({
            "phase": "neighbor_replay_started",
            "donor_f_carrier_hz": donor_fs[0],
            "donors_ghz": [round(f / 1e9, 4) for f in donor_fs],
            "query_f_carrier_hz": f_q,
            "delta_mhz": (donor_fs[0] - f_q) / 1e6,
        })
        from rfnn.search.scoring import retune_graph_fixed_xo

        f_xo_keep = float(getattr(spec, "f_xo_hz", 0.0) or 0.0)
        if f_xo_keep <= 0:
            f_xo_keep = 100.0e6

        def _replay_donor_graph(gd: dict[str, Any], *, source: str,
                                local_seed: int, novelty: str,
                                extra: dict[str, Any],
                                f_donor: float) -> int:
            """Score a donor graph retuned to the query carrier.

            Off-grid borrow must deliver ``f_q`` while keeping the
            crystal at ``spec.f_xo_hz`` — proportional scaling (the
            old ``retune_graph_inplace`` path) illegally retargets
            the OCXO (e.g. 100→102 MHz) and, combined with a topo
            bug that ignored on-chip ×2, surfaced half-frequency
            VCO-core carriers.  Fixed-XO retune recomputes N / M / D
            instead.  Graphs that cannot be retargeted legally are
            skipped (not scored as-is at the wrong carrier).
            """
            try:
                gd_rt = json.loads(json.dumps(gd))
                ratio = retune_graph_fixed_xo(
                    gd_rt, f_q, keep_xo_hz=f_xo_keep)
                if ratio <= 0.0 or abs(ratio - 1.0) > 0.05:
                    return 0
                extra_rt = dict(extra)
                extra_rt["nn_retuned_from_hz"] = float(f_donor)
                extra_rt["nn_retune_ratio"] = float(ratio)
                _score_graph(
                    _FG.from_dict(gd_rt), source=source + ":rt",
                    local_seed=local_seed, novelty=novelty,
                    extra_knobs=extra_rt, force=True,
                )
                return 1
            except Exception:  # noqa: BLE001
                return 0

        n_replayed = 0
        try:
            for f_d, sn_payloads, inj_payloads in qualifying:
                for ls, p in sn_payloads:
                    nv = str(p.get("novelty", ""))
                    novelty_set.add(nv)
                    for row in p.get("exports", []):
                        n_replayed += _replay_donor_graph(
                            row["graph"],
                            source="nn:" + str(row.get("source", "")),
                            local_seed=ls, novelty=nv,
                            extra=dict(row.get("extra_knobs") or {}),
                            f_donor=f_d,
                        )
                for fam, src_fmt, rank_key, p in inj_payloads:
                    for j, row in enumerate(p.get("rows", [])):
                        extra = {rank_key: j}
                        extra.update(dict(row.get("knobs") or {}))
                        n_replayed += _replay_donor_graph(
                            row["graph"],
                            source="nn:" + src_fmt.format(j=j),
                            local_seed=base_seed, novelty="",
                            extra=extra,
                            f_donor=f_d,
                        )
        except Exception:  # noqa: BLE001
            return None  # broken donor entry -> cold path
        _flush_score_batch()
        # Hard gate: at least one borrowed candidate must actually
        # deliver a carrier inside the user's tolerance under the
        # CURRENT hard evaluation.
        gate_ok = any(
            math.isfinite(float(c.composite_score))
            and spec.carrier_in_tolerance(float(c.f_carrier_actual))
            for c in scored
        )
        info = {
            "donor_f_carrier_hz": donor_fs[0],
            "donors_ghz": [round(f / 1e9, 4) for f in donor_fs],
            "delta_mhz": (donor_fs[0] - f_q) / 1e6,
            "n_replayed": int(n_replayed),
            "gate_passed": bool(gate_ok),
        }
        _emit({"phase": "neighbor_gate", **info})
        if gate_ok:
            for f_d in donor_fs:
                _cache_hits.append(f"neighbor:{f_d:.6g}")
            return info
        # Gate failed: the honest scores stay in the pool (they rank
        # on their real merit); run the full cold pipeline.
        _cache_misses.append(f"neighbor_gate_failed:{donor_fs[0]:.6g}")
        return None

    _neighbor_info = _neighbor_prepass()
    # On a successful neighbour borrow the whole per-seed pipeline
    # (train / export / inject) is skipped; evolution + final ranking
    # below still run live on the borrowed pool.
    _n_seed_iters = 0 if _neighbor_info is not None else int(n_seeds)
    if _neighbor_info is not None:
        histories.append({
            "neighbor_donor_f_carrier_hz":
                _neighbor_info["donor_f_carrier_hz"],
            "n_replayed": _neighbor_info["n_replayed"],
            "n_scored": len(scored),
        })

    for k in range(int(_n_seed_iters)):
        local_seed = base_seed + 1000 * k

        # M1 hot-start (fast-inference plan 4.1 A1): supernet
        # build+train+export is deterministic given (spec, seed, steps,
        # samples, temps, parts, device), so a prior run's exported
        # graphs replay bit-identically through the live scoring stack,
        # skipping the phases M0 measured at 42-84% of wall clock.
        sn_key: str | None = None
        sn_payload: dict[str, Any] | None = None
        if _cache_on:
            try:
                sn_key = _rc.make_key("supernet", _spec_dict,
                                      _sn_params(local_seed))
                if not _force_refresh:
                    sn_payload = _rc.load("supernet", sn_key)
            except Exception:  # noqa: BLE001
                sn_key, sn_payload = None, None

        novelty_str = ""
        final_loss_val = 0.0
        final_summary_val: dict[str, Any] = {}
        sn_hit = False
        if sn_payload is not None:
            try:
                novelty_str = str(sn_payload.get("novelty", ""))
                final_loss_val = float(sn_payload.get("final_loss", 0.0))
                final_summary_val = dict(
                    sn_payload.get("final_summary") or {})
                _replay = [
                    (_FG.from_dict(row["graph"]),
                     str(row.get("source", "")),
                     dict(row.get("extra_knobs") or {}))
                    for row in sn_payload.get("exports", [])
                ]
                sn_hit = True
            except Exception:  # noqa: BLE001
                sn_hit = False

        if sn_hit:
            _cache_hits.append(f"supernet:seed{local_seed}")
            novelty_set.add(novelty_str)
            _emit({
                "phase":     "training_seed_cached",
                "seed":      local_seed,
                "seed_idx":  k + 1,
                "of_seeds":  int(n_seeds),
                "novelty":   novelty_str[:80],
                "n_exports": len(_replay),
            })
            for g, src, kn in _replay:
                _score_graph(
                    g, source=src, local_seed=local_seed,
                    novelty=novelty_str, extra_knobs=kn or None,
                )
        else:
            if _cache_on:
                _cache_misses.append(f"supernet:seed{local_seed}")
            sn_exports: list[dict[str, Any]] = []

            def _record_export(g, source: str, extra_knobs=None) -> None:
                if sn_key is None:
                    return
                try:
                    sn_exports.append({
                        "graph": g.to_dict(), "source": str(source),
                        "extra_knobs": dict(extra_knobs or {}),
                    })
                except Exception:  # noqa: BLE001
                    pass

            torch.manual_seed(local_seed)
            _t_build = time.perf_counter()
            net = StageHybridSuperNet(
                spec, use_real_parts=use_real_parts).to(device)
            _acc_phase("supernet_build_s", time.perf_counter() - _t_build)
            _emit({
                "phase":     "training_seed",
                "seed":      local_seed,
                "seed_idx":  k + 1,
                "of_seeds":  int(n_seeds),
                "n_steps":   int(n_steps),
                "device":    str(device),
            })
            from rfnn.search.physics_consistency import resolve_lambda_phys
            _lam = resolve_lambda_phys(spec, default=0.5)
            _t_train = time.perf_counter()
            history = train_stage_hybrid_supernet(
                net,
                n_steps=n_steps,
                seed=local_seed,
                mu_violation=_lam,
            )
            _acc_phase("train_s", time.perf_counter() - _t_train)
            novelty_str = history.novelty
            final_loss_val = float(history.final_loss)
            final_summary_val = dict(history.final_summary)
            novelty_set.add(novelty_str)
            _emit({
                "phase":      "trained_seed",
                "seed":       local_seed,
                "seed_idx":   k + 1,
                "of_seeds":   int(n_seeds),
                "novelty":    novelty_str[:80],
                "final_loss": final_loss_val,
            })

            # (a) argmax export: the highest-probability discrete config.
            try:
                _t_exp = time.perf_counter()
                argmax_graph = net.export_flow_graph()
                _acc_phase("supernet_export_s",
                           time.perf_counter() - _t_exp)
                _argmax_knobs = {
                    "final_loss": final_loss_val,
                    "f_carrier_hz": _safe_float(
                        final_summary_val.get("f_carrier_hz")),
                }
                _record_export(argmax_graph, "argmax", _argmax_knobs)
                _score_graph(
                    argmax_graph, source="argmax",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=_argmax_knobs,
                )
            except Exception as exc:  # noqa: BLE001
                histories.append({
                    "seed": local_seed, "novelty": novelty_str,
                    "argmax_error": f"{type(exc).__name__}: {exc}",
                })

            # (b) sampled exports: draw ``n_samples_per_seed`` configs
            # from Categorical(softmax(α)) at a mix of temperatures.
            # Each sample's generator is deterministically seeded so
            # the run is reproducible across restarts.
            sample_gen = torch.Generator(device=device)
            sample_gen.manual_seed(local_seed + 7919)
            for s_idx in range(int(n_samples_per_seed)):
                temp = sample_temperatures[s_idx % len(sample_temperatures)]
                try:
                    _t_exp = time.perf_counter()
                    g = net.sample_and_export(
                        generator=sample_gen, temperature=float(temp),
                    )
                    _acc_phase("supernet_export_s",
                               time.perf_counter() - _t_exp)
                except Exception as exc:  # noqa: BLE001
                    histories.append({
                        "seed": local_seed, "sample_idx": s_idx,
                        "sample_error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                _sample_src = f"sample_t{temp:.1f}_n{s_idx}"
                _sample_knobs = {"temperature": float(temp)}
                _record_export(g, _sample_src, _sample_knobs)
                _score_graph(
                    g, source=_sample_src,
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=_sample_knobs,
                )

            # (c) M14.14-fix Bug G4: forced carrier-injection exports.
            # The bilevel optimizer + Gumbel-softmax τ anneal can drag
            # the syn[0] α away from the carrier-matching ops over 200
            # steps (carrier_loss is flat at 0 for the matching ops, so
            # they collect no gradient while every other op gets
            # nudged).  Without this rescue path the argmax + sampled
            # exports for a 100 MHz / 20 GHz target would *only* offer
            # near-target hits via low-probability sampling tail and
            # frequently miss the obvious ``MultOp(N=200)`` /
            # ``LoopMotif div:200`` recipes.
            try:
                inj_k = 12 if use_real_parts else 4
                _t_exp = time.perf_counter()
                inj_graphs = net.export_carrier_injected_topk(k=inj_k)
                _acc_phase("supernet_export_s",
                           time.perf_counter() - _t_exp)
            except Exception as exc:  # noqa: BLE001
                inj_graphs = []
                histories.append({
                    "seed": local_seed,
                    "carrier_inject_error": f"{type(exc).__name__}: {exc}",
                })
            for j, g in enumerate(inj_graphs):
                _ci_src = f"carrier_inject_n{j}"
                _ci_knobs = {"carrier_inject_rank": j}
                _record_export(g, _ci_src, _ci_knobs)
                _score_graph(
                    g, source=_ci_src,
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=_ci_knobs,
                )

            # Persist the seed's exports for hot-start on the next run.
            if sn_key is not None:
                try:
                    _summary_json = json.loads(json.dumps(
                        final_summary_val, default=str))
                except (TypeError, ValueError):
                    _summary_json = {}
                _rc.store("supernet", sn_key, {
                    "novelty": novelty_str,
                    "final_loss": final_loss_val,
                    "final_summary": _summary_json,
                    "exports": sn_exports,
                }, meta={
                    "f_carrier_hz": _spec_dict.get("f_carrier_hz"),
                    "f_xo_hz": _spec_dict.get("f_xo_hz"),
                    "local_seed": int(local_seed),
                })

        # (d) Deterministic outer-mixer and closed-loop mixer injections.
        # Quick budgets often
        # miss valid two-input heterodyne chains, and random samples that
        # include mixers can contain PLL-internal nodes that the DAG
        # evaluator correctly rejects.  These hand-built graphs are pure
        # macro DAGs.  The closed-loop mixer variants use LoopMotif
        # ``mix:lo|div:N`` so the mixer sits inside the PLL feedback path.
        if use_real_parts and enable_deterministic_injections:
            try:
                # Three LO families (locked-VCO / PLL / PLL+multiplier
                # chain) x small+large IF plans need a bigger emission
                # budget than the original single-family injector.
                _t_inj = time.perf_counter()
                _k_clm = 16 if n_samples_per_seed <= 2 else 32
                closed_graphs = _inject_cached(
                    "closed_loop_mixer", _k_clm,
                    lambda: _stage_hybrid_closed_loop_mixer_injected_graphs(
                        spec, k=_k_clm,
                    ),
                )
                _acc_phase("inject:closed_loop_mixer",
                           time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                closed_graphs = []
                histories.append({
                    "seed": local_seed,
                    "closed_loop_mixer_inject_error": f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(closed_graphs):
                extra = {"closed_loop_mixer_inject_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"closed_loop_mixer_inject_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

            try:
                _t_inj = time.perf_counter()
                dp_graphs = _inject_cached(
                    "discrete_pll", 4,
                    lambda: _stage_hybrid_discrete_pll_injected_graphs(
                        spec, k=4,
                    ),
                )
                _acc_phase("inject:discrete_pll", time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                dp_graphs = []
                histories.append({
                    "seed": local_seed,
                    "discrete_pll_inject_error": f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(dp_graphs):
                extra = {"discrete_pll_inject_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"discrete_pll_inject_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

            try:
                _t_inj = time.perf_counter()
                hp_graphs = _inject_cached(
                    "high_pfd_ref", 6,
                    lambda: _stage_hybrid_high_pfd_ref_graphs(spec, k=6),
                )
                _acc_phase("inject:high_pfd_ref", time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                hp_graphs = []
                histories.append({
                    "seed": local_seed,
                    "high_pfd_ref_inject_error":
                        f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(hp_graphs):
                extra = {"high_pfd_ref_inject_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"high_pfd_ref_inject_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

            try:
                _t_inj = time.perf_counter()
                comb_graphs = _inject_cached(
                    "xo_comb_direct", 3,
                    lambda: _stage_hybrid_xo_comb_direct_injected_graphs(
                        spec, k=3,
                    ),
                )
                _acc_phase("inject:xo_comb_direct", time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                comb_graphs = []
                histories.append({
                    "seed": local_seed,
                    "xo_comb_inject_error": f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(comb_graphs):
                extra = {"xo_comb_inject_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"xo_comb_direct_inject_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

            try:
                _t_inj = time.perf_counter()
                dds_offset_graphs = _inject_cached(
                    "comb_dds_offset", 6,
                    lambda: _stage_hybrid_comb_dds_offset_injected_graphs(
                        spec, k=6,
                    ),
                )
                _acc_phase("inject:comb_dds_offset",
                           time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                dds_offset_graphs = []
                histories.append({
                    "seed": local_seed,
                    "comb_dds_offset_inject_error":
                        f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(dds_offset_graphs):
                extra = {"comb_dds_offset_inject_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"comb_dds_offset_inject_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

            try:
                _t_inj = time.perf_counter()
                composed_graphs = _inject_cached(
                    "composed_algebra_v1", 14,
                    lambda: _stage_hybrid_composed_graphs(spec, k=14),
                )
                _acc_phase("inject:composed", time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                composed_graphs = []
                histories.append({
                    "seed": local_seed,
                    "composed_inject_error": f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(composed_graphs):
                extra = {"composed_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"composed_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

            try:
                _t_inj = time.perf_counter()
                # donor_pool is itself deterministic from the same key
                # ingredients (spec + library + code), so keying by
                # (spec, k) alone is sound.
                array_graphs = _inject_cached(
                    "coherent_array", 10,
                    lambda: _stage_hybrid_coherent_array_graphs(
                        spec, k=10, donor_pool=composed_graphs,
                    ),
                )
                _acc_phase("inject:coherent_array", time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                array_graphs = []
                histories.append({
                    "seed": local_seed,
                    "coherent_array_inject_error":
                        f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(array_graphs):
                extra = {"coherent_array_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"coherent_array_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

            try:
                _t_inj = time.perf_counter()
                _k_het = 8 if n_samples_per_seed <= 2 else 16
                het_graphs = _inject_cached(
                    "heterodyne", _k_het,
                    lambda: _stage_hybrid_heterodyne_injected_graphs(
                        spec, k=_k_het,
                    ),
                )
                _acc_phase("inject:heterodyne", time.perf_counter() - _t_inj)
            except Exception as exc:  # noqa: BLE001
                het_graphs = []
                histories.append({
                    "seed": local_seed,
                    "heterodyne_inject_error": f"{type(exc).__name__}: {exc}",
                })
            for j, (g, knobs) in enumerate(het_graphs):
                extra = {"heterodyne_inject_rank": j}
                extra.update(knobs)
                _score_graph(
                    g, source=f"heterodyne_inject_n{j}",
                    local_seed=local_seed, novelty=novelty_str,
                    extra_knobs=extra,
                )

        histories.append({
            "seed":        local_seed,
            "novelty":     novelty_str,
            "final_loss":  final_loss_val,
            "summary":     dict(final_summary_val),
            "cached":      bool(sn_hit),
            "n_scored":    len(scored),
        })

    # ------------------------------------------- M14.22 evolution loop
    # Evolutionary refinement: the injectors proposed architectures ONCE
    # and scoring ranked them; now the winners come back for mutation --
    # loop bandwidth / charge-pump gearing perturbations (continuous
    # knobs the injectors only sampled coarsely), array-ways doubling,
    # and real-OCXO reference upgrades.  Each generation re-ranks, so
    # generation 2 mutates the *children* when they overtake their
    # parents: the system hill-climbs on its own score signal instead
    # of stopping at the injectors' hand-picked design points.
    if enable_evolution:
        evolve_generations = 3
        evolve_parents = 4
        evolve_children_cap = 48
        evolved_exact_sigs: set[str] = set()

        def _exact_sig(graph: Any) -> str:
            import hashlib
            import json
            blob = json.dumps(graph.to_dict(), sort_keys=True, default=str)
            return hashlib.sha256(blob.encode()).hexdigest()

        _emit({"phase": "evolution_started",
               "generations": evolve_generations,
               "parents_per_generation": evolve_parents})
        for gen in range(evolve_generations):
            if not scored:
                break
            parents = sorted(scored, key=lambda s: s.composite_score)
            parents = parents[:evolve_parents]
            n_before = len(scored)
            child_idx = 0
            for parent in parents:
                if child_idx >= evolve_children_cap:
                    break
                try:
                    _t_evo = time.perf_counter()
                    mutants = _evolution_mutants(parent, spec)
                    _acc_phase("evolution_construct_s",
                               time.perf_counter() - _t_evo)
                except Exception as exc:  # noqa: BLE001
                    histories.append({
                        "evolve_gen": gen,
                        "evolve_error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                for g, kn in mutants:
                    if child_idx >= evolve_children_cap:
                        break
                    sig = _exact_sig(g)
                    if sig in evolved_exact_sigs:
                        continue
                    evolved_exact_sigs.add(sig)
                    extra = {"evolved": True, "evolve_gen": gen}
                    extra.update(kn)
                    _score_graph(
                        g, source=f"evolve_g{gen}_n{child_idx}",
                        local_seed=base_seed, novelty="evolution",
                        extra_knobs=extra, force=True,
                    )
                    child_idx += 1
            _emit({"phase": "evolution_generation",
                   "generation": gen + 1,
                   "children_scored": len(scored) - n_before,
                   "best_score": min(s.composite_score for s in scored)})
            if len(scored) == n_before:
                break

        # Fine-grained continuous refinement of the top candidates:
        # after the coarse x3 generations found the right basin, walk a
        # tighter factor grid around each winner so the reported design
        # point is a local optimum of the score, not just the nearest
        # coarse grid point.
        if scored:
            champions = sorted(scored, key=lambda s: s.composite_score)[:3]
            n_before = len(scored)
            for ci, champion in enumerate(champions):
                try:
                    _t_evo = time.perf_counter()
                    fine_mutants = _evolution_mutants(champion, spec, fine=True)
                    _acc_phase("evolution_construct_s",
                               time.perf_counter() - _t_evo)
                except Exception:  # noqa: BLE001
                    continue
                for j, (g, kn) in enumerate(fine_mutants[:8]):
                    sig = _exact_sig(g)
                    if sig in evolved_exact_sigs:
                        continue
                    evolved_exact_sigs.add(sig)
                    extra = {"evolved": True, "evolve_gen": f"fine_{ci}"}
                    extra.update(kn)
                    _score_graph(
                        g, source=f"evolve_fine_c{ci}_n{j}",
                        local_seed=base_seed, novelty="evolution",
                        extra_knobs=extra, force=True,
                    )
            _emit({"phase": "evolution_fine_tune",
                   "children_scored": len(scored) - n_before,
                   "best_score": min(s.composite_score for s in scored)})

    _flush_score_batch()

    from rfnn.search.physics_consistency import resolve_lambda_phys as _rlp
    logs = {
        "n_steps":          int(n_steps),
        "n_seeds":          int(n_seeds),
        "n_samples_per_seed": int(n_samples_per_seed),
        "device":           str(device),
        "cuda_available":   bool(torch.cuda.is_available()),
        "sample_temperatures": list(sample_temperatures),
        "use_real_parts": bool(use_real_parts),
        "lambda_phys": float(_rlp(spec, default=0.5)),
        "enable_deterministic_injections": bool(enable_deterministic_injections),
        "enable_evolution": bool(enable_evolution),
        "unique_topos":     sorted(novelty_set),
        "unique_signatures": len(seen_topology_signatures),
        "scored_graphs":    len(scored),
        "pll_batch_flush":  int(_BATCH_FLUSH),
        "score_workers":    int(_SCORE_WORKERS),
        "score_cache_size": len(_score_cache),
        "heterodyne_outer_scored": sum(
            1 for s in scored if s.key_knobs.get("heterodyne") == "outer"
        ),
        "carrier_inject_scored": sum(
            1 for s in scored
            if str(s.key_knobs.get("carrier_inject_rank", "")) != ""
            or "carrier_inject" in str(s.name)
        ),
        "closed_loop_mixer_scored": sum(
            1 for s in scored
            if str(s.key_knobs.get("heterodyne", "")).startswith("closed_loop_mixer")
        ),
        "closed_loop_mixer_vco_lo_scored": sum(
            1 for s in scored
            if s.key_knobs.get("heterodyne") == "closed_loop_mixer_vco_lo"
        ),
        "closed_loop_mixer_pll_mult_lo_scored": sum(
            1 for s in scored
            if s.key_knobs.get("heterodyne") == "closed_loop_mixer_pll_mult_lo"
        ),
        "closed_loop_mixer_xo_comb_lo_scored": sum(
            1 for s in scored
            if s.key_knobs.get("heterodyne") == "closed_loop_mixer_xo_comb_lo"
        ),
        "closed_loop_mixer_pfdin_scored": sum(
            1 for s in scored
            if s.key_knobs.get("heterodyne") == "closed_loop_mixer_pfdin"
        ),
        "discrete_pll_scored": sum(
            1 for s in scored
            if s.key_knobs.get("family") == "discrete_pll"
        ),
        "high_pfd_ref_scored": sum(
            1 for s in scored
            if s.key_knobs.get("family") == "high_pfd_ref"
        ),
        "xo_comb_direct_scored": sum(
            1 for s in scored
            if s.key_knobs.get("family") == "xo_comb_direct"
        ),
        "comb_dds_offset_scored": sum(
            1 for s in scored
            if s.key_knobs.get("family") == "comb_dds_offset"
        ),
        "composed_scored": sum(
            1 for s in scored
            if s.key_knobs.get("family") == "composed"
        ),
        "coherent_array_scored": sum(
            1 for s in scored
            if s.key_knobs.get("family") == "coherent_array"
        ),
        "legalized_scored": sum(
            1 for s in scored if s.key_knobs.get("legalized")
        ),
        "evolved_scored": sum(
            1 for s in scored if s.key_knobs.get("evolved")
        ),
        "histories":        histories,
    }

    # M0 phase-timing baseline: everything the wall clock did, attributed.
    # ``unattributed_s`` is the blind spot -- if it grows, instrument more.
    _initial_injection_s = sum(
        v for k, v in _phase_acc.items() if k.startswith("inject:")
    )
    _total_s = time.perf_counter() - _t_run_start
    _known_s = (
        _phase_acc.get("train_s", 0.0)
        + _phase_acc.get("supernet_build_s", 0.0)
        + _phase_acc.get("supernet_export_s", 0.0)
        + _initial_injection_s
        + _phase_acc.get("evolution_construct_s", 0.0)
        + _phase_acc.get("hard_eval_s", 0.0)
        + _phase_acc.get("score_graph_overhead_s", 0.0)
    )
    phase_timings = {
        "total_s": round(_total_s, 3),
        "train_s": round(_phase_acc.get("train_s", 0.0), 3),
        "supernet_build_s": round(
            _phase_acc.get("supernet_build_s", 0.0), 3),
        "supernet_export_s": round(
            _phase_acc.get("supernet_export_s", 0.0), 3),
        "initial_injection_s": round(_initial_injection_s, 3),
        "initial_injection_breakdown_s": {
            k.split(":", 1)[1]: round(v, 3)
            for k, v in sorted(_phase_acc.items()) if k.startswith("inject:")
        },
        "evolution_construct_s": round(
            _phase_acc.get("evolution_construct_s", 0.0), 3),
        "hard_eval_s": round(_phase_acc.get("hard_eval_s", 0.0), 3),
        "score_graph_overhead_s": round(
            _phase_acc.get("score_graph_overhead_s", 0.0), 3),
        "unattributed_s": round(max(0.0, _total_s - _known_s), 3),
    }
    logs["phase_timings"] = phase_timings
    logs["fast_cache"] = {
        "enabled": bool(_cache_on),
        "force_refresh": bool(_force_refresh),
        "hits": list(_cache_hits),
        "misses": list(_cache_misses),
        "neighbor": _neighbor_info,
    }
    _emit({"phase": "phase_timings", **phase_timings})
    if _cache_on:
        _emit({"phase": "fast_cache_summary",
               "hits": len(_cache_hits), "misses": len(_cache_misses)})
    return scored, logs


def _run_auto(
    spec: DesignSpec, *, resolution: int, n_steps: int, seed: int | None,
    use_real_parts: bool = False,
    search_budget: str = "normal",
    fast_cache: bool | None = None,
    force_refresh: bool = False,
    neighbor_borrow: bool = True,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[CandidateScore], dict[str, Any], int, list[str]]:
    """Run every mode and merge into one Pareto pool."""
    def _emit(ev: dict[str, Any]) -> None:
        if on_progress is not None:
            try:
                on_progress(ev)
            except Exception:  # noqa: BLE001
                pass

    _emit({"phase": "auto_mode_started", "submodes":
           ["templated", "macro_gumbel", "cell_gumbel",
            "open_dag", "stage_hybrid"]})

    _emit({"phase": "submode_started", "submode": "templated"})
    scored_t, skipped, skip_reasons = _run_templated(spec, resolution=resolution)
    _emit({"phase": "submode_done", "submode": "templated",
           "n_scored": len(scored_t)})

    _emit({"phase": "submode_started", "submode": "macro_gumbel"})
    scored_m, log_m = _run_macro_gumbel(
        spec, resolution=resolution, n_steps=n_steps, seed=seed,
    )
    _emit({"phase": "submode_done", "submode": "macro_gumbel",
           "n_scored": len(scored_m)})

    _emit({"phase": "submode_started", "submode": "cell_gumbel"})
    scored_c, log_c = _run_cell_gumbel(
        spec, resolution=resolution, n_steps=n_steps, seed=seed,
    )
    _emit({"phase": "submode_done", "submode": "cell_gumbel",
           "n_scored": len(scored_c)})

    # Use fewer open_dag seeds in auto mode to keep wall-time bounded.
    _emit({"phase": "submode_started", "submode": "open_dag"})
    scored_o, log_o = _run_open_dag(
        spec, resolution=resolution, n_steps=n_steps, seed=seed, n_seeds=2,
        use_real_parts=use_real_parts, on_progress=on_progress,
    )
    _emit({"phase": "submode_done", "submode": "open_dag",
           "n_scored": len(scored_o)})

    _emit({"phase": "submode_started", "submode": "stage_hybrid"})
    stage_kw = {"n_seeds": 2}
    stage_kw.update(_stage_hybrid_budget_kwargs(search_budget))
    scored_s, log_s = _run_stage_hybrid(
        spec, resolution=resolution, n_steps=n_steps, seed=seed,
        use_real_parts=use_real_parts, on_progress=on_progress,
        fast_cache=fast_cache, force_refresh=force_refresh,
        neighbor_borrow=neighbor_borrow,
        **stage_kw,
    )
    _emit({"phase": "submode_done", "submode": "stage_hybrid",
           "n_scored": len(scored_s)})

    return scored_t + scored_m + scored_c + scored_o + scored_s, {
        "macro_gumbel":  log_m,
        "cell_gumbel":   log_c,
        "open_dag":      log_o,
        "stage_hybrid":  log_s,
        "n_templated":   len(scored_t),
    }, skipped, skip_reasons


def _safe_float(x: Any, default: float = 0.0) -> float:
    if x is None:
        return float(default)
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def _attach_pn_curve(
    score: CandidateScore,
    spec: DesignSpec,
    resolution: int,
) -> dict[str, list[float]]:
    """Re-evaluate ``score`` keeping the PN curve (the orchestrator drops
    it during the bulk pass to save memory)."""
    from rfnn.io.flow_graph import FlowGraph
    from rfnn.server.evaluate import evaluate_flow_graph

    out = evaluate_flow_graph(
        FlowGraph.from_dict(score.graph_dict).to_dict(),
        resolution=resolution,
        jitter_band=spec.jitter_band_hz,
    )
    return {
        "offsets_hz": list(out["offsets_hz"]),
        "L_dbc_hz":   list(out["L_dbc_hz"]),
    }
