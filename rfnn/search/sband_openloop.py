"""Open-loop comb + DDS mixer for 1-6 GHz (no PLL / no PFD).

The closed-loop ``comb_dds_offset`` family is limited near 1 kHz by
offset-loop PFD flicker.  This DAG drops the cleanup PLL so the output
inherits the multiplied reference (plus DDS / mixer residuals only):

    XO --> comb xN_lo --> BPF --------------------> Mixer LO
    XO --> comb xM ----> BPF --> DDS(f_if) --> BPF -> Mixer RF
                                                 Mixer --> out BPF --> amp

    f_out = f_lo +/- f_if
"""

from __future__ import annotations

import math
from typing import Any

from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance
from rfnn.search.spec import DesignSpec


def _stage_hybrid_comb_dds_openloop_injected_graphs(
    spec: DesignSpec,
    *,
    k: int = 4,
    comb_step_n: int = 5,
    if_min_hz: float = 10.0e6,
    if_max_hz: float = 250.0e6,
    ref_policy: str = "quietest",
) -> list[tuple[Any, dict[str, Any]]]:
    from rfnn.components import load_library
    from rfnn.components.schema import DdsSpec, MixerSpec, MultiplierSpec
    from rfnn.search.architecture_search import (
        _MAX_SINGLE_COMB_ORDER,
        _consolidate_xo_nodes,
        _dds_sfdr_at_dbc,
        _design_real_mult_chain,
        _emit_mult_chain_nodes,
        _stamp_graph_reference,
    )
    from rfnn.search.real_cell_ops import RealMixerOp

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
    if not dds_specs or not mixers:
        return []

    plans: list[tuple[int, float, str, list]] = []
    if_cap = 12.0 * f_xo
    caps = [float(if_max_hz), 500.0e6, if_cap]
    steps = [max(int(comb_step_n), 1)]
    if steps[0] > 1:
        steps.append(1)

    def _append(n_lo: int, f_if: float, sb: str, if_hi: float) -> None:
        if len(plans) >= 6:
            return
        if not (if_min_hz <= f_if <= if_hi):
            return
        chain = _design_real_mult_chain(lib, f_xo, n_lo)
        if chain is None:
            return
        plans.append((n_lo, f_if, sb, chain))

    for use_step in steps:
        for if_hi in caps:
            n_max = int((f_target + if_hi) // f_xo) + use_step
            n_min = max(use_step, int(max(f_target - if_hi, 2.0 * f_xo) // f_xo))
            n_min = n_min - (n_min % use_step) or use_step
            for n_lo in range(n_max - (n_max % use_step), n_min - 1, -use_step):
                if n_lo < 2:
                    continue
                f_lo = float(n_lo) * f_xo
                # Mixer.propagate_noise always emits |f_LO - f_RF|.
                # High-side (sum) plans would evaluate at the image.
                _append(n_lo, f_lo - f_target, "-", if_hi)
                if len(plans) >= 6:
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
        ranked_dds = []
        for d in dds_specs:
            m_clk = min(
                int(d.f_clk_max_hz // f_xo), max_ord, _MAX_SINGLE_COMB_ORDER,
            )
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
        _sfdr, m_clk, dds_spec = ranked_dds[0]
        f_clk = float(m_clk) * f_xo

        try:
            mixer_op = RealMixerOp(mixer_spec, target_hz=f_target, batch=1)
            mixer_node = mixer_op.export_node("mixer", (8.0, 0.0))
        except Exception:
            continue
        if mixer_node is None:
            continue

        (lo_nodes, lo_edges, lo_sink, lo_price, lo_power,
         lo_parts, lo_spur_dbc) = _emit_mult_chain_nodes(
            lo_chain, id_prefix="lo_")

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
            mixer_node,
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
            Edge(lo_sink, "rf_out", "mixer", "lo"),
            Edge("xo", "noise", "clk_comb", "rf_in"),
            Edge("clk_comb", "rf_out", "clk_bpf", "rf_in"),
            Edge("clk_bpf", "rf_out", "dds_if", "clock"),
            Edge("dds_if", "noise", "if_bpf", "rf_in"),
            Edge("if_bpf", "rf_out", "mixer", "rf"),
            Edge("mixer", "if_out", "out_bpf", "rf_in"),
            Edge("out_bpf", "rf_out", "amp_out", "rf_in"),
        ]
        graph = FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source": "comb_dds_openloop",
                "template": "comb_dds_openloop",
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
        graph = _consolidate_xo_nodes(graph, f_xo=f_xo, stamp_reference=True)
        if ref_policy and ref_policy != "cheapest":
            graph = _stamp_graph_reference(graph, f_xo, policy=str(ref_policy))
        prices = [p for p in (lo_price, dds_spec.price_usd, mixer_spec.price_usd)
                  if p is not None]
        out.append((graph, {
            "family": "comb_dds_openloop",
            "lo_hz": f_lo,
            "if_hz": f_if,
            "n_lo": int(n_lo),
            "sideband": sideband,
            "lo_chain": lo_parts,
            "dds_part": str(dds_spec.part_number),
            "mixer_part": str(mixer_spec.part_number),
            "price_usd": sum(float(p) for p in prices) if prices else None,
            "lo_spur_dbc": lo_spur_dbc,
            "lo_power_mw": lo_power,
        }))
    return out
