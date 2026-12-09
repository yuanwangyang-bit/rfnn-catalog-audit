"""Macro topology library (M10.2).

Each function in this module returns a fully-wired :class:`FlowGraph` that
the M10 DAG executor (and the GUI) can evaluate as-is, with sensible
default parameters and editor-friendly node positions.

Templates currently provided:

* :func:`dds_chain_graph` -- crystal -> DDS -> clean-up BPF -> RF amp.
  Useful for "agile coherent reference" architectures.

* :func:`heterodyne_upconverter_graph` -- XO -> mult (LO branch) plus
  DDS (IF branch) -> mixer -> output BPF -> output amp. Used in many
  microwave / mm-wave instruments.

* :func:`phased_array_element_graph` -- LO source -> mult -> BPF -> phase
  shifter -> SP{N}T switch -> driver amp. One T/R element of a phased
  array; replicating it across N elements is left to the caller.

* :func:`reference_distribution_tree_graph` -- XO -> 1:N distribution
  buffer -> per-output clean-up amplifier(s). Handy for clock-tree
  budgeting.

* :func:`offset_pll_translation_graph` -- XO (clean reference) +
  multiplied-XO LO -> :class:`OffsetLoopPLL` -> BPF -> amp. Classic
  translation-loop / offset-PLL synthesiser at ``f_lo + N*f_ref``;
  achieves dramatically lower in-loop PFD floor than a plain integer-N
  PLL would for the same output frequency.

All templates accept an ``id_prefix`` so the same macro can be dropped
into a larger graph multiple times without ID collisions, and they all
write a ``meta["template"]`` tag identifying which builder produced the
graph (the GUI uses this to colour the canvas accordingly).
"""

from __future__ import annotations

from typing import Any

from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance


def _meta(template: str, default_carrier_hz: float, output_node_id: str,
          extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "template": template,
        "default_carrier_hz": float(default_carrier_hz),
        "output_node_id": output_node_id,
        "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
    }
    if extra:
        meta.update(extra)
    return meta


# ----------------------------------------------------------------- DDS chain


def dds_chain_graph(
    *,
    f_clk_hz: float = 1.0e9,
    f_out_hz: float = 250.0e6,
    bpf_il_db: float = 1.5,
    bpf_order: int = 5,
    amp_gain_db: float = 18.0,
    amp_nf_db: float = 3.5,
    id_prefix: str = "",
) -> FlowGraph:
    """Crystal-driven DDS chain with clean-up BPF + post-amp."""
    p = id_prefix
    nodes = [
        NodeInstance(id=f"{p}xo", type="ReferenceOscillator",
                     params={"floor_dbc_hz": -160.0, "flicker_dbc_hz": -120.0,
                             "f_corner_hz": 100.0,
                             "_carrier_hz": f_clk_hz},
                     position=(0.0, 0.0)),
        NodeInstance(id=f"{p}dds", type="DDS",
                     params={"f_clk_hz": f_clk_hz, "f_out_hz": f_out_hz,
                             "accumulator_bits": 48.0, "dac_bits": 14.0,
                             "phase_truncation_bits": 18.0,
                             "dac_floor_extra_db": 8.0},
                     position=(2.0, 0.0)),
        NodeInstance(id=f"{p}bpf", type="RFFilter",
                     params={"filter_type": 1.0, "prototype": 0.0,
                             "order": float(bpf_order),
                             "f_3db_hz": max(f_out_hz * 0.2, 1.0e6),
                             "il_db": bpf_il_db, "ripple_db": 0.1,
                             "p_sig_in_dbm": -10.0},
                     position=(4.0, 0.0)),
        NodeInstance(id=f"{p}amp", type="RFAmplifier",
                     params={"gain_db": amp_gain_db, "nf_db": amp_nf_db,
                             "iip3_dbm": 25.0, "p1db_dbm": 10.0,
                             "p_sig_in_dbm": -10.0},
                     position=(6.0, 0.0)),
    ]
    edges = [
        Edge(f"{p}dds", "noise",  f"{p}bpf", "rf_in"),
        Edge(f"{p}bpf", "rf_out", f"{p}amp", "rf_in"),
    ]
    # The XO is shown on canvas as the conceptual clock source for the
    # DDS; we don't draw an explicit XO->DDS edge because DDS has no
    # spectrum input port (its clock floor is captured analytically via
    # the ``clk_floor_dbc_hz`` parameter inside the DDS model).
    return FlowGraph(nodes=nodes, edges=edges,
                     meta=_meta("dds_chain", f_out_hz, f"{p}amp"))


# ----------------------------------------------------------------- heterodyne


def heterodyne_upconverter_graph(
    *,
    f_xo_hz: float = 100.0e6,
    lo_mult_n: int = 24,
    f_if_hz: float = 100.0e6,
    f_dds_clk_hz: float = 1.0e9,
    bpf_il_db: float = 2.0,
    amp_gain_db: float = 20.0,
    id_prefix: str = "",
) -> FlowGraph:
    """XO -> x N multiplier (LO branch) + DDS (IF branch) -> mixer -> BPF -> amp.

    The wanted output is the LSB at ``|N * f_xo - f_if|``, e.g. with the
    defaults above ``|24 * 100M - 100M| = 2.3 GHz``.
    """
    p = id_prefix
    f_lo = lo_mult_n * f_xo_hz
    f_out = abs(f_lo - f_if_hz)

    nodes = [
        NodeInstance(id=f"{p}xo", type="ReferenceOscillator",
                     params={"floor_dbc_hz": -165.0, "flicker_dbc_hz": -125.0,
                             "f_corner_hz": 100.0, "_carrier_hz": f_xo_hz},
                     position=(0.0, 1.0)),
        NodeInstance(id=f"{p}mult", type="FrequencyMultiplier",
                     params={"multiplication_factor": float(lo_mult_n),
                             "additive_floor_dbc_hz": -150.0,
                             "harmonic_suppression_db": 25.0,
                             "output_carrier_dbm": 0.0},
                     position=(2.0, 1.0)),
        NodeInstance(id=f"{p}lo_bpf", type="RFFilter",
                     params={"filter_type": 1.0, "prototype": 0.0, "order": 5.0,
                             "f_3db_hz": max(f_lo * 0.05, 1.0e6),
                             "il_db": bpf_il_db, "ripple_db": 0.1,
                             "p_sig_in_dbm": 0.0},
                     position=(4.0, 1.0)),
        NodeInstance(id=f"{p}dds", type="DDS",
                     params={"f_clk_hz": f_dds_clk_hz, "f_out_hz": f_if_hz,
                             "accumulator_bits": 48.0, "dac_bits": 14.0,
                             "phase_truncation_bits": 18.0,
                             "dac_floor_extra_db": 8.0,
                             "_carrier_hz": f_if_hz},
                     position=(2.0, -1.0)),
        NodeInstance(id=f"{p}mixer", type="Mixer",
                     params={"m_max": 3.0, "n_max": 3.0,
                             "base_loss_db": 7.0, "ip_db_per_order": 18.0,
                             "rf_level_dbm": -8.0},
                     position=(6.0, 0.0)),
        NodeInstance(id=f"{p}out_bpf", type="RFFilter",
                     params={"filter_type": 1.0, "prototype": 1.0, "order": 7.0,
                             "f_3db_hz": max(f_out * 0.05, 1.0e6),
                             "il_db": bpf_il_db, "ripple_db": 0.2,
                             "p_sig_in_dbm": -8.0},
                     position=(8.0, 0.0)),
        NodeInstance(id=f"{p}amp", type="RFAmplifier",
                     params={"gain_db": amp_gain_db, "nf_db": 4.0,
                             "iip3_dbm": 28.0, "p1db_dbm": 12.0,
                             "p_sig_in_dbm": -8.0},
                     position=(10.0, 0.0)),
    ]
    edges = [
        Edge(f"{p}xo", "noise", f"{p}mult", "rf_in"),
        Edge(f"{p}mult", "rf_out", f"{p}lo_bpf", "rf_in"),
        Edge(f"{p}lo_bpf", "rf_out", f"{p}mixer", "lo"),
        Edge(f"{p}dds", "noise", f"{p}mixer", "rf"),
        Edge(f"{p}mixer", "if_out", f"{p}out_bpf", "rf_in"),
        Edge(f"{p}out_bpf", "rf_out", f"{p}amp", "rf_in"),
    ]
    return FlowGraph(nodes=nodes, edges=edges,
                     meta=_meta("heterodyne_upconverter", f_out, f"{p}amp",
                                extra={"f_lo_hz": f_lo, "f_if_hz": f_if_hz}))


# ------------------------------------------------------- phased-array element


def phased_array_element_graph(
    *,
    f_xo_hz: float = 100.0e6,
    lo_mult_n: int = 60,
    ps_bits: int = 6,
    sw_throws: int = 4,
    amp_gain_db: float = 22.0,
    id_prefix: str = "",
) -> FlowGraph:
    """One T/R element: XO -> mult -> BPF -> phase shifter -> SP{N}T -> driver amp."""
    p = id_prefix
    f_carrier = lo_mult_n * f_xo_hz

    nodes = [
        NodeInstance(id=f"{p}xo", type="ReferenceOscillator",
                     params={"floor_dbc_hz": -170.0, "flicker_dbc_hz": -130.0,
                             "f_corner_hz": 100.0, "_carrier_hz": f_xo_hz},
                     position=(0.0, 0.0)),
        NodeInstance(id=f"{p}mult", type="FrequencyMultiplier",
                     params={"multiplication_factor": float(lo_mult_n),
                             "additive_floor_dbc_hz": -148.0,
                             "harmonic_suppression_db": 22.0,
                             "output_carrier_dbm": 0.0},
                     position=(2.0, 0.0)),
        NodeInstance(id=f"{p}bpf", type="RFFilter",
                     params={"filter_type": 1.0, "prototype": 0.0, "order": 5.0,
                             "f_3db_hz": max(f_carrier * 0.04, 1.0e6),
                             "il_db": 2.0, "ripple_db": 0.1,
                             "p_sig_in_dbm": -2.0},
                     position=(4.0, 0.0)),
        NodeInstance(id=f"{p}ps", type="PhaseShifter",
                     params={"bits": float(ps_bits),
                             "insertion_loss_db": 6.0,
                             "sigma_phi_rms_deg": 3.0,
                             "f_update_hz": 1.0e3,
                             "f_pedestal_bw_hz": 1.0e4,
                             "p_sig_in_dbm": -4.0},
                     position=(6.0, 0.0)),
        NodeInstance(id=f"{p}sw", type="RFSwitch",
                     params={"num_throws": float(sw_throws), "selected_port": 0.0,
                             "insertion_loss_db": 1.5, "isolation_db": 40.0,
                             "p_sig_in_dbm": -10.0},
                     position=(8.0, 0.0)),
        NodeInstance(id=f"{p}amp", type="RFAmplifier",
                     params={"gain_db": amp_gain_db, "nf_db": 4.5,
                             "iip3_dbm": 28.0, "p1db_dbm": 18.0,
                             "p_sig_in_dbm": -11.5},
                     position=(10.0, 0.0)),
    ]
    edges = [
        Edge(f"{p}xo", "noise", f"{p}mult", "rf_in"),
        Edge(f"{p}mult", "rf_out", f"{p}bpf", "rf_in"),
        Edge(f"{p}bpf", "rf_out", f"{p}ps", "rf_in"),
        Edge(f"{p}ps", "rf_out", f"{p}sw", "rf_in"),
        Edge(f"{p}sw", "rf_out", f"{p}amp", "rf_in"),
    ]
    return FlowGraph(nodes=nodes, edges=edges,
                     meta=_meta("phased_array_element", f_carrier, f"{p}amp"))


# -------------------------------------------------------- ref distribution


def reference_distribution_tree_graph(
    *,
    f_xo_hz: float = 100.0e6,
    num_outputs: int = 4,
    isolation_db: float = 80.0,
    buffer_floor_dbc_hz: float = -160.0,
    per_output_amp_gain_db: float = 12.0,
    id_prefix: str = "",
) -> FlowGraph:
    """XO -> 1:N distribution buffer -> per-output clean-up amplifiers.

    The "sink" is the *first* per-output amp; the additional amplifier
    nodes are placed on canvas but not chosen as output (the GUI lets
    the user re-pick by editing ``meta["output_node_id"]``).
    """
    p = id_prefix
    nodes: list[NodeInstance] = [
        NodeInstance(id=f"{p}xo", type="ReferenceOscillator",
                     params={"floor_dbc_hz": -170.0, "flicker_dbc_hz": -130.0,
                             "f_corner_hz": 100.0, "_carrier_hz": f_xo_hz},
                     position=(0.0, 0.0)),
        NodeInstance(id=f"{p}dist", type="ReferenceDistribution",
                     params={"num_outputs": float(num_outputs),
                             "buffer_floor_dbc_hz": buffer_floor_dbc_hz,
                             "isolation_db": isolation_db,
                             "fanout_penalty_db_per_octave": 1.0},
                     position=(2.0, 0.0)),
    ]
    edges: list[Edge] = [
        Edge(f"{p}xo", "noise", f"{p}dist", "clk_in"),
    ]
    for k in range(int(num_outputs)):
        amp_id = f"{p}amp{k}"
        nodes.append(NodeInstance(
            id=amp_id, type="RFAmplifier",
            params={"gain_db": per_output_amp_gain_db, "nf_db": 2.5,
                    "iip3_dbm": 25.0, "p1db_dbm": 10.0,
                    "p_sig_in_dbm": -10.0},
            position=(4.0, float(k - num_outputs / 2.0)),
        ))
        edges.append(Edge(f"{p}dist", "clk_out", amp_id, "rf_in"))

    output_id = f"{p}amp0"
    return FlowGraph(nodes=nodes, edges=edges,
                     meta=_meta("reference_distribution_tree",
                                f_xo_hz, output_id,
                                extra={"num_outputs": int(num_outputs)}))


# ----------------------------------------------------------------- offset PLL


def offset_pll_translation_graph(
    *,
    f_xo_hz: float = 100.0e6,
    lo_mult_n: int = 100,
    n_div: int = 20,
    bpf_il_db: float = 2.0,
    amp_gain_db: float = 18.0,
    id_prefix: str = "",
) -> FlowGraph:
    """XO -> ×M (LO branch) + XO direct (REF branch) -> OffsetLoopPLL -> BPF -> amp.

    Classic offset-PLL / translation-loop synthesiser. The XO acts as
    both the clean low-frequency PFD reference *and* (after a frequency
    multiplier) the high-frequency offset LO that the feedback mixer
    subtracts from the VCO. At lock the PFD forces

        f_out = f_lo + N * f_ref      (high-side default)

    With the defaults (``f_xo = 100 MHz``, ``lo_mult_n = 100``,
    ``n_div = 20``) the output lands at ``10 GHz + 20*100 MHz = 12 GHz``
    while the PFD only sees a 100 MHz comparison rate -- about
    ``20 * log10(100/20) ≈ 14 dB`` lower in-loop floor than a plain
    integer-N PLL with N=120 would deliver. The LO PN passes through
    with unity in-band gain (|H|^2), which is why the multiplier's
    floor must be modelled honestly (see ``additive_floor_dbc_hz``).
    """
    p = id_prefix
    f_lo  = float(lo_mult_n) * float(f_xo_hz)
    f_out = f_lo + int(n_div) * float(f_xo_hz)

    nodes = [
        NodeInstance(id=f"{p}xo", type="ReferenceOscillator",
                     params={"floor_dbc_hz": -170.0, "flicker_dbc_hz": -130.0,
                             "f_corner_hz": 100.0, "_carrier_hz": f_xo_hz},
                     position=(0.0, 0.0)),
        NodeInstance(id=f"{p}lo_mult", type="FrequencyMultiplier",
                     params={"multiplication_factor": float(lo_mult_n),
                             "additive_floor_dbc_hz": -150.0,
                             "harmonic_suppression_db": 25.0,
                             "output_carrier_dbm": 0.0},
                     position=(2.0, -1.5)),
        NodeInstance(id=f"{p}lo_bpf", type="RFFilter",
                     params={"filter_type": 1.0, "prototype": 0.0, "order": 5.0,
                             "f_3db_hz": max(f_lo * 0.04, 1.0e6),
                             "il_db": bpf_il_db, "ripple_db": 0.1,
                             "p_sig_in_dbm": 0.0},
                     position=(4.0, -1.5)),
        NodeInstance(id=f"{p}opll", type="OffsetLoopPLL",
                     params={"n_div": float(n_div),
                             "k_phi_a_per_rad": 100.0e-6,
                             "k_vco_hz_per_v": max(f_out / 4.0e3, 1.0e6),
                             "vco_carrier_hz": f_out,
                             "vco_q": 25.0, "vco_nf_db": 8.0,
                             "vco_corner_hz": 100.0e3,
                             "lf_r_ohm": 47.0e3, "lf_c1_f": 100.0e-12,
                             "lf_c2_f": 2.2e-9,
                             "div_floor_dbc_hz": -155.0,
                             "pfd_fom_dbc_hz": -227.0,
                             "pfd_flicker_dbc_hz": -120.0,
                             "pfd_corner_hz": 10.0e3,
                             "mixer_floor_dbc_hz": -150.0},
                     position=(6.0, 0.0)),
        NodeInstance(id=f"{p}out_bpf", type="RFFilter",
                     params={"filter_type": 1.0, "prototype": 1.0, "order": 7.0,
                             "f_3db_hz": max(f_out * 0.05, 1.0e6),
                             "il_db": bpf_il_db, "ripple_db": 0.2,
                             "p_sig_in_dbm": -8.0},
                     position=(8.0, 0.0)),
        NodeInstance(id=f"{p}amp", type="RFAmplifier",
                     params={"gain_db": amp_gain_db, "nf_db": 4.0,
                             "iip3_dbm": 28.0, "p1db_dbm": 12.0,
                             "p_sig_in_dbm": -8.0},
                     position=(10.0, 0.0)),
    ]
    edges = [
        Edge(f"{p}xo",      "noise",  f"{p}lo_mult", "rf_in"),
        Edge(f"{p}lo_mult", "rf_out", f"{p}lo_bpf",  "rf_in"),
        Edge(f"{p}xo",      "noise",  f"{p}opll",    "ref_in"),
        Edge(f"{p}lo_bpf",  "rf_out", f"{p}opll",    "lo_in"),
        Edge(f"{p}opll",    "out",    f"{p}out_bpf", "rf_in"),
        Edge(f"{p}out_bpf", "rf_out", f"{p}amp",     "rf_in"),
    ]
    return FlowGraph(nodes=nodes, edges=edges,
                     meta=_meta("offset_pll_translation", f_out, f"{p}amp",
                                extra={"f_lo_hz": f_lo, "f_ref_hz": f_xo_hz,
                                       "n_div": int(n_div)}))
