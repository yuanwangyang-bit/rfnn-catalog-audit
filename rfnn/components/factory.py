"""M14.2: build a runtime :class:`~rfnn.core.node.RFNode` from a
:class:`~rfnn.components.schema.ComponentSpec`.

Hand-off contract between the *data* layer (M14.1, pure dicts) and the
differentiable / search layer (everything in ``rfnn.nodes``,
``rfnn.search``):

* :func:`from_datasheet` -- "give me the LMX2820 PLL chip" -- returns a
  ready-to-evaluate RFNode pinned to a target carrier frequency, with
  parameters initialised from the printed datasheet (output power,
  conversion loss, gain, NF, IIP3, P1dB, ...) and the search layer's
  usual soft-bound machinery still active for fine tuning.
* :class:`ComponentOutOfBandError` -- raised when the requested target
  frequency falls outside the part's ``[f_min_hz, f_max_hz]`` envelope
  (or the relevant per-port envelope for a mixer). The search wrapper
  in :mod:`rfnn.search.cell_ops` catches this to drop the candidate
  from the op pool **before** any forward pass, so out-of-band parts
  never poison the gradient.

Design notes
------------

* The factory is **deterministic**: same ``(spec, target_hz)`` always
  yields a node with identical initial parameters. This makes the
  search reproducible across runs.
* Where the datasheet publishes a curve (PN, gain, SFDR), we currently
  pick a single representative point near the requested target; a
  proper curve-aware node lands in M14.5 (replace ``LeesonVCO.forward``
  with PN-table interpolation, replace ``RFAmplifier.forward`` with
  gain/NF/IIP3 interpolation).
* The factory **never** silently falls back to a default value when the
  datasheet provides one: if the datasheet has no PN curve, we use
  best-effort heuristics and tag the node with
  ``ConstrainedNode.fit_quality = "approximate"`` so the GUI can show
  a warning banner. This keeps the design auditable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from rfnn.components.curve_interp import (
    fit_leeson_corner_from_pn,
    interp_gain_at,
    select_pn_points_for_carrier,
)
from rfnn.components.library_loader import ComponentLibrary, load_library
from rfnn.components.schema import (
    AmplifierSpec,
    ComponentSpec,
    DdsSpec,
    DividerSpec,
    FilterSpec,
    GainPoint,
    MixerSpec,
    MultiplierSpec,
    PhaseDetectorSpec,
    PhaseNoisePoint,
    PllChipSpec,
    VcoSpec,
)
from rfnn.core.node import RFNode
from rfnn.nodes.amplifier import RFAmplifier
from rfnn.nodes.closed_loop_pll import ClosedLoopPLL
from rfnn.nodes.dds import DDS
from rfnn.nodes.divider import IntegerDivider
from rfnn.nodes.mixer import Mixer
from rfnn.nodes.multiplier import FrequencyMultiplier
from rfnn.nodes.pfd_cp import PfdChargePump
from rfnn.nodes.rf_filter import RFFilter
from rfnn.nodes.vco import LeesonVCO


# ============================================================ exceptions


class ComponentOutOfBandError(ValueError):
    """Raised when the requested carrier / port frequency lies outside
    the part's documented operating window.

    Used by the search layer to silently drop a candidate part from the
    op pool *before* any forward pass.
    """

    def __init__(
        self, part_number: str, requested_hz: float,
        envelope_hz: tuple[float, float], port: str = "RF",
    ) -> None:
        lo, hi = envelope_hz
        super().__init__(
            f"{part_number}: requested {port} {requested_hz/1e9:.3f} GHz "
            f"outside envelope [{lo/1e9:.3f}, {hi/1e9:.3f}] GHz"
        )
        self.part_number = part_number
        self.requested_hz = requested_hz
        self.envelope_hz = envelope_hz
        self.port = port


# ============================================================ result wrapper


@dataclass
class ConstrainedNode:
    """A built RFNode plus the audit trail that produced it.

    Search code that uses the runtime ``node`` to forward-pass also
    cares about the data-side metadata (``part_number``, ``price_usd``,
    ``power_mw``, ``fit_quality``) -- those are copied here so a
    candidate can be scored on BOM cost / power without having to load
    the YAML again.
    """
    node:        RFNode
    spec:        ComponentSpec
    target_hz:   float
    fit_quality: str        # "exact" | "approximate" | "default"
    feedback_divider_pn: str | None = None
    feedback_divider_spec: DividerSpec | None = None
    # Snapshot of the node's params right after the datasheet fit, taken
    # in :func:`from_datasheet` BEFORE any gradient tuning can touch the
    # leaf tensors.  Exporters use it to pin device-physics constants
    # (noise floors, FOM, flicker, VCO Q/NF, ...) back to their datasheet
    # values so a real part can never "improve" beyond its own datasheet
    # just because the bilevel optimiser drifted the leaf parameters.
    datasheet_params: dict[str, Any] | None = None

    # ---- shortcuts the scorer uses

    @property
    def part_number(self) -> str:        return self.spec.part_number
    @property
    def manufacturer(self) -> str:       return self.spec.manufacturer
    @property
    def category(self) -> str:           return self.spec.category
    @property
    def package(self) -> str:            return self.spec.package
    @property
    def size(self):                      return self.spec.resolved_size()
    @property
    def price_usd(self) -> float | None: return self.spec.price_usd
    @property
    def power_mw(self) -> float:         return self.spec.total_power_mw_typ()


# ============================================================ helpers


_KT_290K_W_PER_HZ: float = 4.0e-21               # k * T at 290 K, W/Hz


def _check_band(spec: ComponentSpec, target_hz: float, port: str = "RF") -> None:
    if not (spec.f_min_hz <= target_hz <= spec.f_max_hz):
        raise ComponentOutOfBandError(
            spec.part_number, target_hz, (spec.f_min_hz, spec.f_max_hz), port,
        )


def _fit_leeson_from_pn(
    pn_points: list[PhaseNoisePoint],
    output_power_dbm: float,
    f_carrier_hz: float,
) -> tuple[float, float, float, str, list[PhaseNoisePoint]]:
    """Closed-form Leeson NF / Q / corner from a sparse PN table.

    Returns ``(noise_figure_db, q_loaded, f_corner_hz, fit_quality, pn_rows)``.
    """
    if not pn_points:
        return 10.0, 30.0, 100.0e3, "default", []

    selected = select_pn_points_for_carrier(pn_points, f_carrier_hz)
    pts = sorted(selected, key=lambda p: p.offset_hz)
    pn_floor_dbc = float(pts[-1].pn_dbc_hz)

    psig_w = 10.0 ** ((float(output_power_dbm) - 30.0) / 10.0)
    pn_floor_lin = 10.0 ** (pn_floor_dbc / 10.0)
    f_lin = max(pn_floor_lin * psig_w / (2.0 * _KT_290K_W_PER_HZ), 1.0)
    nf_db = 10.0 * math.log10(f_lin)
    nf_db = min(max(nf_db, 0.5), 30.0)

    f_target_for_q = 100.0e3
    p_q = min(pts, key=lambda p: abs(math.log10(p.offset_hz / f_target_for_q)))
    pn_q_lin = 10.0 ** (p_q.pn_dbc_hz / 10.0)
    if pn_q_lin > pn_floor_lin * 1.3 and p_q.offset_hz < f_carrier_hz / 2.0:
        ratio2 = max(pn_q_lin / pn_floor_lin - 1.0, 1e-6)
        q_loaded = f_carrier_hz / (2.0 * p_q.offset_hz * math.sqrt(ratio2))
        q_loaded = min(max(q_loaded, 5.0), 5000.0)
    else:
        q_loaded = 30.0

    f_corner_hz = fit_leeson_corner_from_pn(pts)
    return nf_db, q_loaded, f_corner_hz, "approximate", selected


def _pn_table_tensors(
    points: list[PhaseNoisePoint],
) -> tuple[list[float], list[float]]:
    pts = sorted(points, key=lambda p: p.offset_hz)
    return [float(p.offset_hz) for p in pts], [float(p.pn_dbc_hz) for p in pts]


def _gain_curve_tensors(
    points: list[GainPoint],
) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    pts = sorted(points, key=lambda p: p.f_hz)
    return (
        [float(p.f_hz) for p in pts],
        [float(p.gain_db if p.gain_db is not None else 15.0) for p in pts],
        [float(p.nf_db if p.nf_db is not None else 3.0) for p in pts],
        [float(p.iip3_dbm if p.iip3_dbm is not None else 20.0) for p in pts],
        [float(p.p1db_dbm if p.p1db_dbm is not None else 10.0) for p in pts],
    )


def _pick_divide_ratio(spec: PllChipSpec, target_hz: float, f_pfd_hz: float) -> int:
    """Pick the integer N that lands closest to ``target_hz`` given f_pfd."""
    n_ideal = max(target_hz / max(f_pfd_hz, 1.0), float(spec.n_div_min))
    n = int(round(n_ideal))
    n = min(max(n, spec.n_div_min), spec.n_div_max)
    return n


def resolve_pll_rf_path(
    spec: PllChipSpec, target_hz: float,
) -> tuple[float, int, int]:
    """Map an RFout target onto ``(f_vco_hz, output_mult, channel_div)``.

    Wideband PLL chips expose an RFout envelope ``[f_min, f_max]`` that is
    wider than the VCO core ``[f_vco_min, f_vco_max]``:

    * ``target > f_vco_max`` → on-chip output multiplier ``M``
      (``f_vco = target / M``, ``M ≤ output_mult_max``);
    * ``target < f_vco_min`` → on-chip channel / output divider ``D``
      (``f_vco = target · D``, ``D ≤ channel_div_max``);
    * otherwise fundamental (``M = D = 1``).

    Raises :class:`ComponentOutOfBandError` when no legal (M, D) lands
    the VCO core inside its datasheet band while ``target`` is still
    inside the RFout envelope — or when ``target`` itself is outside
    RFout.
    """
    target = float(target_hz)
    if not (spec.f_min_hz <= target <= spec.f_max_hz):
        raise ComponentOutOfBandError(
            spec.part_number, target,
            (spec.f_min_hz, spec.f_max_hz), "RF",
        )
    m_max = max(int(getattr(spec, "output_mult_max", 1) or 1), 1)
    d_max = max(int(getattr(spec, "channel_div_max", 1) or 1), 1)

    if spec.f_vco_min_hz <= target <= spec.f_vco_max_hz:
        return target, 1, 1

    if target > spec.f_vco_max_hz:
        for m in range(2, m_max + 1):
            f_vco = target / float(m)
            if spec.f_vco_min_hz <= f_vco <= spec.f_vco_max_hz:
                return f_vco, m, 1
        raise ComponentOutOfBandError(
            spec.part_number, target,
            (spec.f_vco_min_hz, spec.f_vco_max_hz * m_max), "VCO×M",
        )

    # target < f_vco_min: channel / output divider path
    if d_max <= 1:
        raise ComponentOutOfBandError(
            spec.part_number, target,
            (spec.f_vco_min_hz, spec.f_vco_max_hz), "VCO",
        )
    best: tuple[float, int, float] | None = None  # (|err|, D, f_vco)
    vco_mid = 0.5 * (spec.f_vco_min_hz + spec.f_vco_max_hz)
    d_lo = max(1, int(math.ceil(spec.f_vco_min_hz / max(target, 1.0))))
    d_hi = min(d_max, int(math.floor(spec.f_vco_max_hz / max(target, 1.0))))
    # Only 1, 2, 4, 8, ... ADF4382's output divider is exactly that
    # set, and LMX2594's channel divider has no /5. An integer such
    # as /6 can be legal on LMX2594 and is not offered here.
    candidates = []
    d_pow = 1
    while d_pow <= d_max:
        if d_lo <= d_pow <= d_hi:
            candidates.append(d_pow)
        d_pow *= 2
    for d in candidates:
        if d < 1 or d > d_max:
            continue
        f_vco = target * float(d)
        if not (spec.f_vco_min_hz <= f_vco <= spec.f_vco_max_hz):
            continue
        err = abs(f_vco - vco_mid)
        if best is None or err < best[0]:
            best = (err, d, f_vco)
    if best is None:
        raise ComponentOutOfBandError(
            spec.part_number, target,
            (spec.f_vco_min_hz / d_max, spec.f_vco_max_hz), "VCO÷D",
        )
    return best[2], 1, best[1]


# ============================================================ per-category builders


def _build_vco(spec: VcoSpec, target_hz: float, batch: int) -> ConstrainedNode:
    _check_band(spec, target_hz, "RF")
    if not (spec.f_tune_min_hz <= target_hz <= spec.f_tune_max_hz):
        raise ComponentOutOfBandError(
            spec.part_number, target_hz,
            (spec.f_tune_min_hz, spec.f_tune_max_hz), "VCO_TUNE",
        )
    nf_db, q_loaded, f_corner_hz, fit_q, pn_rows = _fit_leeson_from_pn(
        spec.phase_noise, spec.output_power_dbm_typ, target_hz,
    )
    pn_off, pn_dbc = _pn_table_tensors(pn_rows)
    node = LeesonVCO(
        batch=batch,
        f_carrier_hz=float(target_hz),
        noise_figure_db=nf_db,
        p_sig_dbm=float(spec.output_power_dbm_typ),
        q_loaded=q_loaded,
        f_corner_hz=f_corner_hz,
        k_vco_hz_per_v=float(spec.k_vco_hz_per_v_typ),
        pn_offsets_hz=pn_off or None,
        pn_dbc_hz=pn_dbc or None,
    )
    return ConstrainedNode(node=node, spec=spec, target_hz=target_hz, fit_quality=fit_q)


def _build_pll_chip(
    spec: PllChipSpec, target_hz: float, batch: int,
    *, f_ref_hz: float | None = None,
    feedback_divider: DividerSpec | None = None,
    div_floor_dbc_hz: float | None = None,
) -> ConstrainedNode:
    if spec.has_internal_vco:
        # Resolve RFout → (VCO core, on-chip ×M, on-chip ÷D).  This is
        # what makes LMX2820 @ 15 GHz use N at 7.5 GHz + output doubler
        # instead of a fictional 15 GHz VCO.
        f_vco_ideal, out_m, chan_d = resolve_pll_rf_path(spec, float(target_hz))
    else:
        if not (spec.f_vco_min_hz <= target_hz <= spec.f_vco_max_hz):
            raise ComponentOutOfBandError(
                spec.part_number, target_hz,
                (spec.f_vco_min_hz, spec.f_vco_max_hz), "VCO",
            )
        f_vco_ideal, out_m, chan_d = float(target_hz), 1, 1

    # Pick PFD frequency: largest reference that keeps N within range.
    f_pfd_default = min(spec.f_pfd_max_hz, 200.0e6)
    f_pfd = float(f_ref_hz) if f_ref_hz is not None else f_pfd_default
    f_pfd = min(f_pfd, spec.f_pfd_max_hz)

    # N locks the *VCO core*, not RFout.  Prefer the integer N that puts
    # N·f_pfd·M/D closest to the requested RFout target.
    n_ideal = float(target_hz) * float(chan_d) / (
        max(f_pfd, 1.0) * max(float(out_m), 1.0)
    )
    n_div = int(round(max(n_ideal, float(spec.n_div_min))))
    n_div = min(max(n_div, spec.n_div_min), spec.n_div_max)
    f_vco = float(n_div) * f_pfd
    # If rounding pushed the VCO out of band, fall back to the ideal
    # VCO frequency with a classic N = round(f_vco/f_pfd) pick.
    if not (spec.f_vco_min_hz <= f_vco <= spec.f_vco_max_hz):
        n_div = _pick_divide_ratio(spec, f_vco_ideal, f_pfd)
        f_vco = float(n_div) * f_pfd

    # Charge-pump current -> K_phi (A/rad). Pick the geometric mid-range.
    cp_geom_ua = math.sqrt(spec.cp_current_min_ua * spec.cp_current_max_ua)
    k_phi = (cp_geom_ua * 1e-6) / (2.0 * math.pi)              # A/rad

    # Integrated-VCO PN fitted at the *VCO core* carrier.
    nf_db, q_loaded, f_corner_hz, fit_q, pn_rows = _fit_leeson_from_pn(
        spec.integrated_vco_pn,
        output_power_dbm=0.0,
        f_carrier_hz=float(f_vco),
    )
    pn_off, pn_dbc = _pn_table_tensors(pn_rows)
    if div_floor_dbc_hz is None and feedback_divider is not None:
        div_floor_dbc_hz = float(feedback_divider.additive_pn_floor_dbc_hz)
    div_floor = float(div_floor_dbc_hz) if div_floor_dbc_hz is not None else -155.0
    mult_floor = getattr(spec, "output_mult_floor_dbc_hz", None)
    arch = str(getattr(spec, "arch", "") or "").lower()
    is_frac = "frac" in arch
    # Factory cold builds always snap to integer N (grid points).  Frac
    # chips still carry mash_order so off-grid retune can write a
    # fractional N later and get honest ΣΔ noise.
    mash_order = 0
    if is_frac:
        mash_order = int(getattr(spec, "mash_order", None) or 3)
    mash_impl = float(getattr(spec, "mash_impl_loss_db", 0.0) or 0.0)
    node = ClosedLoopPLL(
        batch=batch,
        n_div=n_div,
        k_phi_a_per_rad=k_phi,
        k_vco_hz_per_v=2.0e6,
        vco_carrier_hz=float(f_vco),
        vco_q=q_loaded,
        vco_nf_db=nf_db,
        vco_corner_hz=f_corner_hz,
        div_floor_dbc_hz=div_floor,
        pfd_fom_dbc_hz=float(spec.fom_dbc_hz),
        pfd_flicker_dbc_hz=float(spec.flicker_dbc_hz),
        vco_pn_offsets_hz=pn_off or None,
        vco_pn_dbc_hz=pn_dbc or None,
        output_mult=int(out_m),
        channel_div=int(chan_d),
        output_mult_floor_dbc_hz=(
            float(mult_floor) if mult_floor is not None else -200.0
        ),
        mash_order=mash_order,
        mash_impl_loss_db=mash_impl,
    )
    return ConstrainedNode(
        node=node, spec=spec, target_hz=target_hz, fit_quality=fit_q,
        feedback_divider_pn=(
            feedback_divider.part_number if feedback_divider is not None else None
        ),
        feedback_divider_spec=feedback_divider,
    )


def _build_dds(
    spec: DdsSpec, target_hz: float, batch: int,
    *, f_clk_hz: float | None = None,
) -> ConstrainedNode:
    f_max_practical = spec.f_out_max_hz_practical()
    if not (spec.f_min_hz <= target_hz <= f_max_practical):
        raise ComponentOutOfBandError(
            spec.part_number, target_hz, (spec.f_min_hz, f_max_practical), "F_OUT",
        )
    f_clk = float(f_clk_hz) if f_clk_hz is not None else float(spec.f_clk_max_hz)
    f_clk = min(f_clk, spec.f_clk_max_hz)
    node = DDS(
        batch=batch,
        f_clk_hz=f_clk,
        f_out_hz=float(target_hz),
        accumulator_bits=int(spec.accumulator_bits),
        dac_bits=int(spec.dac_bits),
    )
    return ConstrainedNode(node=node, spec=spec, target_hz=target_hz, fit_quality="exact")


def _build_mixer(spec: MixerSpec, target_hz: float, batch: int) -> ConstrainedNode:
    # The mixer's "operating band" is the *RF* port for our purposes; LO/IF
    # are also checked but use a wider envelope.
    if not (spec.rf_min_hz <= target_hz <= spec.rf_max_hz):
        raise ComponentOutOfBandError(
            spec.part_number, target_hz, (spec.rf_min_hz, spec.rf_max_hz), "RF",
        )
    base_loss = float(spec.conversion_loss_db_typ)
    # Mixer's IIP3 -> ip_db_per_order interpretation: P_im3 = 3*P_in - 2*IIP3.
    # The LeesonMixer's ip_db_per_order approximates IIP3 - base_loss; we
    # reverse-engineer that.
    ip_per_order = max(spec.iip3_dbm_typ - base_loss, 5.0)
    node = Mixer(
        batch=batch, m_max=3, n_max=3,
        base_loss_db=base_loss,
        ip_db_per_order=ip_per_order,
    )
    return ConstrainedNode(node=node, spec=spec, target_hz=target_hz, fit_quality="approximate")


def _build_amplifier(spec: AmplifierSpec, target_hz: float, batch: int) -> ConstrainedNode:
    _check_band(spec, target_hz, "RF")
    pt = interp_gain_at(spec.gain, target_hz)
    curve = _gain_curve_tensors(spec.gain) if len(spec.gain) >= 2 else None
    node = RFAmplifier(
        batch=batch,
        gain_db=float(pt.gain_db if pt.gain_db is not None else 15.0),
        nf_db=float(pt.nf_db if pt.nf_db is not None else 3.0),
        iip3_dbm=float(pt.iip3_dbm if pt.iip3_dbm is not None else 20.0),
        p1db_dbm=float(pt.p1db_dbm if pt.p1db_dbm is not None else 10.0),
        p_sig_in_dbm=-10.0,
        curve_f_hz=curve[0] if curve else None,
        curve_gain_db=curve[1] if curve else None,
        curve_nf_db=curve[2] if curve else None,
        curve_iip3_dbm=curve[3] if curve else None,
        curve_p1db_dbm=curve[4] if curve else None,
    )
    fit_q = "approximate" if curve else "default"
    return ConstrainedNode(node=node, spec=spec, target_hz=target_hz, fit_quality=fit_q)


def _build_filter(spec: FilterSpec, target_hz: float, batch: int) -> ConstrainedNode:
    _check_band(spec, target_hz, "RF")
    if spec.filter_kind == "lpf":
        f_3db = float(spec.f_passband_high_hz)
        ftype = 0
    elif spec.filter_kind == "bpf":
        # Centre at geometric mean, 3 dB cutoff = half bandwidth.
        f_3db = float(0.5 * (spec.f_passband_high_hz - spec.f_passband_low_hz))
        ftype = 1
    else:
        raise ComponentOutOfBandError(
            spec.part_number, target_hz, (spec.f_min_hz, spec.f_max_hz),
            f"FILTER_KIND={spec.filter_kind} (only lpf/bpf supported in M14.2)",
        )
    order = int(spec.order_implied) if spec.order_implied is not None else 5
    order = min(max(order, 1), 12)
    proto = 0 if spec.ripple_db_typ < 0.05 else 1
    node = RFFilter(
        batch=batch,
        filter_type=ftype, prototype=proto, order=order,
        f_3db_hz=max(f_3db, 1.0e3),
        il_db=float(spec.insertion_loss_db_typ),
        ripple_db=float(max(spec.ripple_db_typ, 0.001)),
        p_sig_in_dbm=-10.0,
    )
    return ConstrainedNode(node=node, spec=spec, target_hz=target_hz, fit_quality="exact")


def _fit_divider_floor_flicker(
    pn_points: list[PhaseNoisePoint],
    floor_fallback_dbc: float,
) -> tuple[float, float, float, str]:
    """Fit ``(floor_dbc, flicker_dbc, corner_hz, quality)`` from a PN table.

    Convention matches :class:`IntegerDivider`: at ``f = f_corner`` the
    1/f term equals the floor (``flicker_dbc ≈ floor_dbc``).  Corner is
    taken as the highest offset still ≥ 3 dB above the high-offset floor.
    """
    if not pn_points:
        return float(floor_fallback_dbc), float(floor_fallback_dbc), 0.0, "default"
    pts = sorted(pn_points, key=lambda p: float(p.offset_hz))
    # Floor: median of the upper half of the curve (high offsets).
    hi = pts[max(len(pts) // 2, 1):]
    floor_dbc = float(sorted(float(p.pn_dbc_hz) for p in hi)[len(hi) // 2])
    floor_lin = 10.0 ** (floor_dbc / 10.0)
    corner = 0.0
    for p in reversed(pts):
        if 10.0 ** (float(p.pn_dbc_hz) / 10.0) >= floor_lin * 2.0:
            corner = float(p.offset_hz)
            break
    if corner <= 0.0:
        return floor_dbc, floor_dbc, 0.0, "floor_only"
    return floor_dbc, floor_dbc, corner, "approximate"


def _build_divider(
    spec: DividerSpec, target_hz: float, batch: int,
    *, divide_ratio: int | None = None,
) -> ConstrainedNode:
    if target_hz > spec.f_in_max_hz:
        raise ComponentOutOfBandError(
            spec.part_number, target_hz, (0.0, spec.f_in_max_hz), "F_IN",
        )
    n = int(divide_ratio) if divide_ratio is not None else int(spec.divide_ratios[0])
    if n not in spec.divide_ratios:
        raise ValueError(
            f"{spec.part_number}: divide ratio {n} not in legal set "
            f"{spec.divide_ratios}"
        )
    floor_dbc = float(spec.additive_pn_floor_dbc_hz)
    flick_dbc = getattr(spec, "additive_pn_flicker_dbc_hz", None)
    corner = getattr(spec, "additive_pn_corner_hz", None)
    fit_q = "exact"
    pn_pts = list(getattr(spec, "phase_noise", None) or [])
    if (flick_dbc is None or corner is None) and pn_pts:
        floor_dbc, flick_dbc, corner, fit_q = _fit_divider_floor_flicker(
            pn_pts, floor_dbc,
        )
    # Flicker disabled unless both amplitude and corner are present.
    if flick_dbc is None or corner is None or float(corner) <= 0.0:
        node = IntegerDivider(
            batch=batch, n_div=n, floor_dbc_hz=floor_dbc, f_corner_hz=0.0,
        )
    else:
        node = IntegerDivider(
            batch=batch, n_div=n,
            floor_dbc_hz=floor_dbc,
            flicker_dbc_hz=float(flick_dbc),
            f_corner_hz=float(corner),
        )
    return ConstrainedNode(
        node=node, spec=spec, target_hz=target_hz, fit_quality=fit_q,
    )


def _build_multiplier(
    spec: MultiplierSpec, target_hz: float, batch: int,
    harmonic_order: int | None = None,
) -> ConstrainedNode:
    """Build a multiplier pinned to ``target_hz`` as the *output* carrier.

    Datasheet ``f_min_hz`` / ``f_max_hz`` refer to the input band; the
    factory checks ``target_hz / N`` lies inside that envelope.

    For ``topology == "harmonic_generator"`` (SRD / NLTL comb) the
    caller selects which comb line to use via ``harmonic_order``; any
    order from 2 up to ``harmonic_order_max`` is legal as long as the
    line lands below ``f_out_max_hz``.
    """
    if spec.topology == "harmonic_generator":
        n = int(harmonic_order or spec.multiplication_factor)
        max_n = int(spec.harmonic_order_max or spec.multiplication_factor)
        if not (2 <= n <= max_n):
            raise ComponentOutOfBandError(
                spec.part_number, float(n), (2.0, float(max_n)), "HARMONIC",
            )
        f_out_max = float(spec.f_out_max_hz or spec.f_max_hz * max_n)
        if float(target_hz) > f_out_max:
            raise ComponentOutOfBandError(
                spec.part_number, float(target_hz), (0.0, f_out_max), "RF_OUT",
            )
    else:
        n = int(spec.multiplication_factor)
    f_in = float(target_hz) / float(n)
    if not (spec.f_min_hz <= f_in <= spec.f_max_hz):
        raise ComponentOutOfBandError(
            spec.part_number, f_in, (spec.f_min_hz, spec.f_max_hz), "RF_IN",
        )
    harm_sup = float(spec.harmonic_suppression_db) if spec.harmonic_suppression_db is not None else 25.0
    p_out = float(spec.output_power_dbm_typ) if spec.output_power_dbm_typ is not None else 0.0
    node = FrequencyMultiplier(
        batch=batch,
        multiplication_factor=n,
        additive_floor_dbc_hz=float(spec.additive_pn_floor_dbc_hz),
        harmonic_suppression_db=harm_sup,
        output_carrier_dbm=p_out,
    )
    return ConstrainedNode(node=node, spec=spec, target_hz=target_hz, fit_quality="exact")


def _cp_geom_ua(spec: PhaseDetectorSpec) -> float:
    lo, hi = float(spec.cp_current_min_ua), float(spec.cp_current_max_ua)
    if lo > 0.0 and hi > 0.0:
        return math.sqrt(lo * hi)
    if hi > 0.0:
        return hi * 0.5
    if lo > 0.0:
        return lo
    return 625.0


def _build_phase_detector(
    spec: PhaseDetectorSpec, target_hz: float, batch: int,
) -> ConstrainedNode:
    """Build a PFD/CP node at ``target_hz`` (= PFD reference rate)."""
    f_pfd = float(target_hz)
    _check_band(spec, f_pfd, "PFD")
    if f_pfd > spec.f_pfd_max_hz:
        raise ComponentOutOfBandError(
            spec.part_number, f_pfd, (spec.f_min_hz, spec.f_pfd_max_hz), "PFD_MAX",
        )
    cp_geom_ua = _cp_geom_ua(spec)
    k_phi = (cp_geom_ua * 1e-6) / (2.0 * math.pi)
    fom = float(spec.fom_dbc_hz) if spec.fom_dbc_hz is not None else -227.0
    flicker = float(spec.flicker_dbc_hz) if spec.flicker_dbc_hz is not None else -120.0
    node = PfdChargePump(
        batch=batch,
        fom_pfd_dbc_hz=fom,
        flicker_dbc_hz=flicker,
        f_corner_hz=10.0e3,
        k_phi_a_per_rad=k_phi,
        f_pfd_hz=f_pfd,
    )
    fit_q = "exact" if spec.fom_dbc_hz is not None else "approximate"
    return ConstrainedNode(node=node, spec=spec, target_hz=f_pfd, fit_quality=fit_q)


# ============================================================ public API


_DISPATCH: dict[str, Any] = {
    "vco":            _build_vco,
    "pll_chip":       _build_pll_chip,
    "dds":            _build_dds,
    "mixer":          _build_mixer,
    "amplifier":      _build_amplifier,
    "filter":         _build_filter,
    "divider":        _build_divider,
    "multiplier":     _build_multiplier,
    "phase_detector": _build_phase_detector,
}


def from_datasheet(
    part_id:    str | tuple[str, str] | ComponentSpec,
    target_hz:  float,
    *,
    batch:      int = 1,
    library:    ComponentLibrary | None = None,
    **extra:    Any,
) -> ConstrainedNode:
    """Materialise a real-component RFNode pinned to ``target_hz``.

    Parameters
    ----------
    part_id
        Either an already-loaded :class:`ComponentSpec`, a
        ``(category, part_number)`` tuple, or a bare ``part_number``
        (only safe when the part_number is unique across categories).
    target_hz
        The carrier the node will operate at. Used both for band
        validation and for picking the best PN / gain / SFDR sample
        from the datasheet.
    batch
        Forwarded to the underlying RFNode constructor (vectorised
        evaluation).
    library
        Optional pre-loaded library. Defaults to the bundled YAML tree.
    **extra
        Extra keyword args forwarded to the per-category builder
        (``pll_chip``: ``f_ref_hz``, ``feedback_divider`` as a
        :class:`DividerSpec` or resolvable part id;
        ``dds``: ``f_clk_hz``; ``divider``: ``divide_ratio``).

    Raises
    ------
    ComponentOutOfBandError
        If ``target_hz`` is outside the part's documented envelope.
    LibraryError
        If ``part_id`` cannot be resolved to a unique entry.
    """
    spec = _resolve_spec(part_id, library)
    fb = extra.pop("feedback_divider", None)
    if fb is not None and spec.category == "pll_chip":
        if not isinstance(fb, DividerSpec):
            # Lazy: only hit the (expensive) library load when we actually
            # need to resolve a divider part id. An eager load here made
            # every real-op instantiation re-parse all 335 YAML datasheets.
            fb = _resolve_spec(fb, library if library is not None else load_library())
        extra["feedback_divider"] = fb
    builder = _DISPATCH[spec.category]
    cn = builder(spec, float(target_hz), batch=batch, **extra)
    # Freeze the datasheet-fitted parameter values before any optimiser
    # can drift the leaf tensors (see ConstrainedNode.datasheet_params).
    try:
        cn.datasheet_params = dict(cn.node.to_dict()["params"])
    except Exception:  # noqa: BLE001
        cn.datasheet_params = None
    return cn


def _resolve_spec(
    part_id: str | tuple[str, str] | ComponentSpec,
    library: ComponentLibrary | None,
) -> ComponentSpec:
    if isinstance(part_id, ComponentSpec):
        return part_id
    lib = library if library is not None else load_library()
    if isinstance(part_id, tuple):
        category, part_number = part_id
        return lib.get(category, part_number)
    # Bare part_number: only unique if the user has been disciplined.
    matches = [s for s in lib if s.part_number == part_id]
    if not matches:
        from rfnn.components.library_loader import LibraryError
        raise LibraryError(f"no part with part_number {part_id!r} in library")
    if len(matches) > 1:
        from rfnn.components.library_loader import LibraryError
        raise LibraryError(
            f"part_number {part_id!r} ambiguous across categories "
            f"{[m.category for m in matches]}; pass (category, part_number) "
            f"to disambiguate"
        )
    return matches[0]
