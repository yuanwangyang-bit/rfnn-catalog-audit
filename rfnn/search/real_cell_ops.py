"""M14.2: real-component variants of the open-DAG cell ops.

Each ``RealXxxOp`` wraps a :class:`~rfnn.components.factory.ConstrainedNode`
so that:

* the underlying differentiable :class:`RFNode` is initialised from the
  datasheet (gain / NF / IIP3 / conversion-loss / VCO PN / ...);
* the part's frequency envelope, BOM cost, and DC power live alongside
  the node and are surfaced to the scorer (M14.2d) and the GUI (M14.3);
* the op exports a flow-graph node whose ``params`` carry the
  ``part_number`` / ``manufacturer`` / ``package`` / ``price_usd`` so a
  reviewer reading the JSON can audit the design back to the catalogue.

Why a separate file (vs. extending the abstract ops in
``cell_ops.py``):

* Keeps the search-side CellOp interface unchanged -- the open-DAG
  super-net just sees more op-pool entries with ``kind`` like
  ``"real_amp"``, ``"real_mixer"``, ``"real_pll"``;
* Keeps the rich (default-parameter) op pool fully usable when the
  user wants pure-architectural search without committing to specific
  parts -- both pools coexist via the ``use_real_parts`` flag in
  :func:`rfnn.search.cell_ops.default_rich_op_pool`.

Currently supported categories (iterate this list as we widen the
catalogue):

    amplifier       -> RealAmpOp            (1-input, carrier-preserving)
    filter          -> RealFilterOp         (1-input, carrier-preserving, LPF/BPF only)
    mixer           -> RealMixerOp          (2-input,  carrier-changing)
    dds             -> RealDDSOp            (1-input,  carrier-changing -- input = clk)
    pll_chip        -> RealPllChipOp        (1-input,  carrier-changing -- input = ref)
    multiplier      -> RealMultiplierOp     (1-input,  carrier-changing -- output = N*f_in)
    phase_detector  -> RealPhaseDetectorOp (1-input, carrier-preserving @ PFD rate)
    divider         -> RealDividerOp        (1-input,  carrier-changing -- output = f_in/N)
    (macro)         -> RealWidebandSynthOp is not added: HMC985 is an attenuator

VCO parts deliberately stay *out* of the chain pool: a standalone VCO is a
*source* (slot 0 alternative -- M14.5 territory).
"""

from __future__ import annotations

from dataclasses import replace

import torch

from rfnn.components.factory import (
    ComponentOutOfBandError,
    ConstrainedNode,
    from_datasheet,
)
from rfnn.components.library_loader import ComponentLibrary
from rfnn.components.schema import (
    AmplifierSpec,
    ComponentSpec,
    DdsSpec,
    DividerSpec,
    FilterSpec,
    MixerSpec,
    MultiplierSpec,
    PhaseDetectorSpec,
    PllChipSpec,
)
from rfnn.core.spectrum import SpectrumObject
from rfnn.io.flow_graph import NodeInstance
from rfnn.nodes.loop_motif import LoopMotif
from rfnn.search.cell_ops import CellOp
from rfnn.search.family_sim import _params


# Design knobs the search is legitimately allowed to tune on a real
# part: loop-filter components are external, the charge-pump current is
# register-programmable, integer dividers are programmable, and signal
# drive levels are operating-point choices.  Everything else in a real
# part's parameter set is device physics (noise floors, FOM, flicker
# corners, VCO Q / NF, gain, conversion loss ...) which the bilevel
# optimiser must NOT be able to "improve" beyond the datasheet -- see
# ``ConstrainedNode.datasheet_params``.
_TUNABLE_DESIGN_KEYS: frozenset[str] = frozenset({
    "n_div",
    "k_phi_a_per_rad",
    "lf_r_ohm",
    "lf_c1_f",
    "lf_c2_f",
    "p_sig_in_dbm",
    "divide_ratio",
    "f_carrier_hz",
    "vco_carrier_hz",
    "f_out_hz",
    "f_clk_hz",
    # Frequency-plan knobs resolved by the factory from the RFout target
    # (on-chip doubler / channel divider).  Kept tunable so evolution can
    # retarget a chip without the datasheet freeze reverting M/D.
    "output_mult",
    "channel_div",
    "output_mult_floor_dbc_hz",
})


def _stamp_spur_dbc(spec: SpectrumObject, dbc: float) -> SpectrumObject:
    """Raise the spur grid so its peak is at least ``dbc``.

    The export scorer reads this same number from the datasheet prior
    (comb-line suppression, or the generic multiplier / mixer floor).
    Stamping it here puts that prior on the soft spectrum, where the
    architecture step can differentiate it. A louder upstream spur is
    kept.
    """
    power = 10.0 ** (float(dbc) / 10.0)
    spurs = spec.spurs
    floor = spurs.new_full(spurs[..., :1].shape, power)
    peak = torch.maximum(spurs[..., :1], floor)
    return replace(spec, spurs=torch.cat([peak, spurs[..., 1:]], dim=-1))


def _fit_penalty_db(fit_quality: object) -> float:
    return 3.0 if str(fit_quality).lower() == "approximate" else 0.0


def _real_params(cn: ConstrainedNode, **extra: object) -> dict[str, object]:
    """Bake the runtime node's params plus the audit-trail metadata.

    Device-physics constants are pinned back to their datasheet-fitted
    snapshot (taken before any gradient step); only the explicit design
    knobs in ``_TUNABLE_DESIGN_KEYS`` keep their tuned values.  Without
    this, the bilevel optimiser can silently drift e.g. a PFD flicker
    floor 17 dB below the datasheet and the exported "real part" scores
    unphysically well against honestly-modelled injected candidates.
    """
    params: dict[str, object] = dict(_params(cn.node, **extra))
    ds = getattr(cn, "datasheet_params", None)
    if ds:
        for key, value in ds.items():
            if key in _TUNABLE_DESIGN_KEYS or key.startswith("_"):
                continue
            if key in params:
                params[key] = value
    params.update({
        "_part_number":   cn.part_number,
        "_manufacturer":  cn.manufacturer,
        "_package":       cn.package,
        "_price_usd":     cn.price_usd,
        "_power_mw":      cn.power_mw,
        "_fit_quality":   cn.fit_quality,
    })
    fb = cn.feedback_divider_spec
    if fb is not None:
        params["_feedback_divider"] = fb.part_number
        if fb.price_usd is not None:
            params["_feedback_divider_price_usd"] = float(fb.price_usd)
        params["_feedback_divider_power_mw"] = float(fb.total_power_mw_typ())
    return params


# ============================================================ 1-input, carrier-preserving


class RealAmpOp(CellOp):
    """A real LNA / driver / PA pinned to the search target."""

    n_inputs = 1
    kind     = "real_amp"

    def __init__(self, spec: AmplifierSpec, target_hz: float, batch: int = 1) -> None:
        super().__init__()
        self.constrained = from_datasheet(spec, target_hz=target_hz, batch=batch)
        # Self-register the wrapped node so its parameters appear under
        # this op's state_dict (and the bilevel optimiser sees them).
        self.amp = self.constrained.node

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.amp(specs[0])

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="RFAmplifier",
            params=_real_params(self.constrained), position=position,
        )


class RealFilterOp(CellOp):
    """A real LPF / BPF pinned to the search target."""

    n_inputs = 1
    kind     = "real_filter"

    def __init__(self, spec: FilterSpec, target_hz: float, batch: int = 1) -> None:
        super().__init__()
        self.constrained = from_datasheet(spec, target_hz=target_hz, batch=batch)
        self.filt = self.constrained.node

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.filt(specs[0])

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="RFFilter",
            params=_real_params(self.constrained), position=position,
        )


# ============================================================ 1-input, carrier-changing


class RealDDSOp(CellOp):
    """A real DDS pinned to a target output frequency (input = clock)."""

    n_inputs        = 1
    changes_carrier = True
    kind            = "real_dds"

    def __init__(self, spec: DdsSpec, target_hz: float, batch: int = 1) -> None:
        super().__init__()
        self.constrained = from_datasheet(spec, target_hz=target_hz, batch=batch)
        self.dds = self.constrained.node
        self.f_out_hz = float(target_hz)

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return torch.full_like(f_in[0], self.f_out_hz)

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        spec_clk = specs[0]
        spec_at_fout = replace(
            spec_clk,
            f_center=torch.full_like(spec_clk.f_center, self.f_out_hz),
        )
        # Datasheet NRZ/Nyquist limit, not the generic f_clk/2 hinge.
        # The clock is the upstream carrier, so a 2.4 GHz tone into an
        # AD9164 programmed to 2.4 GHz pays the alias floor.
        safety = float(getattr(self.constrained.spec, "nyquist_safety_factor", 0.5) or 0.5)
        self.dds.nyquist_ratio = safety
        # Keep the clock in the graph. ``with_clock`` detaches it, so the
        # hinge below is what the architecture step can differentiate.
        clk = spec_clk.f_center
        nyq = float(safety) * clk.abs().clamp_min(1.0)
        slack = (float(self.f_out_hz) - 0.95 * nyq).clamp_min(0.0)
        self._wired_hinge = (slack / nyq).pow(2).mean()
        with self.dds.with_clock(spec_clk.f_center):
            return self.dds(spec_at_fout)

    @property
    def input_port(self) -> str:  return "clock"
    @property
    def output_port(self) -> str: return "noise"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="DDS",
            params=_real_params(self.constrained, carrier_hz=self.f_out_hz),
            position=position,
        )


class RealMultiplierOp(CellOp):
    """A real frequency multiplier (datasheet N and PN floor).

    For SRD / NLTL comb generators (``topology == "harmonic_generator"``)
    pass ``harmonic_order`` to select which comb line the chain uses;
    the factory validates it against ``harmonic_order_max`` and
    ``f_out_max_hz``.
    """

    n_inputs        = 1
    changes_carrier = True
    kind            = "real_mult"

    def __init__(
        self, spec: MultiplierSpec, target_hz: float, batch: int = 1,
        *, harmonic_order: int | None = None,
    ) -> None:
        super().__init__()
        extra = (
            {"harmonic_order": int(harmonic_order)}
            if harmonic_order is not None else {}
        )
        self.constrained = from_datasheet(
            spec, target_hz=target_hz, batch=batch, **extra,
        )
        self.mult = self.constrained.node
        self.N = int(harmonic_order or spec.multiplication_factor)
        self.target_hz = float(target_hz)

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return f_in[0] * float(self.N)

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        out = self.mult(specs[0])
        # Match ``_estimate_real_part_spur_dbc`` for a multiplier with no
        # line-selection filter: an SRD comb's neighbours sit
        # ``harmonic_suppression_db`` down (GC100RC: 6 dB → −6 dBc), and
        # any other multiplier uses the −55 dBc prior.
        part = self.constrained.spec
        fit = _fit_penalty_db(self.constrained.fit_quality)
        if str(getattr(part, "topology", "")) == "harmonic_generator":
            sup = float(getattr(part, "harmonic_suppression_db", 6.0) or 6.0)
            return _stamp_spur_dbc(out, -sup + fit)
        return _stamp_spur_dbc(out, -55.0 + fit)

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        params = _real_params(self.constrained, carrier_hz=self.target_hz)
        if str(getattr(self.constrained.spec, "topology", "")) == "harmonic_generator":
            # Mark comb lines so the spur prior models the adjacent
            # (near-equal-power) lines instead of the doubler-style
            # "next harmonic 25 dB down" default.
            params["_comb_line_spacing_hz"] = self.target_hz / float(self.N)
        return NodeInstance(
            id=node_id, type="FrequencyMultiplier",
            params=params, position=position,
        )


class RealPhaseDetectorOp(CellOp):
    """A real PFD/CP characterised at the PLL reference (PFD) rate."""

    n_inputs        = 1
    changes_carrier = False
    kind            = "real_pfd"

    def __init__(
        self, spec: PhaseDetectorSpec, target_hz: float, batch: int = 1,
    ) -> None:
        super().__init__()
        self.constrained = from_datasheet(spec, target_hz=target_hz, batch=batch)
        self.pfd = self.constrained.node
        self.f_pfd_hz = float(target_hz)

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return f_in[0]

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.pfd(specs[0])

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        params = _real_params(self.constrained)
        params["f_pfd_hz"] = self.f_pfd_hz
        return NodeInstance(
            id=node_id, type="PfdChargePump",
            params=params, position=position,
        )


def _composite_metadata(parts: list[ConstrainedNode]) -> dict[str, object]:
    """Aggregate BOM / audit fields for multi-chip macros."""
    prices = [p.price_usd for p in parts if p.price_usd is not None]
    return {
        "_part_number":  "+".join(p.part_number for p in parts),
        "_part_numbers": [p.part_number for p in parts],
        "_manufacturer": parts[0].manufacturer if parts else "",
        "_package":      "macro",
        "_price_usd":    float(sum(prices)) if prices else None,
        "_power_mw":     float(sum(p.power_mw for p in parts)),
        "_fit_quality":  "exact" if all(p.fit_quality == "exact" for p in parts) else "approximate",
    }


class RealDividerOp(CellOp):
    """A real static prescaler (datasheet divide ratio and PN floor)."""

    n_inputs        = 1
    changes_carrier = True
    kind            = "real_div"

    def __init__(
        self,
        spec: DividerSpec,
        target_hz: float,
        divide_ratio: int,
        batch: int = 1,
    ) -> None:
        super().__init__()
        self.N = int(divide_ratio)
        self.target_hz = float(target_hz)
        f_in = self.target_hz * float(self.N)
        self.constrained = from_datasheet(
            spec, target_hz=f_in, batch=batch, divide_ratio=self.N,
        )
        self.floor_dbc_hz = float(spec.additive_pn_floor_dbc_hz)

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return f_in[0] / float(self.N)

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        spec = specs[0]
        n2 = float(self.N) ** 2
        floor_lin = 10.0 ** (self.floor_dbc_hz / 10.0)
        floor_t = spec.L_lin.new_full((spec.L_lin.shape[0], 1), floor_lin)
        l_out = spec.L_lin / n2 + floor_t
        new_center = spec.f_center / float(self.N)
        return replace(spec, L_lin=l_out, f_center=new_center)

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        params = _real_params(self.constrained)
        params["n_div"] = self.N
        params["carrier_hz"] = self.target_hz
        return NodeInstance(
            id=node_id, type="IntegerDivider",
            params=params, position=position,
        )


class RealWidebandSynthOp(CellOp):
    """ADI HMC984 + HMC983LP5E + HMC985 wideband fractional-N synthesizer macro.

    Models the published three-chip chain as a :class:`LoopMotif` with a
    ``ddsdiv:R`` feedback recipe.  PFD/CP noise comes from HMC984,
    fractional-divider floor from HMC983LP5E, and the synthesizer envelope
    from HMC985.

    Two inputs (same port convention as :class:`LoopMotifOp` for
    ``ddsdiv:R``): ``ref_in`` (primary) and ``aux_in_2`` (DDS / frac-div
    clock PSD).  If the clock input is omitted a quiet placeholder at
    ``f_ref_hz`` is synthesised so single-input smoke tests still run.
    """

    n_inputs        = 2
    changes_carrier = True
    kind            = "real_wb_synth"

    _CHAIN_PARTS = ("HMC984", "HMC983LP5E", "HMC985")

    def __init__(
        self,
        target_hz: float,
        f_ref_hz: float,
        library: ComponentLibrary,
        batch: int = 1,
    ) -> None:
        super().__init__()
        self.target_hz = float(target_hz)
        self.f_ref_hz = float(f_ref_hz)
        self.R = self.target_hz / self.f_ref_hz
        self.recipe = f"ddsdiv:{self.R:g}"

        pfd_spec = library.get("phase_detector", "HMC984")
        div_spec = library.get("divider", "HMC983LP5E")
        synth_spec = library.get("pll_chip", "HMC985")

        pfd_cn = from_datasheet(pfd_spec, target_hz=f_ref_hz, library=library, batch=batch)
        div_cn = from_datasheet(div_spec, target_hz=target_hz, library=library, batch=batch)
        synth_cn = from_datasheet(
            synth_spec, target_hz=target_hz, library=library,
            batch=batch, f_ref_hz=f_ref_hz,
        )
        self.parts: list[ConstrainedNode] = [pfd_cn, div_cn, synth_cn]

        pfd_node = pfd_cn.node
        self.motif = LoopMotif(
            recipe=self.recipe,
            batch=batch,
            vco_carrier_hz=self.target_hz,
            k_phi_a_per_rad=float(pfd_node.get_param_value("k_phi_a_per_rad")),
            pfd_fom_dbc_hz=float(pfd_node.get_param_value("fom_pfd_dbc_hz")),
            pfd_flicker_dbc_hz=float(pfd_node.get_param_value("flicker_dbc_hz")),
            dds_floor_dbc_hz=float(div_spec.additive_pn_floor_dbc_hz),
        )

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return self.motif.carrier_from_ref(f_in[0])

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        ref = specs[0]
        if len(specs) > 1:
            dds_clk = specs[1]
        else:
            dds_clk = SpectrumObject.empty(
                batch=ref.L_lin.shape[0],
                f_center=self.f_ref_hz,
                resolution=ref.resolution,
            )
        return self.motif(ref, aux_dds_clk_spec=dds_clk)

    @property
    def input_port(self) -> str:
        return "ref_in"

    @property
    def second_input_port(self) -> str:
        return "aux_in_2"

    @property
    def output_port(self) -> str:
        # The DAG executor publishes the LoopMotif spectrum on ``out``.
        # The CellOp default ``rf_out`` leaves the following node unwired,
        # and the whole seed then exports nothing.
        return "out"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        params = dict(_params(self.motif))
        params.update(_composite_metadata(self.parts))
        params["recipe"] = self.recipe
        params["carrier_hz"] = self.target_hz
        params["_chain"] = "hmc_wideband_synth"
        return NodeInstance(
            id=node_id, type="LoopMotif",
            params=params, position=position,
        )


class RealPllChipOp(CellOp):
    """A real PLL chip (with integrated VCO) pinned to the search target.

    The first input is the PLL reference. The output carrier equals
    ``N * f_ref`` where ``N`` is the divide ratio chosen at construction
    time (so the search can enumerate "the LMX2820 with N=75 hits 15 GHz
    from a 200 MHz ref" as a discrete candidate).
    """

    n_inputs        = 1
    changes_carrier = True
    kind            = "real_pll"

    def __init__(
        self, spec: PllChipSpec, target_hz: float,
        batch: int = 1, *, f_ref_hz: float = 200.0e6,
        feedback_divider: str | tuple[str, str] | DividerSpec | None = None,
    ) -> None:
        super().__init__()
        fb_kw: dict[str, object] = {}
        if feedback_divider is not None:
            fb_kw["feedback_divider"] = feedback_divider
        self.constrained = from_datasheet(
            spec, target_hz=target_hz, batch=batch, f_ref_hz=f_ref_hz, **fb_kw,
        )
        self.pll = self.constrained.node
        self.target_hz = float(target_hz)
        self.f_ref_hz = float(f_ref_hz)
        # ``self.pll.divider.N`` locks the *VCO core*; RFout may then
        # pass through an on-chip doubler (M) and/or channel divider (D).
        self.N = int(self.pll.divider.N[0].item())
        self.output_mult = max(int(round(float(
            getattr(self.pll, "output_mult", 1.0)))), 1)
        self.channel_div = max(int(round(float(
            getattr(self.pll, "channel_div", 1.0)))), 1)
        # Datasheet OSCin limit. A later slot must not treat a microwave
        # carrier as this chip's reference.
        self.f_ref_max_hz = float(spec.f_ref_max_hz)

    def _ref_gate(self, f_hz: torch.Tensor) -> torch.Tensor:
        """1 when ``f_hz`` is a legal reference, 0 when it is far above OSCin."""
        width = max(self.f_ref_max_hz * 0.05, 1.0)
        return torch.sigmoid((self.f_ref_max_hz - f_hz) / width)

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        gain = float(self.N) * float(self.output_mult) / float(self.channel_div)
        f = f_in[0]
        gate = self._ref_gate(f)
        # Illegal reference: do not multiply. The carrier stays at f_in.
        return f * (1.0 + gate * (gain - 1.0))

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        f = specs[0].f_center
        self._wired_hinge = (
            (f - self.f_ref_max_hz).clamp_min(0.0) / self.f_ref_max_hz
        ).pow(2).mean()
        # The closed-loop model is only meaningful inside OSCin. Above it,
        # pass the input spectrum through so an out-of-range reference
        # cannot dump a non-finite PLL spectrum into the soft mix.
        if float(f.detach().mean()) > self.f_ref_max_hz:
            return specs[0]
        return self.pll(specs[0])

    @property
    def input_port(self) -> str:  return "ref_in"
    @property
    def output_port(self) -> str: return "out"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="ClosedLoopPLL",
            params=_real_params(self.constrained, carrier_hz=self.target_hz),
            position=position,
        )


# ============================================================ 2-input


class RealMixerOp(CellOp):
    """A real mixer pinned to the search target (RF port)."""

    n_inputs        = 2
    changes_carrier = True
    kind            = "real_mixer"

    def __init__(self, spec: MixerSpec, target_hz: float, batch: int = 1) -> None:
        super().__init__()
        self.constrained = from_datasheet(spec, target_hz=target_hz, batch=batch)
        self.mixer = self.constrained.node

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return (f_in[0] - f_in[1]).abs()

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        lo, rf = specs[0], specs[1]
        out = self.mixer.propagate_noise(lo, rf)
        # Same naked-mixer prior the export scorer uses (−60 dBc).
        fit = _fit_penalty_db(self.constrained.fit_quality)
        return _stamp_spur_dbc(out, -60.0 + fit)

    @property
    def input_port(self) -> str:        return "lo"
    @property
    def second_input_port(self) -> str: return "rf"
    @property
    def output_port(self) -> str:       return "if_out"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="Mixer",
            params=_real_params(self.constrained), position=position,
        )


# ============================================================ pool builders


# Parts used exclusively inside multi-chip macros -- skip as standalone ops.
_MACRO_DIVIDER_PARTS = frozenset({"HMC983LP5E"})
# A mixer with an integrated LO is not a one-node synthesizer output.
_NOT_A_SYNTH_SOURCE = frozenset({"LMX8410L"})

# The YAML says "multiplier", but the datasheet (or the part's own
# description) does not support that factor and input band. Offering
# them as a 20 GHz doubler would put a mixer, a PA, a VCO, or an
# output-band number into the BOM. None of these bands contain the
# 2.4 / 10 / 14 GHz input f/N, so those pools are unchanged.
_MULTIPLIER_YAML_MISMATCH = frozenset({
    "HMC1093",      # subharmonic mixer
    "HMC1110",      # x6, output 71-86 GHz; YAML says x2
    "HMC1114",      # 2.7-3.8 GHz GaN PA
    "HMC466",       # VCO
    "HMC583",       # VCO
    "HMC584",       # VCO
    "HMC916",       # x3, output 8-16 GHz; numeric band is the output
    "SIMU125",      # description: input 8-13 GHz, output 16-26 GHz
    "SIMU125SP3B",  # description: input 8-12 GHz, output 16-24 GHz
    "SIMU126SP3B",  # description: input 10-15.5 GHz, output 20-31 GHz
})
_MAX_STANDALONE_DIVIDE_RATIOS = 16

# Highest comb line a single selection BPF can realistically isolate
# (adjacent lines sit at a fractional spacing of 1/n; beyond ~x32 no
# practical filter separates them, so higher ratios must cascade).
# Canonical value shared with the injectors in ``architecture_search``.
_MAX_SINGLE_COMB_ORDER = 32


def _spec_might_cover(
    spec: ComponentSpec,
    target_hz: float,
    *,
    pll_ref_hz: float,
    pll_n_divs: tuple[int, ...],
    carrier_rel_tol: float = 0.05,
) -> bool:
    """Cheap band pre-check before ``from_datasheet`` (M14.5d)."""
    t = float(target_hz)
    if isinstance(spec, AmplifierSpec):
        return spec.f_min_hz <= t <= spec.f_max_hz
    if isinstance(spec, FilterSpec):
        return spec.f_min_hz <= t <= spec.f_max_hz
    if isinstance(spec, MixerSpec):
        return spec.rf_min_hz <= t <= spec.rf_max_hz
    if isinstance(spec, DdsSpec):
        return spec.f_min_hz <= t <= spec.f_out_max_hz_practical()
    if isinstance(spec, MultiplierSpec):
        if str(spec.topology) == "harmonic_generator":
            # Comb generator: any line n*f_in (2 <= n <= order_max) that
            # lands on the target within tolerance counts as coverage.
            # A single selection filter cannot isolate lines beyond
            # ~x32 (adjacent-line spacing < 3 %), so cap the usable
            # order regardless of what the SRD physically produces.
            max_n = min(
                int(spec.harmonic_order_max or spec.multiplication_factor),
                _MAX_SINGLE_COMB_ORDER,
            )
            f_out_max = float(spec.f_out_max_hz or spec.f_max_hz * max_n)
            if t > f_out_max:
                return False
            for f_in_probe in (spec.f_min_hz, spec.f_max_hz):
                n = int(round(t / f_in_probe))
                if 2 <= n <= max_n and spec.f_min_hz <= t / n <= spec.f_max_hz:
                    return True
            return False
        n = int(spec.multiplication_factor)
        f_in = t / float(n)
        return spec.f_min_hz <= f_in <= spec.f_max_hz
    if isinstance(spec, PhaseDetectorSpec):
        return (
            spec.f_min_hz <= pll_ref_hz <= spec.f_max_hz
            and pll_ref_hz <= spec.f_pfd_max_hz
        )
    if isinstance(spec, DividerSpec):
        if spec.part_number in _MACRO_DIVIDER_PARTS:
            return False
        if len(spec.divide_ratios) > _MAX_STANDALONE_DIVIDE_RATIOS:
            return False
        for n in spec.divide_ratios:
            if int(n) < 2:
                continue
            f_in = t * float(n)
            if spec.f_min_hz <= f_in <= spec.f_in_max_hz:
                return True
        return False
    if isinstance(spec, PllChipSpec):
        # One catalog node has no external VCO to close the loop.
        if not spec.has_internal_vco:
            return False
        if spec.part_number in _NOT_A_SYNTH_SOURCE:
            return False
        for n in pll_n_divs:
            f_out = float(n) * pll_ref_hz
            if abs(f_out - t) / max(t, 1.0) > carrier_rel_tol:
                continue
            if not (spec.n_div_min <= n <= spec.n_div_max):
                continue
            if spec.has_internal_vco:
                if spec.f_min_hz <= f_out <= spec.f_max_hz:
                    return True
            elif spec.f_vco_min_hz <= f_out <= spec.f_vco_max_hz:
                return True
        return False
    return False


def _pll_output_hz(op: CellOp) -> float | None:
    """RF output of a constructed PLL op, or None for anything else."""
    if getattr(op, "kind", "") != "real_pll":
        return None
    return (
        float(op.N) * float(op.f_ref_hz)
        * float(op.output_mult) / float(op.channel_div)
    )


def _append_intermediate_pll_ops(
    pool: list[CellOp],
    target_hz: float,
    library: ComponentLibrary,
    batch: int,
    *,
    pll_ref_hz: float,
    carrier_rel_tol: float = 0.05,
) -> None:
    """Admit a PLL at ``f/k`` when no integrated PLL can land on ``f``.

    A one-node PLL enters the pool only when its RF output is inside the
    carrier window. Above every catalog chip that window is empty, and a
    doubler then has no oscillator that can drive it. For each catalog
    active or passive multiplier of factor ``k`` whose input band contains
    ``f/k``, add PLLs programmed to that intermediate. Skip the whole
    step when a direct PLL is already present, so the 2.4 / 10 / 14 GHz
    pools stay single-carrier.
    """
    target = float(target_hz)
    if any(
        (f_out := _pll_output_hz(op)) is not None
        and abs(f_out - target) / max(target, 1.0) <= carrier_rel_tol
        for op in pool
    ):
        return
    intermediates: set[float] = set()
    for spec in library.of_category("multiplier"):
        if not isinstance(spec, MultiplierSpec):
            continue
        if str(spec.topology) not in ("active", "passive"):
            continue
        if spec.part_number in _MULTIPLIER_YAML_MISMATCH:
            continue
        factor = int(spec.multiplication_factor)
        if factor < 2:
            continue
        f_mid = target / float(factor)
        if spec.f_min_hz <= f_mid <= spec.f_max_hz:
            intermediates.add(f_mid)
    if not intermediates:
        return
    seen = {
        (
            str(getattr(op.constrained.spec, "part_number", "")),
            int(op.N), int(op.output_mult), int(op.channel_div),
        )
        for op in pool
        if getattr(op, "kind", "") == "real_pll"
    }
    for spec in library.of_category("pll_chip"):
        if not isinstance(spec, PllChipSpec):
            continue
        if not spec.has_internal_vco:
            continue
        if spec.part_number in _NOT_A_SYNTH_SOURCE:
            continue
        for f_mid in intermediates:
            if not (spec.f_min_hz <= f_mid <= spec.f_max_hz):
                continue
            try:
                op = RealPllChipOp(
                    spec, target_hz=float(f_mid),
                    batch=batch, f_ref_hz=pll_ref_hz,
                )
            except ComponentOutOfBandError:
                continue
            f_out = _pll_output_hz(op)
            if f_out is None:
                continue
            if abs(f_out - f_mid) / max(f_mid, 1.0) > carrier_rel_tol:
                continue
            key = (spec.part_number, int(op.N), int(op.output_mult), int(op.channel_div))
            if key in seen:
                continue
            seen.add(key)
            pool.append(op)


def _append_wideband_synth_ops(
    pool: list[CellOp],
    target_hz: float,
    library: ComponentLibrary,
    batch: int,
    *,
    pll_n_divs: tuple[int, ...],
    pll_ref_hz: float,
) -> None:
    """Do not offer the HMC984+HMC983+HMC985 chain.

    HMC984 is a PFD, HMC983LP5E is a divider, and HMC985 is a
    10–40 GHz absorptive attenuator. The three parts contain no VCO,
    so the chain cannot oscillate. HMC984 and HMC983LP5E stay in the
    library under their own categories.
    """
    del pool, target_hz, library, batch, pll_n_divs, pll_ref_hz


def pll_n_divs_for_target(f_target_hz: float, f_ref_hz: float) -> tuple[int, ...]:
    """Integer N values that can land on ``f_target_hz`` from ``f_ref_hz``.

    The fixed ladder covers the historical 200 MHz examples. The extra
    ratios cover one step, an on-chip doubler, and a ×4 output path, so
    a 100 MHz reference can reach 2.4 GHz, 10 GHz, and 14 GHz.
    """
    base = {32, 75, 96, 128, 192}
    f_ref = max(float(f_ref_hz), 1.0)
    for mult in (1, 2, 4):
        n = int(round(float(f_target_hz) / (f_ref * float(mult))))
        if 2 <= n <= 512:
            base.add(n)
    return tuple(sorted(base))


def build_real_op_pool(
    target_hz: float,
    library:   ComponentLibrary,
    batch:     int = 1,
    *,
    pll_n_divs: tuple[int, ...] = (32, 75, 96, 128, 192),
    pll_ref_hz: float = 200.0e6,
) -> list[CellOp]:
    """Walk ``library`` and instantiate every real-part op that fits ``target_hz``.

    The returned list slots in next to the abstract ops produced by
    :func:`rfnn.search.cell_ops.default_rich_op_pool`. Out-of-band
    parts are silently filtered (they raise
    :class:`ComponentOutOfBandError` and we drop them).

    For PLL chips, the function tries each requested ``n_div`` and keeps
    only those that yield ``N · pll_ref_hz · M / D`` within tolerance of
    ``target_hz``, where ``M``/``D`` are the on-chip output multiplier /
    channel divider resolved by :func:`resolve_pll_rf_path` (so LMX2820
    at 15 GHz correctly uses VCO@7.5 GHz + ×2, not a fictional 15 GHz
    VCO). This produces one op per (chip, working N) pair.
    """
    pool: list[CellOp] = []

    for spec in library:
        if not _spec_might_cover(
            spec, target_hz, pll_ref_hz=pll_ref_hz, pll_n_divs=pll_n_divs,
        ):
            continue
        try:
            if isinstance(spec, AmplifierSpec):
                pool.append(RealAmpOp(spec, target_hz=target_hz, batch=batch))
            elif isinstance(spec, FilterSpec) and spec.filter_kind in ("lpf", "bpf"):
                pool.append(RealFilterOp(spec, target_hz=target_hz, batch=batch))
            elif isinstance(spec, MixerSpec):
                pool.append(RealMixerOp(spec, target_hz=target_hz, batch=batch))
            elif isinstance(spec, DdsSpec):
                pool.append(RealDDSOp(spec, target_hz=target_hz, batch=batch))
            elif isinstance(spec, PllChipSpec):
                if not spec.has_internal_vco:
                    continue
                if spec.part_number in _NOT_A_SYNTH_SOURCE:
                    continue
                # Factory resolves VCO-core N plus on-chip ×M / ÷D so
                # LMX2820 @ 15 GHz becomes N@7.5 GHz + doubler, not a
                # fictional 15 GHz VCO.  Also try the explicit N ladder
                # as alternate RFout targets for Gumbel diversity.
                m_max = max(int(getattr(spec, "output_mult_max", 1) or 1), 1)
                d_max = max(int(getattr(spec, "channel_div_max", 1) or 1), 1)
                d_opts = [1]
                d_pow = 2
                while d_pow <= d_max:
                    d_opts.append(d_pow)
                    d_pow *= 2
                candidate_targets: list[float] = [float(target_hz)]
                for n in pll_n_divs:
                    if not (spec.n_div_min <= n <= spec.n_div_max):
                        continue
                    f_vco = float(n) * pll_ref_hz
                    if spec.has_internal_vco and not (
                        spec.f_vco_min_hz <= f_vco <= spec.f_vco_max_hz
                    ):
                        continue
                    for m in range(1, m_max + 1):
                        for d in d_opts:
                            f_out = f_vco * float(m) / float(d)
                            if abs(f_out - target_hz) / max(target_hz, 1.0) <= 0.05:
                                candidate_targets.append(f_out)
                seen_n: set[tuple[int, int, int]] = set()
                for tgt in candidate_targets:
                    if not (spec.f_min_hz <= tgt <= spec.f_max_hz):
                        continue
                    try:
                        op = RealPllChipOp(
                            spec, target_hz=float(tgt),
                            batch=batch, f_ref_hz=pll_ref_hz,
                        )
                    except ComponentOutOfBandError:
                        continue
                    key = (op.N, op.output_mult, op.channel_div)
                    if key in seen_n:
                        continue
                    f_out = (float(op.N) * pll_ref_hz
                             * float(op.output_mult) / float(op.channel_div))
                    if abs(f_out - target_hz) / max(target_hz, 1.0) > 0.05:
                        continue
                    seen_n.add(key)
                    pool.append(op)
            elif isinstance(spec, MultiplierSpec):
                if spec.part_number in _MULTIPLIER_YAML_MISMATCH:
                    continue
                if str(spec.topology) == "harmonic_generator":
                    # A one-slot comb cannot meet the spur ceiling.
                    # GC100RC's adjacent lines are about 6 dB down, and
                    # the spectrum model does not let a later filter
                    # reject the stamped line. The datasheet requires
                    # that filter, so the bare comb is not a candidate.
                    sup = float(getattr(spec, "harmonic_suppression_db", 6.0) or 6.0)
                    if -sup > -65.0:
                        continue
                    # Pick the comb line closest to the target, capped at
                    # the single-filter selection limit (higher ratios
                    # need a cascade, which the injectors design).
                    max_n = min(
                        int(spec.harmonic_order_max
                            or spec.multiplication_factor),
                        _MAX_SINGLE_COMB_ORDER,
                    )
                    f_in_mid = 0.5 * (spec.f_min_hz + spec.f_max_hz)
                    n = int(round(target_hz / f_in_mid))
                    if not (2 <= n <= max_n):
                        continue
                    pool.append(RealMultiplierOp(
                        spec, target_hz=target_hz, batch=batch,
                        harmonic_order=n,
                    ))
                else:
                    pool.append(RealMultiplierOp(
                        spec, target_hz=target_hz, batch=batch))
            elif isinstance(spec, PhaseDetectorSpec):
                if not (spec.f_min_hz <= pll_ref_hz <= spec.f_max_hz):
                    continue
                if pll_ref_hz > spec.f_pfd_max_hz:
                    continue
                pool.append(
                    RealPhaseDetectorOp(spec, target_hz=pll_ref_hz, batch=batch),
                )
            elif isinstance(spec, DividerSpec):
                if spec.part_number in _MACRO_DIVIDER_PARTS:
                    continue
                if len(spec.divide_ratios) > _MAX_STANDALONE_DIVIDE_RATIOS:
                    continue
                pick_n: int | None = None
                for n in sorted(spec.divide_ratios):
                    if int(n) < 2:
                        continue
                    f_in = target_hz * float(n)
                    if f_in > spec.f_in_max_hz or f_in < spec.f_min_hz:
                        continue
                    pick_n = int(n)
                    break
                if pick_n is not None:
                    try:
                        pool.append(
                            RealDividerOp(
                                spec, target_hz=target_hz,
                                divide_ratio=pick_n, batch=batch,
                            ),
                        )
                    except ComponentOutOfBandError:
                        continue
        except ComponentOutOfBandError:
            continue                                   # part doesn't cover target

    _append_wideband_synth_ops(
        pool, target_hz, library, batch,
        pll_n_divs=pll_n_divs, pll_ref_hz=pll_ref_hz,
    )
    _append_intermediate_pll_ops(
        pool, target_hz, library, batch, pll_ref_hz=pll_ref_hz,
    )
    return pool
