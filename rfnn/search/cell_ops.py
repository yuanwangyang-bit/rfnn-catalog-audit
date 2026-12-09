"""Unified op library for the open DAG cell super-net (M13).

All cell-level candidates (carrier-preserving and carrier-changing alike)
share a single :class:`CellOp` interface so the upper-level super-net can
soft-mix them with one Gumbel-Softmax per slot. Each op exposes:

* ``n_inputs``                      -- 1 (chain), 2 (mixer / 2-in
                                       LoopMotif), or 3 (``mix:lo|
                                       ddsdiv:R`` LoopMotif)
* ``transform_carrier(f_in_list)``  -- analytical carrier transform
                                       (gradient-friendly tensor op)
* ``forward(spec_list)``            -- spectrum forward
* ``export_node(id, position)``     -- bake to a :class:`NodeInstance`,
                                       or ``None`` for identity slots

Carrier propagation under soft mixing
-------------------------------------

When K ops are mixed with weights ``w``, the mixed L_lin is
``Σ wᵢ Lᵢ`` and the **mixed carrier** is ``Σ wᵢ fᵢ`` (continuous
relaxation). After argmax discretisation the carrier matches the chosen
op exactly, so this approximation is only used during the soft training
phase to give the carrier-mismatch term a usable gradient w.r.t. the
slot's α logits.

The op library here is intentionally physics-faithful for
**carrier-changing** ops (Mult, Div, DDS, Mixer); all noise / floor
contributions reuse the existing M9.x :class:`RFNode` implementations.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from rfnn.core.spectrum import SpectrumObject
from rfnn.io.flow_graph import NodeInstance
from rfnn.nodes.amplifier import RFAmplifier
from rfnn.nodes.closed_loop_pll import ClosedLoopPLL
from rfnn.nodes.dds import DDS
from rfnn.nodes.loop_motif import LoopMotif, parse_recipe, recipe_needs_aux
from rfnn.nodes.mixer import Mixer
from rfnn.nodes.multiplier import FrequencyMultiplier
from rfnn.nodes.offset_loop_pll import OffsetLoopPLL
from rfnn.nodes.phase_shifter import PhaseShifter
from rfnn.nodes.rf_filter import RFFilter
from rfnn.search.family_sim import _params

# ============================================================ base


class CellOp(nn.Module):
    """Base class for an open-DAG cell op."""

    n_inputs:        int  = 1
    changes_carrier: bool = False
    kind:            str  = "abstract"

    def transform_carrier(
        self, f_in: list[torch.Tensor],
    ) -> torch.Tensor:
        """Carrier-out as a tensor function of carrier-in(s)."""
        return f_in[0]

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        raise NotImplementedError

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        raise NotImplementedError

    # ----------------------------------------------------- physical_loss
    # (M14.12) Aggregate the underlying RFNode constraints so the
    # super-net trainer can learn them as soft penalties.  Each CellOp
    # is a thin wrapper around 1-3 RFNode leaves (DDS, RFAmplifier,
    # LoopMotif, ...); we just sum their ``physical_loss()`` outputs.
    # Subclasses don't need to override this unless they own non-RFNode
    # state (none of the current ops do).
    #
    # Pre-M14.12 this method didn't exist and the bilevel trainers
    # therefore never penalised constraints like DDS Nyquist
    # (``f_out >= f_clk/2``) or amplifier P1dB compression.  Leaf
    # parameters were free to drift to physically impossible values
    # because nothing in ``_spec_loss`` ever pushed back.

    def physical_loss(self) -> torch.Tensor:
        loss = torch.zeros((), dtype=torch.float32)
        any_dev = next((p.device for p in self.parameters()), loss.device)
        any_dt  = next((p.dtype  for p in self.parameters()), loss.dtype)
        loss = loss.to(device=any_dev, dtype=any_dt)
        for child in self.children():
            fn = getattr(child, "physical_loss", None)
            if not callable(fn):
                continue
            try:
                term = fn()
            except Exception:  # noqa: BLE001
                continue
            if term is None:
                continue
            if torch.is_tensor(term):
                loss = loss + term.to(loss.dtype).mean()
            else:
                loss = loss + float(term)
        return loss

    @property
    def output_port(self) -> str:
        """Default output port for FlowGraph wiring after export."""
        return "rf_out"

    @property
    def input_port(self) -> str:
        """Default first-input port name."""
        return "rf_in"

    @property
    def second_input_port(self) -> str:
        """Second input for 2-input ops (mixer LO / mixer RF)."""
        return "lo_in"


# ============================================================ 1-input, carrier-preserving


class IdentityOp(CellOp):
    """No-op slot; exported as missing node."""

    n_inputs = 1
    kind     = "identity"

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return specs[0]

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return None


class AmpOp(CellOp):
    n_inputs = 1
    kind     = "amp"

    def __init__(self, batch: int = 1) -> None:
        super().__init__()
        self.amp = RFAmplifier(
            batch=batch, gain_db=15.0, nf_db=4.0,
            iip3_dbm=25.0, p1db_dbm=12.0, p_sig_in_dbm=-10.0,
        )

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.amp(specs[0])

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="RFAmplifier",
            params=_params(self.amp), position=position,
        )


class FilterOp(CellOp):
    n_inputs = 1
    kind     = "filter"

    def __init__(
        self,
        batch: int = 1,
        f_3db_hz: float | None = None,
        *,
        target_carrier_hz: float | None = None,
    ) -> None:
        """Carrier-aware lowpass filter op (M14.11-fix Bug B).

        ``f_3db_hz`` overrides the cutoff explicitly.  When omitted, the
        cutoff is derived from ``target_carrier_hz`` so the filter is
        actually in-band for the slot it lives in:

        * ``f_3db = max(1.5 * target_carrier_hz, 1.0e6)`` — 50 % headroom
          above the carrier so the 5th-order LPF passes the tone with
          minimal in-band tilt while still attenuating ≥ 2× harmonics.

        Pre-fix the constructor hard-coded ``f_3db_hz = 1.0e8`` (100 MHz)
        and the search would happily wire that 100 MHz lowpass into a
        2.4 GHz signal path — the analytical scoring chain doesn't model
        filter response, so the bug stayed invisible until physical
        export.  Pool factories now pass ``target_carrier_hz`` from the
        slot's expected operating band.
        """
        super().__init__()
        if f_3db_hz is None:
            if target_carrier_hz is None or target_carrier_hz <= 0:
                f_3db_hz = 1.0e8
            else:
                f_3db_hz = max(float(target_carrier_hz) * 1.5, 1.0e6)
        self.filt = RFFilter(
            batch=batch, filter_type=1, prototype=0, order=5,
            f_3db_hz=f_3db_hz, il_db=2.0, ripple_db=0.1, p_sig_in_dbm=-10.0,
        )

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.filt(specs[0])

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="RFFilter",
            params=_params(self.filt), position=position,
        )


class PSOp(CellOp):
    n_inputs = 1
    kind     = "ps"

    def __init__(self, batch: int = 1, bits: int = 6) -> None:
        super().__init__()
        self.ps = PhaseShifter(
            batch=batch, bits=bits, insertion_loss_db=5.0,
            sigma_phi_rms_deg=2.0, f_update_hz=1.0e3,
            f_pedestal_bw_hz=1.0e4, p_sig_in_dbm=-8.0,
        )

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.ps(specs[0])

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="PhaseShifter",
            params=_params(self.ps), position=position,
        )


# ============================================================ 1-input, carrier-changing


class MultOp(CellOp):
    """Frequency multiplier ×N (carrier scales by N)."""

    n_inputs        = 1
    changes_carrier = True
    kind            = "mult"

    def __init__(self, N: int, batch: int = 1) -> None:
        super().__init__()
        if N < 2:
            raise ValueError(f"MultOp N must be >= 2, got {N}")
        self.N = int(N)
        self.mult = FrequencyMultiplier(
            batch=batch, multiplication_factor=int(N),
            additive_floor_dbc_hz=-150.0, harmonic_suppression_db=25.0,
            output_carrier_dbm=0.0,
        )

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return f_in[0] * float(self.N)

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.mult(specs[0])

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="FrequencyMultiplier",
            params=_params(self.mult), position=position,
        )


class DivOp(CellOp):
    """Frequency divider ÷N (carrier scales by 1/N).

    Implemented analytically: divide ``f_center`` by N, scale ``L_lin``
    by ``1/N²`` (Leeson scaling for ideal divider), and add a small
    additive floor. The exported graph uses the existing PLL-feedback
    :class:`Divider` node which adds noise floor only; the carrier
    transform is encoded in the graph metadata via the source's
    ``_carrier_hz`` hint of the downstream node.
    """

    n_inputs        = 1
    changes_carrier = True
    kind            = "div"

    def __init__(self, N: int, batch: int = 1, floor_dbc_hz: float = -160.0) -> None:
        super().__init__()
        if N < 2:
            raise ValueError(f"DivOp N must be >= 2, got {N}")
        self.N = int(N)
        self.batch = int(batch)
        self.floor_dbc_hz = float(floor_dbc_hz)

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return f_in[0] / float(self.N)

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        spec = specs[0]
        N2 = float(self.N) ** 2
        floor_lin = 10.0 ** (self.floor_dbc_hz / 10.0)
        floor_t = spec.L_lin.new_full((spec.L_lin.shape[0], 1), floor_lin)
        L_out = spec.L_lin / N2 + floor_t
        new_center = spec.f_center / float(self.N)
        return replace(spec, L_lin=L_out, f_center=new_center)

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        # ``IntegerDivider`` is the registered NODE_SPEC.type_name in
        # the introspection registry; using "Divider" here would make
        # the GUI fall back to the unknown-type single-port stub
        # rendering and the node would visually collapse to a small dot.
        return NodeInstance(
            id=node_id, type="IntegerDivider",
            params={
                "_carrier_hz": 1.0,
                "n_div": int(self.N),
                "floor_dbc_hz": float(self.floor_dbc_hz),
            },
            position=position,
        )


class DDSOp(CellOp):
    """DDS retiming: input is *clock*, output is at ``f_out_hz``.

    Carrier transform: ``f_out = f_target`` (independent of clock).
    The clock PN is preserved (no 20·log10 penalty for divider-style)
    and DDS-specific DAC + truncation noise is added. Exported as a
    :class:`DDS` node with the input edge feeding ``clock`` (matches
    the DDS NodeSpec's declared port name; historically this was
    miswritten as ``clk_in`` which caused the flow-graph to silently
    drop the clock edge, see M14.4-pre bugfix).
    """

    n_inputs        = 1
    changes_carrier = True
    kind            = "dds"

    def __init__(
        self,
        f_out_hz: float,
        f_clk_default_hz: float = 1.0e9,
        dac_bits: int = 14,
        batch: int = 1,
    ) -> None:
        super().__init__()
        self.f_out_hz = float(f_out_hz)
        self.f_clk_default_hz = float(f_clk_default_hz)
        self.dds = DDS(
            batch=batch, f_clk_hz=f_clk_default_hz, f_out_hz=f_out_hz,
            accumulator_bits=48, dac_bits=int(dac_bits),
            phase_truncation_bits=18, dac_floor_extra_db=8.0,
        )

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return torch.full_like(f_in[0], float(self.f_out_hz))

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        spec_clk = specs[0]
        spec_at_fout = replace(
            spec_clk,
            f_center=torch.full_like(spec_clk.f_center, self.f_out_hz),
        )
        # ``with_clock`` detaches the clock. Record the hinge first so
        # the architecture step can still differentiate it.
        clk = spec_clk.f_center
        nyq = float(self.dds.nyquist_ratio) * clk.abs().clamp_min(1.0)
        slack = (float(self.f_out_hz) - 0.95 * nyq).clamp_min(0.0)
        self._wired_hinge = (slack / nyq).pow(2).mean()
        # M14.13-fix Bug C: hard-tie the DDS effective clock to the
        # upstream carrier.  This makes the DAC-noise floor and the
        # Nyquist hinge use the REAL clock (not whatever drift the
        # bilevel optimizer has put on ``raw_fclk``), and the
        # subsequent export captures that override too.
        with self.dds.with_clock(spec_clk.f_center):
            return self.dds(spec_at_fout)

    @property
    def input_port(self) -> str:
        return "clock"

    @property
    def output_port(self) -> str:
        return "noise"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        # If the supernet has just run forward(), the runtime override
        # is the *real* clock that the next stage will see.  Capture
        # that into the exported JSON so dds_clock_pen reads zero on
        # the produced flow_graph (and so a designer opening the JSON
        # doesn't see a spurious "f_clk_hz=1.04 GHz" when in fact the
        # upstream wiring delivers e.g. 7.2 GHz).
        #
        # M14.13-fix-redux2: ``self.f_out_hz`` is the *initial* value
        # the op was constructed with (e.g. 1200M for ``dds_1200M``),
        # NOT the leaf parameter that the bilevel θ-step has been
        # training.  Using the static init for ``_carrier_hz`` made
        # the dumped graph claim "DDS outputs 1.2 GHz" while the real
        # ``f_out_hz`` had drifted to 758 MHz -- and ``_topo_carriers``
        # downstream then trusted the stale ``_carrier_hz`` hint
        # (which it prefers over ``f_out_hz``), corrupting every
        # downstream node's analytical carrier and breaking
        # ``align_dds_clocks_inplace`` for any DDS clocked by the
        # output of another DDS.  We now read the trained leaf value
        # via the DDS's own ``f_out_hz`` property.
        try:
            real_fout_hz = float(self.dds.f_out_hz.mean())
        except (RuntimeError, ValueError):
            real_fout_hz = float(self.f_out_hz)
        params = _params(self.dds, carrier_hz=real_fout_hz)
        if self.dds._runtime_clock_hz is not None:
            try:
                params["f_clk_hz"] = float(self.dds._runtime_clock_hz.mean())
            except (RuntimeError, ValueError):
                pass
        return NodeInstance(
            id=node_id, type="DDS",
            params=params,
            position=position,
        )


# ============================================================ 2-input


class MixerOp(CellOp):
    """Mixer: combines LO + RF, output at ``|f_LO - f_RF|``.

    The first input is treated as the LO (typically the slot's primary
    predecessor in the cell chain); the second input is the RF arm
    (a Gumbel-selected earlier slot in the open-DAG super-net).
    """

    n_inputs        = 2
    changes_carrier = True
    kind            = "mixer"

    def __init__(self, batch: int = 1) -> None:
        super().__init__()
        self.mixer = Mixer(
            batch=batch, m_max=3, n_max=3,
            base_loss_db=6.0, ip_db_per_order=18.0,
        )

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return (f_in[0] - f_in[1]).abs()

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        lo, rf = specs[0], specs[1]
        # Both arms must share offsets/batch for `propagate_noise`.
        return self.mixer.propagate_noise(lo, rf)

    @property
    def input_port(self) -> str:
        return "lo"

    @property
    def second_input_port(self) -> str:
        return "rf"

    @property
    def output_port(self) -> str:
        return "if_out"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="Mixer",
            params=_params(self.mixer), position=position,
        )


# ============================================================ M13.5: PLL macro op


class PllLoopOp(CellOp):
    """Closed-loop PLL packaged as a single 1-input op (M13.5).

    The slot's primary predecessor is treated as the PLL reference;
    the op's output carrier is ``N * f_ref`` where ``N`` is the
    integer divide ratio. Internally wraps :class:`ClosedLoopPLL`,
    which solves the PFD/LF/VCO/divider closed-loop math analytically
    and substitutes the input :class:`SpectrumObject`'s ``L_lin`` for
    the open-loop reference PSD -- so the cell is composable in open
    DAGs (no feedback edge ever needs to be drawn).

    A small library of ``N_div`` choices yields the typical PLL
    multiplication ratios (8 / 16 / 32 / 64 / 96 / 128 / 192 / 256
    by default), enabling the search to discover ``ref -> PLL`` and
    ``stage -> PLL -> stage`` topologies on its own.
    """

    n_inputs        = 1
    changes_carrier = True
    kind            = "pll"

    def __init__(
        self, n_div: int = 96, batch: int = 1, *,
        nominal_vco_hz: float | None = None,
        f_ref_hint_hz: float | None = None,
    ) -> None:
        super().__init__()
        self.N = int(n_div)
        if nominal_vco_hz is None:
            # The Leeson VCO model's noise scales with ``f_carrier_hz``; if we
            # leave it pinned to a generic 1 GHz default, all PllLoopOp
            # candidates report unrealistically low VCO PN at multi-GHz output
            # carriers. Bias the nominal VCO carrier toward the expected
            # closed-loop output ``N * f_ref`` whenever the caller can hint
            # the upstream reference frequency (e.g. the spec target divided
            # by N for a PLL terminating the chain).
            if f_ref_hint_hz is not None and f_ref_hint_hz > 0:
                nominal_vco_hz = float(f_ref_hint_hz) * float(n_div)
            else:
                nominal_vco_hz = max(1.0e9, float(n_div) * 50.0e6)
        self.nominal_vco_hz = float(nominal_vco_hz)
        self.pll = ClosedLoopPLL(
            batch=batch, n_div=int(n_div),
            vco_carrier_hz=self.nominal_vco_hz,
        )

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        return f_in[0] * float(self.N)

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        return self.pll(specs[0])

    @property
    def input_port(self) -> str:
        return "ref_in"

    @property
    def output_port(self) -> str:
        return "out"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="ClosedLoopPLL",
            params=_params(self.pll, carrier_hz=self.nominal_vco_hz),
            position=position,
        )


# ============================================================ M14.6: offset-PLL macro op


class OffsetPllLoopOp(CellOp):
    """Offset-PLL (translation-loop) packaged as a 2-input op.

    Wraps :class:`rfnn.nodes.offset_loop_pll.OffsetLoopPLL`. The slot's
    primary predecessor feeds the **reference** (``ref_in``); the
    Gumbel-selected secondary predecessor feeds the **offset LO**
    (``lo_in``). Output carrier is ``f_out = f_lo + N · f_ref``.

    The "offset PLL" pattern is the canonical way to translate a clean
    low-frequency reference onto a high-frequency LO without paying the
    20·log₁₀(N) PFD-noise tax: with ``f_lo = 10 GHz`` and ``N = 20`` a
    100 MHz reference reaches 12 GHz at far lower in-loop floor than a
    plain PLL with N=120. The search needed an explicit op to discover
    this topology because the surrounding flow graph is acyclic by
    construction (the feedback edge is solved analytically inside
    :class:`OffsetLoopPLL.forward`).
    """

    n_inputs        = 2
    changes_carrier = True
    kind            = "offset_pll"

    def __init__(
        self, n_div: int = 32, batch: int = 1, *,
        nominal_vco_hz: float | None = None,
        f_target_hint_hz: float | None = None,
    ) -> None:
        super().__init__()
        self.N = int(n_div)
        if nominal_vco_hz is None:
            # Bias the Leeson VCO model to the search target so its PN
            # floor reflects the actual closed-loop output band; falls
            # back to 12 GHz which covers most mm-wave use cases.
            nominal_vco_hz = (
                float(f_target_hint_hz) if f_target_hint_hz is not None and f_target_hint_hz > 0
                else 12.0e9
            )
        self.nominal_vco_hz = float(nominal_vco_hz)
        self.opll = OffsetLoopPLL(
            batch=batch, n_div=int(n_div),
            vco_carrier_hz=self.nominal_vco_hz,
        )

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        # f_in[0] = reference, f_in[1] = LO; high-side default.
        return f_in[1] + float(self.N) * f_in[0]

    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        ref_spec, lo_spec = specs[0], specs[1]
        return self.opll(ref_spec, lo_spec)

    @property
    def input_port(self) -> str:
        return "ref_in"

    @property
    def second_input_port(self) -> str:
        return "lo_in"

    @property
    def output_port(self) -> str:
        return "out"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="OffsetLoopPLL",
            params=_params(self.opll, carrier_hz=self.nominal_vco_hz),
            position=position,
        )


# ============================================================ M14.7: LoopMotif op


class LoopMotifOp(CellOp):
    """Configurable closed-loop PLL macro packaged as a search op (M14.7).

    Wraps :class:`rfnn.nodes.loop_motif.LoopMotif`.  Each instance is
    pinned to a specific feedback-chain ``recipe``.  Port-to-input
    mapping follows the architectural role of each tensor rather than
    chain position (M14.7-fix):

    * The chain's **primary** input (the most recent upstream slot
      output, typically a high-frequency or carrier-translated signal)
      maps to ``aux_in_1`` (the offset LO) for any recipe that contains
      ``mix:lo`` -- this way the supernet can let a ``mult_24`` or
      ``loop_div_*`` slot feed the loop's mixer, which is exactly the
      "mixer-in-PLL" motif the user wants to see emerge.
    * For recipes without ``mix:lo``, ``primary`` maps to ``ref_in``
      (classic integer-N PLL: primary XO directly drives the PFD).
    * The Gumbel-mixed **second** predecessor (typically the clean
      XO / reference oscillator) maps to ``ref_in`` when the recipe
      has ``mix:lo``; otherwise it maps to ``aux_in_2`` (DDS clock)
      for ``ddsdiv:R``.
    * The **third** predecessor, if any, always maps to ``aux_in_2``
      (used for the 3-input ``mix:lo|ddsdiv:R`` recipe).

    Input count as a function of the recipe:

    * ``div:N`` / ``mult:M|div:N``       -> 1 input  (chain-style)
    * ``mix:lo|div:N`` / ``ddsdiv:R``    -> 2 inputs
    * ``mix:lo|ddsdiv:R``                -> 3 inputs

    Generalises and supersedes :class:`PllLoopOp` (``div:N`` recipes) and
    :class:`OffsetPllLoopOp` (``mix:lo|div:N`` recipes); the existing
    classes are kept for backward-compatibility loading of older search
    snapshots / op pools.
    """

    n_inputs        = 1
    changes_carrier = True
    kind            = "loop_motif"

    def __init__(
        self,
        recipe: str = "div:96",
        batch: int = 1,
        *,
        nominal_vco_hz: float | None = None,
        f_ref_hint_hz: float | None = None,
        f_target_hint_hz: float | None = None,
    ) -> None:
        super().__init__()
        self.recipe = str(recipe)
        needs_lo, needs_dds = recipe_needs_aux(self.recipe)
        self._needs_lo = bool(needs_lo)
        self._needs_dds = bool(needs_dds)
        self.n_inputs = 1 + int(needs_lo) + int(needs_dds)

        n_eff = LoopMotif._n_eff_value(parse_recipe(self.recipe))
        if nominal_vco_hz is None:
            if f_target_hint_hz is not None and f_target_hint_hz > 0:
                nominal_vco_hz = float(f_target_hint_hz)
            elif f_ref_hint_hz is not None and f_ref_hint_hz > 0:
                nominal_vco_hz = float(f_ref_hint_hz) * float(n_eff)
            else:
                nominal_vco_hz = max(1.0e9, float(n_eff) * 50.0e6)
        self.nominal_vco_hz = float(nominal_vco_hz)
        self.motif = LoopMotif(
            recipe=self.recipe, batch=int(batch),
            vco_carrier_hz=self.nominal_vco_hz,
        )
        self._n_eff = float(n_eff)

    # ------------------------------------------------------------- carrier
    def _unpack(
        self,
        xs: list[torch.Tensor] | list[SpectrumObject],
    ) -> tuple:
        """Map slot-convention inputs ``(primary, second, [third])`` to
        ``(ref, lo, dds_clk)`` per recipe (M14.7-fix).

        See class docstring for the role-based mapping rationale.
        Returns a triple ``(ref, lo, dds_clk)`` where unused slots are
        ``None``.
        """
        primary = xs[0]
        second = xs[1] if len(xs) > 1 else None
        third = xs[2] if len(xs) > 2 else None
        if self._needs_lo and self._needs_dds:
            # 3-input: primary = LO (high-freq), second = ref, third = DDS clk
            return second, primary, third
        if self._needs_lo:
            # 2-input offset PLL: primary = LO, second = ref
            return second, primary, None
        if self._needs_dds:
            # 2-input DDS-in-loop: primary = ref (chain-style), second = DDS clk
            return primary, None, second
        # 1-input div:N / mult:M|div:N: primary = ref
        return primary, None, None

    def transform_carrier(self, f_in: list[torch.Tensor]) -> torch.Tensor:
        """Carrier transform follows the recipe.

        Uses the M14.7-fix role-based input mapping (see class docstring):
        for ``mix:lo`` recipes ``f_in[0]`` is the LO carrier coming from
        the chain's primary predecessor, ``f_in[1]`` is the reference.
        For 1-input / ``ddsdiv:R`` recipes ``f_in[0]`` stays as the
        reference.
        """
        f_ref, f_lo, f_clk = self._unpack(f_in)
        return self.motif.carrier_from_ref(f_ref, f_lo=f_lo, f_dds_clk=f_clk)

    # ------------------------------------------------------------- forward
    def forward(self, specs: list[SpectrumObject]) -> SpectrumObject:
        ref_spec, aux_lo_spec, aux_dds_clk_spec = self._unpack(specs)
        return self.motif(ref_spec, aux_lo_spec=aux_lo_spec,
                          aux_dds_clk_spec=aux_dds_clk_spec)

    # --------------------------------------------------------- port names
    @property
    def input_port(self) -> str:
        # Primary predecessor maps to the offset LO when the recipe has
        # a mixer stage, otherwise to the reference input.
        return "aux_in_1" if self._needs_lo else "ref_in"

    @property
    def second_input_port(self) -> str:
        # For mix:lo recipes the 2nd input carries the clean low-freq
        # reference; for pure ddsdiv recipes it carries the DDS clock.
        if self._needs_lo:
            return "ref_in"
        return "aux_in_2"

    @property
    def third_input_port(self) -> str:
        # Only reached for 3-input mix:lo|ddsdiv:R recipes (DDS clock).
        return "aux_in_2"

    @property
    def output_port(self) -> str:
        return "out"

    def export_node(
        self, node_id: str, position: tuple[float, float],
    ) -> NodeInstance | None:
        return NodeInstance(
            id=node_id, type="LoopMotif",
            params=_params(self.motif, carrier_hz=self.nominal_vco_hz),
            position=position,
        )


def default_loop_motif_pool(
    batch: int = 1,
    *,
    f_target_hz: float | None = None,
    div_ladder: tuple[int, ...] = (16, 32, 64, 96, 128, 192, 256),
    offset_div_ladder: tuple[int, ...] = (16, 32, 64),
    mult_div_ladder: tuple[tuple[int, int], ...] = ((2, 32), (4, 16), (8, 8)),
    dds_ratios: tuple[float, ...] | None = None,
    mixed_dds_ratios: tuple[float, ...] | None = None,
    f_ref_hint_hz: float | None = None,
) -> list[LoopMotifOp]:
    """Construct the M14.7 LoopMotif op ladder.

    The ladder mirrors the families documented in the design plan:

    * **div:N**           -- classic integer-N PLL
    * **mix:lo|div:N**    -- offset / translation loop (2-input)
    * **mult:M|div:N**    -- feedback ×M·÷N
    * **ddsdiv:R**        -- DDS-as-fractional-divider (2-input: ref + clk)
    * **mix:lo|ddsdiv:R** -- mixed offset + DDS-divider (3-input);
      included when ``mixed_dds_ratios`` is non-empty (M14.7 cont.).

    When ``f_target_hz`` is given, recipes whose closed-form ``N_eff``
    falls outside ``[N_target/8, N_target*8]`` are pruned to keep the
    Leeson VCO floor + PFD-noise tax in a sensible range; ``N_target``
    is inferred from ``f_target_hz / max(f_ref_hint_hz, 100 MHz)``.
    """
    if dds_ratios is None:
        # Pick a small fractional-divider ladder; the search can refine
        # the integer part by α-mixing across these.
        dds_ratios = (16.5, 32.5, 64.25, 128.5)
    if mixed_dds_ratios is None:
        # 3-input offset + DDS-divider hybrids (needs super-net α_pred2).
        mixed_dds_ratios = (32.25, 64.25)

    pool: list[LoopMotifOp] = []

    def _accept(n_eff: float) -> bool:
        if f_target_hz is None:
            return True
        f_ref = float(f_ref_hint_hz) if f_ref_hint_hz is not None and f_ref_hint_hz > 0 else 100.0e6
        n_target = float(f_target_hz) / f_ref
        if n_target <= 0:
            return True
        return (n_target / 8.0) <= n_eff <= (n_target * 8.0)

    def _add(recipe: str) -> None:
        n_eff = LoopMotif._n_eff_value(parse_recipe(recipe))
        if not _accept(n_eff):
            return
        pool.append(LoopMotifOp(
            recipe, batch=batch,
            f_ref_hint_hz=f_ref_hint_hz,
            f_target_hint_hz=f_target_hz,
        ))

    for n in div_ladder:
        _add(f"div:{int(n)}")
    for n in offset_div_ladder:
        _add(f"mix:lo|div:{int(n)}")
    for m, n in mult_div_ladder:
        _add(f"mult:{int(m)}|div:{int(n)}")
    for r in dds_ratios:
        _add(f"ddsdiv:{float(r)}")
    for r in mixed_dds_ratios:
        _add(f"mix:lo|ddsdiv:{float(r)}")
    return pool


# ============================================================ op-set builders


def default_carrier_preserving_ops(
    batch: int = 1, ps_bits: int = 6,
) -> list[CellOp]:
    """Op pool that does **not** change the carrier (M12.2 baseline)."""
    return [
        AmpOp(batch=batch),
        FilterOp(batch=batch),
        PSOp(batch=batch, bits=ps_bits),
        IdentityOp(),
    ]


def default_rich_op_pool(
    batch: int = 1,
    *,
    mult_ladder: tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16, 24),
    div_ladder:  tuple[int, ...] = (),
    dds_targets_hz: tuple[float, ...] = (100.0e6, 250.0e6, 1.0e9),
    include_mixer: bool = True,
    pll_ladder: tuple[int, ...] = (8, 16, 32, 64, 96, 128, 192, 256),
    pll_f_ref_hint_hz: float | None = None,
    offset_pll_ladder: tuple[int, ...] = (16, 32, 64),
    offset_pll_f_target_hint_hz: float | None = None,
    use_loop_motif: bool = True,
    loop_motif_f_target_hz: float | None = None,
    filter_target_carrier_hz: float | None = None,
) -> list[CellOp]:
    """Full M13 op pool: identity + carrier-preserving + carrier-changing.

    Returned ops are independent ``nn.Module`` instances; the cell
    super-net should wrap the returned list in an ``nn.ModuleList``.

    ``div_ladder`` is empty by default because the existing
    :class:`IntegerDivider` node is PLL-feedback-only (does not update
    ``f_center``) and has no standalone DAG dispatcher; pass an explicit
    ladder once a proper :class:`FrequencyDivider` chain node lands.

    ``pll_ladder`` enumerates integer divide ratios for the
    :class:`PllLoopOp` (M13.5). Pass ``()`` to disable PLL ops in the
    pool (useful for ablations or when the search target obviously
    doesn't need a multiplier-grade clean-up loop).

    ``offset_pll_ladder`` enumerates integer divide ratios for the
    :class:`OffsetPllLoopOp` (M14.6). Pass ``()`` to disable. The offset-
    PLL is a 2-input op (``ref`` + ``lo``); when present in the pool
    the open-DAG super-net's per-slot α_pred can route a DDS / second
    XO into ``lo_in`` to discover translation-loop architectures.
    """
    pool: list[CellOp] = [
        IdentityOp(),
        AmpOp(batch=batch),
        FilterOp(batch=batch, target_carrier_hz=filter_target_carrier_hz),
        PSOp(batch=batch),
    ]
    for n in mult_ladder:
        pool.append(MultOp(int(n), batch=batch))
    for n in div_ladder:
        pool.append(DivOp(int(n), batch=batch))
    for f in dds_targets_hz:
        pool.append(DDSOp(float(f), batch=batch))
    if include_mixer:
        pool.append(MixerOp(batch=batch))

    if use_loop_motif:
        # M14.7: LoopMotif aggregates classic ÷N PLLs, offset PLLs,
        # mult+÷N feedback, DDS-as-fractional-divider and the mixed
        # offset+DDS recipe under one configurable node.  Replaces the
        # hand-rolled PllLoopOp / OffsetPllLoopOp ladders by default.
        f_target_hz = (
            loop_motif_f_target_hz
            if loop_motif_f_target_hz is not None
            else offset_pll_f_target_hint_hz
        )
        pool.extend(default_loop_motif_pool(
            batch=batch,
            f_target_hz=f_target_hz,
            f_ref_hint_hz=pll_f_ref_hint_hz,
        ))
    else:
        for n in pll_ladder:
            pool.append(PllLoopOp(
                int(n), batch=batch, f_ref_hint_hz=pll_f_ref_hint_hz,
            ))
        for n in offset_pll_ladder:
            pool.append(OffsetPllLoopOp(
                int(n), batch=batch,
                f_target_hint_hz=offset_pll_f_target_hint_hz,
            ))
    return pool


def op_pool_kinds(pool: list[CellOp]) -> list[str]:
    """Stable label per op for export / logging.

    Ladder ops get ``mult_3``, ``div_8``, ``pll_96`` etc.; DDS gets
    ``dds_250M``.
    """
    labels: list[str] = []
    for op in pool:
        if isinstance(op, MultOp):
            labels.append(f"mult_{op.N}")
        elif isinstance(op, DivOp):
            labels.append(f"div_{op.N}")
        elif isinstance(op, LoopMotifOp):
            # Recipe is hashed into a stable, terse label by replacing
            # ``|`` and ``:`` with ``_``; e.g. ``mix:lo|div:32`` ->
            # ``loop_mix_lo_div_32``.  Useful for logging and for
            # ``topology_signature`` (M14.7 §6).
            slug = op.recipe.replace("|", "_").replace(":", "_")
            labels.append(f"loop_{slug}")
        elif isinstance(op, OffsetPllLoopOp):
            labels.append(f"opll_{op.N}")
        elif isinstance(op, PllLoopOp):
            labels.append(f"pll_{op.N}")
        elif isinstance(op, DDSOp):
            labels.append(f"dds_{int(op.f_out_hz / 1.0e6)}M")
        else:
            labels.append(op.kind)
    return labels
