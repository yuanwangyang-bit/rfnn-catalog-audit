"""LoopMotif: configurable closed-loop PLL macro (M14.7).

The previous milestone shipped *two* hand-coded closed-loop macros
(:class:`rfnn.nodes.closed_loop_pll.ClosedLoopPLL` for plain ÷N PLLs
and :class:`rfnn.nodes.offset_loop_pll.OffsetLoopPLL` for the offset /
translation-loop topology) which the architecture search could only
"pick from".  This left a large family of frequency-synth structures
unreachable: feedback ×M·÷N, DDS-as-fractional-divider, and mixed
``mix:lo|ddsdiv:R`` recipes that real-world chip-level synthesisers do
exploit.

LoopMotif solves that by exposing a small **DSL** for the feedback
chain.  A motif is a closed-loop PLL whose feedback path is described
by a string of stages separated by ``"|"``:

* ``div:N``    -- integer ÷N divider
* ``mix:lo``   -- mixer (consumes ``aux_in_1`` as the LO)
* ``mult:M``   -- frequency ×M multiplier
* ``ddsdiv:R`` -- DDS-as-fractional-divider (consumes ``aux_in_2`` as
  the DDS clock; ``R`` may be fractional)

Stages are written in **VCO-output → PFD-compare** order.  Examples:

* ``div:96``                : classic integer-N PLL, ``f_out = 96·f_ref``
* ``mix:lo|div:32``         : offset PLL,             ``f_out = f_lo + 32·f_ref``
* ``mult:2|div:64``         : feedback frequency doubler,
                              ``f_out = 32·f_ref``
* ``ddsdiv:128.5``          : DDS-as-fractional-divider,
                              ``f_out = 128.5·f_ref``
* ``mix:lo|ddsdiv:64.25``   : mixed offset + DDS-divider hybrid

Every stage exposes three closed-form quantities:

1. ``g_phase`` -- small-signal phase gain from the stage's input port
   (RF / VCO side) to its output port (toward the PFD).
2. ``noise_psd_lin(offsets)`` -- the additive noise the stage injects
   at its **own** output port (rad²/Hz).
3. ``carrier_inverse(f, ...)`` -- given the carrier on the stage's
   PFD-side output, return the carrier on its RF/VCO-side input
   (this is what we walk in reverse to derive ``f_out`` from
   ``f_ref``).

The cumulative product of the per-stage ``g_phase`` is ``1 / N_eff``
where ``N_eff`` plays the same role as the divider ratio in the
classic Type-II loop.  External LO / clock noise injected on
``aux_in_1`` / ``aux_in_2`` is folded into the generic noise combiner
via the appropriate downstream-stage gain (see
:func:`rfnn.physics.noise_combine.combine_pll_noise_generic` for the
underlying math).

Backward compatibility
----------------------

* :class:`rfnn.nodes.closed_loop_pll.ClosedLoopPLL` and
  :class:`rfnn.nodes.offset_loop_pll.OffsetLoopPLL` keep their public
  surface (NodeSpec, ports, params) so old FlowGraphs deserialise
  exactly as before; ``ClosedLoopPLL.forward`` now delegates to a
  hidden ``LoopMotif("div:N")`` instance which produces bit-identical
  PN to the legacy ``combine_pll_noise`` path.
* New search ops (:class:`rfnn.search.loop_motif_op.LoopMotifOp`) and
  the DAG executor (``_dispatch_loop_motif``) work directly with
  ``LoopMotif`` so emergent recipes like ``mult:M|div:N`` and
  ``ddsdiv:R`` become reachable from the search.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject
from rfnn.nodes.divider import IntegerDivider
from rfnn.nodes.loop_filter import LoopFilter2
from rfnn.nodes.pfd_cp import PfdChargePump
from rfnn.nodes.vco import LeesonVCO
from rfnn.physics.noise_combine import (
    combine_pll_noise_generic,
    lf_thermal_psd_lin,
)
from rfnn.physics.stability import (
    closed_loop_responses,
    crossover_and_phase_margin,
    open_loop,
    phase_margin_penalty,
)
from rfnn.utils.units import dbc_hz_to_linear

# ---------------------------------------------------------------- recipe DSL

#: Grammar version of the feedback-recipe DSL (TC1, plan S6.1).
#: * 1.0 -- implicit legacy grammar: {div:N, mix:lo, mult:M, ddsdiv:R},
#:   mixer sideband always high-side (sum).
#: * 1.1 -- adds an explicit mixer sideband symbol: ``mix:lo+`` (sum)
#:   and ``mix:lo-`` (difference).  ``mix:lo`` remains a v1.0-compatible
#:   alias for ``mix:lo+``.  Strictly additive: every v1.0 recipe parses
#:   identically under v1.1.
#: See docs/LOOP_MOTIF_GRAMMAR.md for the normative specification.
GRAMMAR_VERSION = "1.1"

VALID_KINDS = ("div", "mix", "mult", "ddsdiv")

#: Grammar-role classification of the recipe DSL symbols (TC1).  The
#: stage kinds are all *transforms* on the feedback path; the loop's
#: sources and terminal live on the LoopMotif node itself.
STAGE_ROLES = {
    # sources (carriers + PSDs entering the loop)
    "ref_in":   "source",     # PFD compare reference
    "aux_in_1": "source",     # offset LO (consumed by mix:lo)
    "aux_in_2": "source",     # DDS clock (consumed by ddsdiv:R)
    # feedback-path transforms (VCO-output -> PFD-compare order)
    "div":      "transform",
    "mix":      "transform",
    "mult":     "transform",
    "ddsdiv":   "transform",
    # the chain as a whole closes the loop at the PFD
    "chain":    "feedback",
    # terminal (the loop's single output carrier)
    "out":      "terminal",
}


@dataclass(frozen=True)
class StageSpec:
    """Parsed single stage of a feedback recipe.

    ``arg`` semantics:

    * ``div`` / ``mult`` -- integer (stored as float for tensor compat).
    * ``ddsdiv``         -- float ratio (>= 1).
    * ``mix``            -- the literal token after ``mix:`` with any
                            sideband suffix stripped (only ``"lo"`` is
                            recognised today; reserved for future
                            extensions like ``mix:rf2``).

    ``sideband`` (grammar v1.1, meaningful for ``mix`` only):

    * ``"+"`` -- high-side / sum: walking PFD->VCO the carrier is
      ``f_vco = f_pfd_side + f_lo`` (legacy behaviour, default).
    * ``"-"`` -- low-side / difference: ``f_vco = f_lo - f_pfd_side``.

    The symbol is preserved verbatim; it is never collapsed into an
    absolute value (plan S6.1: keep sum/difference symbolic so TC3 can
    solve both branches).
    """

    kind: str
    arg: float | str
    sideband: str = "+"


def parse_recipe(recipe: str) -> tuple[StageSpec, ...]:
    """Parse a ``"a:x|b:y"`` recipe string into a tuple of :class:`StageSpec`.

    Raises :class:`ValueError` on malformed input.
    """
    if not isinstance(recipe, str) or not recipe.strip():
        raise ValueError(f"recipe must be a non-empty string, got {recipe!r}")
    out: list[StageSpec] = []
    for token in recipe.split("|"):
        tok = token.strip()
        if not tok:
            raise ValueError(f"empty stage in recipe {recipe!r}")
        if ":" not in tok:
            raise ValueError(
                f"stage {tok!r} in recipe {recipe!r} must have form 'kind:arg'"
            )
        kind, _, arg = tok.partition(":")
        kind = kind.strip().lower()
        arg = arg.strip()
        if kind not in VALID_KINDS:
            raise ValueError(
                f"unknown stage kind {kind!r} in recipe {recipe!r}; "
                f"expected one of {VALID_KINDS}"
            )
        if kind == "mix":
            sideband = "+"
            if arg.endswith(("+", "-")):
                sideband = arg[-1]
                arg = arg[:-1]
            if arg != "lo":
                raise ValueError(
                    f"mix stage only supports 'lo' (got {arg!r}); see "
                    "future-roadmap for additional mix sources"
                )
            out.append(StageSpec(kind, "lo", sideband))
        elif kind in ("div", "mult"):
            try:
                val = float(arg)
            except ValueError as exc:
                raise ValueError(
                    f"{kind} stage needs a numeric arg, got {arg!r}"
                ) from exc
            if val < 1.0:
                raise ValueError(
                    f"{kind} stage needs arg >= 1, got {val}"
                )
            out.append(StageSpec(kind, float(val)))
        else:  # ddsdiv
            try:
                val = float(arg)
            except ValueError as exc:
                raise ValueError(
                    f"ddsdiv stage needs a numeric arg, got {arg!r}"
                ) from exc
            if val <= 0:
                raise ValueError(
                    f"ddsdiv stage needs arg > 0, got {val}"
                )
            out.append(StageSpec(kind, float(val)))
    return tuple(out)


def format_recipe(stages: tuple[StageSpec, ...]) -> str:
    """Serialise parsed stages back to a recipe string.

    Emits the v1.0-compatible spelling wherever possible: a high-side
    mixer renders as plain ``mix:lo`` (not ``mix:lo+``) so legacy
    strings round-trip byte-identically; only ``mix:lo-`` needs the
    v1.1 sideband suffix.  Numeric args use ``%g`` (``div:96``, not
    ``div:96.0``).
    """
    toks: list[str] = []
    for s in stages:
        if s.kind == "mix":
            suffix = "" if s.sideband == "+" else s.sideband
            toks.append(f"mix:{s.arg}{suffix}")
        else:
            toks.append(f"{s.kind}:{float(s.arg):g}")
    return "|".join(toks)


def recipe_needs_aux(recipe: str | tuple[StageSpec, ...]) -> tuple[bool, bool]:
    """Return ``(needs_aux1_lo, needs_aux2_dds_clock)`` for a recipe.

    * ``aux_in_1`` is consumed by every ``mix:lo`` stage.
    * ``aux_in_2`` is consumed by every ``ddsdiv`` stage (DDS clock PN).
    """
    stages = recipe if isinstance(recipe, tuple) else parse_recipe(recipe)
    needs_lo = any(s.kind == "mix" for s in stages)
    needs_clk = any(s.kind == "ddsdiv" for s in stages)
    return needs_lo, needs_clk


# ---------------------------------------------------------------- node


class LoopMotif(RFNode):
    """Configurable closed-loop PLL macro (M14.7).

    Up to **three** spectrum inputs:

    * ``ref_in`` (always required) -- reference PSD at the PFD compare port
    * ``aux_in_1`` (only if recipe contains ``mix:lo``) -- offset LO PSD
    * ``aux_in_2`` (only if recipe contains ``ddsdiv:R``) -- DDS clock PSD

    One output ``out`` at carrier ``f_out`` derived from the recipe and
    the per-batch input carriers.

    Internally builds the same PFD/CP, LF, VCO sub-blocks as
    :class:`ClosedLoopPLL` plus one IntegerDivider per ``div:N`` stage and
    a small additive-floor buffer per ``mix`` / ``mult`` / ``ddsdiv``
    stage.  All sub-block parameters remain learnable.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="LoopMotif",
        category="pll",
        description=(
            "Configurable closed-loop PLL macro: feedback chain is a "
            "string of stages drawn from {div:N, mix:lo, mult:M, "
            "ddsdiv:R}. Generalises ClosedLoopPLL / OffsetLoopPLL and "
            "lets the search discover emergent loop topologies "
            "(feedback ×M·÷N, DDS-as-fractional-divider, mixed "
            "offset+DDS-divider). Up to 3 inputs (ref + LO + DDS clk)."
        ),
        ports=[
            PortSpec("ref_in",   "noise_psd", "in",
                     "External reference phase noise (PFD compare port)"),
            PortSpec("aux_in_1", "noise_psd", "in",
                     "Offset LO PSD (only used if recipe contains mix:lo)"),
            PortSpec("aux_in_2", "noise_psd", "in",
                     "DDS clock PSD (only used if recipe contains ddsdiv:R)"),
            PortSpec("out",      "noise_psd", "out",
                     "Closed-loop output PN at f_out"),
        ],
        params=[
            ParamSpec("recipe", "str", 0.0, 0.0, 0.0,
                      description="feedback-chain recipe e.g. 'mix:lo|div:32'"),
            ParamSpec("k_phi_a_per_rad", "A/rad", 1.0e-6, 5.0e-3, 100.0e-6,
                      description="charge-pump current scaled to A/rad"),
            ParamSpec("k_vco_hz_per_v", "Hz/V", 1.0e5, 1.0e9, 5.0e6,
                      description="VCO tuning sensitivity"),
            ParamSpec("vco_carrier_hz", "Hz", 1.0e6, 1.0e11, 12.0e9,
                      description="nominal VCO carrier (overridden at runtime)"),
            ParamSpec("vco_q",          "1", 5.0, 200.0, 25.0,
                      description="VCO loaded Q"),
            ParamSpec("vco_nf_db",      "dB", 0.0, 25.0, 8.0,
                      description="VCO active-stage NF"),
            ParamSpec("vco_corner_hz",  "Hz", 1.0e3, 1.0e7, 100.0e3,
                      description="VCO 1/f^3 corner"),
            ParamSpec("lf_r_ohm",       "ohm", 100.0, 1.0e6, 47.0e3,
                      description="loop filter series R"),
            ParamSpec("lf_c1_f",        "F",   1.0e-13, 1.0e-7, 100.0e-12,
                      description="LF C1 (HF bypass)"),
            ParamSpec("lf_c2_f",        "F",   1.0e-12, 1.0e-6, 2.2e-9,
                      description="LF C2 (integration)"),
            ParamSpec("div_floor_dbc_hz", "dBc/Hz", -200.0, -120.0, -155.0,
                      description="divider phase-noise floor"),
            ParamSpec("pfd_fom_dbc_hz", "dBc/Hz", -240.0, -180.0, -227.0,
                      description="PFD/CP figure-of-merit"),
            ParamSpec("pfd_flicker_dbc_hz", "dBc/Hz", -200.0, -80.0, -120.0,
                      description="PFD/CP 1/f corner amplitude"),
            ParamSpec("pfd_corner_hz",  "Hz", 1.0e2, 1.0e6, 10.0e3,
                      description="PFD/CP 1/f corner"),
            ParamSpec("f_pfd_hz", "Hz", 1.0e6, 500.0e6, 25.0e6,
                      description="PFD comparison frequency for PFD/CP noise scaling"),
            ParamSpec("mixer_floor_dbc_hz", "dBc/Hz", -200.0, -100.0, -150.0,
                      description="feedback-mixer additive PN floor (white)"),
            ParamSpec("mult_floor_dbc_hz", "dBc/Hz", -200.0, -100.0, -150.0,
                      description="feedback-multiplier additive PN floor (white)"),
            ParamSpec("dds_floor_dbc_hz", "dBc/Hz", -200.0, -100.0, -150.0,
                      description="DDS-divider additive PN floor (DAC + truncation)"),
            ParamSpec("mash_order", "1", 0.0, 4.0, 0.0, integer=True,
                      description="MASH ΣΔ order when N is fractional "
                                  "(0 = auto: order 3 if N non-integer, else off)"),
            ParamSpec("mash_impl_loss_db", "dB", -10.0, 10.0, 0.0,
                      description="ΣΔ excess-noise multiplier (0 = ideal MASH)"),
        ],
    )

    # ------------------------------------------------------------------ ctor

    def __init__(
        self,
        recipe: str = "div:96",
        batch: int = 1,
        k_phi_a_per_rad: float = 100.0e-6,
        k_vco_hz_per_v: float = 5.0e6,
        vco_carrier_hz: float = 12.0e9,
        vco_q: float = 25.0,
        vco_nf_db: float = 8.0,
        vco_corner_hz: float = 100.0e3,
        lf_r_ohm: float = 47.0e3,
        lf_c1_f: float = 100.0e-12,
        lf_c2_f: float = 2.2e-9,
        div_floor_dbc_hz: float = -155.0,
        pfd_fom_dbc_hz: float = -227.0,
        pfd_flicker_dbc_hz: float = -120.0,
        pfd_corner_hz: float = 10.0e3,
        f_pfd_hz: float | None = None,
        mixer_floor_dbc_hz: float = -150.0,
        mult_floor_dbc_hz: float = -150.0,
        dds_floor_dbc_hz: float = -150.0,
        mash_order: int = 0,
        mash_impl_loss_db: float = 0.0,
    ) -> None:
        super().__init__()
        self._recipe_str = str(recipe)
        self._stages: tuple[StageSpec, ...] = parse_recipe(self._recipe_str)
        self.batch = int(batch)
        # 0 = auto (order 3 iff N_eff is non-integer); >=1 forces that
        # MASH order whenever N_eff is fractional; negative disables.
        self._mash_order = int(mash_order)
        self._mash_impl_loss_db = float(mash_impl_loss_db)

        # Shared sub-blocks (PFD/CP, LF, VCO).  f_pfd is informational; the
        # actual closed-loop math takes the input spectrum's f_center.
        n_eff_init = self._n_eff_value(self._stages)
        if f_pfd_hz is None:
            f_pfd_eff_hz = max(float(vco_carrier_hz) / max(n_eff_init, 1.0), 1.0e3)
        else:
            f_pfd_eff_hz = max(float(f_pfd_hz), 1.0e3)

        self.pfd_cp = PfdChargePump(
            batch=batch,
            fom_pfd_dbc_hz=float(pfd_fom_dbc_hz),
            flicker_dbc_hz=float(pfd_flicker_dbc_hz),
            f_corner_hz=float(pfd_corner_hz),
            k_phi_a_per_rad=float(k_phi_a_per_rad),
            f_pfd_hz=f_pfd_eff_hz,
        )
        self.loop_filter = LoopFilter2(
            batch=batch,
            r_init=float(lf_r_ohm),
            c1_init=float(lf_c1_f),
            c2_init=float(lf_c2_f),
        )
        self.vco = LeesonVCO(
            batch=batch,
            f_carrier_hz=float(vco_carrier_hz),
            noise_figure_db=float(vco_nf_db),
            p_sig_dbm=-3.0,
            q_loaded=float(vco_q),
            f_corner_hz=float(vco_corner_hz),
            k_vco_hz_per_v=float(k_vco_hz_per_v),
        )

        # One IntegerDivider per div:N stage; gives us a real torch state
        # for the divider noise floor (and lets ``physical_loss`` and
        # ``state_dict`` round-trip cleanly).  Stored in a ModuleList in
        # the order the stage appears in the recipe.
        self.dividers = nn.ModuleList()
        # Per-stage additive-floor buffers (linear), indexed by stage position.
        floor_lin_mix = float(dbc_hz_to_linear(float(mixer_floor_dbc_hz)).item())
        floor_lin_mult = float(dbc_hz_to_linear(float(mult_floor_dbc_hz)).item())
        floor_lin_dds = float(dbc_hz_to_linear(float(dds_floor_dbc_hz)).item())
        # We keep ONE buffer per kind (motifs rarely have >1 of each); each
        # actual stage shares the same kind-level buffer to keep the
        # parameter count small.
        self.register_buffer(
            "_mix_floor_lin",
            torch.full((batch,), floor_lin_mix),
        )
        self.register_buffer(
            "_mult_floor_lin",
            torch.full((batch,), floor_lin_mult),
        )
        self.register_buffer(
            "_dds_floor_lin",
            torch.full((batch,), floor_lin_dds),
        )

        for stage in self._stages:
            if stage.kind == "div":
                self.dividers.append(IntegerDivider(
                    batch=batch, n_div=int(round(float(stage.arg))),
                    floor_dbc_hz=float(div_floor_dbc_hz),
                ))

    # ----------------------------------------------------------- introspection

    @property
    def recipe(self) -> str:
        """Return the original recipe string (for serialisation/UI)."""
        return self._recipe_str

    @property
    def stages(self) -> tuple[StageSpec, ...]:
        return self._stages

    def needs_aux_lo(self) -> bool:
        return recipe_needs_aux(self._stages)[0]

    def needs_aux_dds_clk(self) -> bool:
        return recipe_needs_aux(self._stages)[1]

    @staticmethod
    def _n_eff_value(stages: tuple[StageSpec, ...]) -> float:
        """Closed-form ``N_eff = 1 / Π g_phase`` (Python float)."""
        n = 1.0
        for s in stages:
            if s.kind == "div":
                n *= float(s.arg)
            elif s.kind == "ddsdiv":
                n *= float(s.arg)
            elif s.kind == "mult":
                n /= float(s.arg)
            elif s.kind == "mix":
                pass  # gain 1 (high-side mixer)
        if n <= 0:
            n = 1.0
        return n

    def n_eff(self, device=None, dtype=None) -> torch.Tensor:
        """Return the effective divide ratio as a ``[B]`` tensor."""
        ref_t = self.dividers[0].N if len(self.dividers) > 0 else self.vco.f_carrier
        device = device or ref_t.device
        dtype = dtype or ref_t.dtype
        # Build N_eff from the live parameters where possible (so divider
        # quant-aware learnable N still flows through), constants otherwise.
        n_t = torch.ones((self.batch,), device=device, dtype=dtype)
        div_idx = 0
        for s in self._stages:
            if s.kind == "div":
                n_t = n_t * self.dividers[div_idx].N.to(device=device, dtype=dtype)
                div_idx += 1
            elif s.kind == "ddsdiv":
                n_t = n_t * float(s.arg)
            elif s.kind == "mult":
                n_t = n_t / float(s.arg)
            elif s.kind == "mix":
                pass
        return n_t

    # ----------------------------------------------------- carrier algebra

    def carrier_from_ref(
        self,
        f_ref: torch.Tensor,
        f_lo: torch.Tensor | None = None,
        f_dds_clk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Walk the recipe in reverse to derive ``f_out`` from ``f_ref``.

        ``f_lo`` and ``f_dds_clk`` are required iff the recipe uses
        ``mix:lo`` / ``ddsdiv:R`` respectively.  ``f_dds_clk`` is currently
        only used to advance the carrier through downstream stages -- the
        DDS-divider carrier transform is exact in ratio, the clock value
        only enters via the noise model.
        """
        f = f_ref
        for s in reversed(self._stages):
            if s.kind == "div":
                f = f * float(s.arg)
            elif s.kind == "mult":
                f = f / float(s.arg)
            elif s.kind == "ddsdiv":
                f = f * float(s.arg)
            elif s.kind == "mix":
                if f_lo is None:
                    raise ValueError(
                        "carrier_from_ref needs f_lo for a mix:lo stage"
                    )
                if s.sideband == "-":
                    # low-side: f_in = f_lo - f_pfd_side (the difference
                    # symbol is preserved from the recipe, never abs()ed;
                    # a non-positive result is an invalid loop closure
                    # caught by the physics-consistency certificates).
                    f = f_lo - f
                else:
                    # high-side: f_in = f_pfd_side + f_lo
                    f = f + f_lo
        return f

    # --------------------------------------------------------- loop dynamics

    def loop_dynamics(
        self, omega: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N_eff = self.n_eff(device=omega.device, dtype=omega.dtype)
        Z = self.loop_filter.impedance(omega)
        G = open_loop(
            Z_jw=Z,
            K_phi=self.pfd_cp.k_phi,
            K_vco_rad=self.vco.K_vco_rad,
            N_div=N_eff,
            omega=omega,
        )
        H_mag2, oneH_mag2 = closed_loop_responses(G)
        return G, H_mag2, oneH_mag2, N_eff

    # ----------------------------------------------------------- forward

    def forward(
        self,
        ref_spec: SpectrumObject,
        aux_lo_spec: SpectrumObject | None = None,
        aux_dds_clk_spec: SpectrumObject | None = None,
    ) -> SpectrumObject:
        """Return the closed-loop output spectrum for this motif.

        ``ref_spec`` is mandatory.  ``aux_lo_spec`` / ``aux_dds_clk_spec``
        must be supplied iff the recipe contains a ``mix:lo`` /
        ``ddsdiv:R`` stage.
        """
        needs_lo, needs_dds = recipe_needs_aux(self._stages)
        if needs_lo and aux_lo_spec is None:
            raise ValueError(
                f"LoopMotif recipe {self._recipe_str!r} contains a mix:lo "
                "stage but aux_in_1 (LO) was not wired"
            )
        if needs_dds and aux_dds_clk_spec is None:
            raise ValueError(
                f"LoopMotif recipe {self._recipe_str!r} contains a ddsdiv "
                "stage but aux_in_2 (DDS clock) was not wired"
            )

        # Validate offset grids match between every supplied spec.
        for other in (aux_lo_spec, aux_dds_clk_spec):
            if other is None:
                continue
            if other.resolution != ref_spec.resolution:
                raise ValueError(
                    "LoopMotif.forward: every input spectrum must share the "
                    f"same offset grid (got {ref_spec.resolution} vs "
                    f"{other.resolution})"
                )

        offsets = ref_spec.offsets
        omega = 2.0 * math.pi * offsets

        _, H_mag2, oneH_mag2, N_eff = self.loop_dynamics(omega)

        # Pre-compute downstream phase gain at each stage position.  For
        # the source at stage index i, ``G_to_pfd[i]`` = product of
        # g_phase for stages i+1, i+2, ... last.
        n_stages = len(self._stages)
        device = ref_spec.L_lin.device
        dtype = ref_spec.L_lin.dtype
        dl_gain = torch.ones((self.batch, n_stages + 1), device=device, dtype=dtype)
        # dl_gain[i] is the gain from the PORT BETWEEN stage i-1 and stage i
        # to the PFD; equivalently the product of g_phase for stages i..n-1.
        # We compute right-to-left so dl_gain[n] = 1 (already at PFD), and
        # dl_gain[i] = dl_gain[i+1] * g_phase[i].
        div_lookup: list[int] = []
        running_idx = 0
        for s in self._stages:
            if s.kind == "div":
                div_lookup.append(running_idx)
                running_idx += 1
            else:
                div_lookup.append(-1)
        for i in range(n_stages - 1, -1, -1):
            s = self._stages[i]
            if s.kind == "div":
                g = (1.0 / self.dividers[div_lookup[i]].N
                     ).to(device=device, dtype=dtype)
            elif s.kind == "ddsdiv":
                g = torch.full((self.batch,), 1.0 / float(s.arg),
                               device=device, dtype=dtype)
            elif s.kind == "mult":
                g = torch.full((self.batch,), float(s.arg),
                               device=device, dtype=dtype)
            else:  # mix
                g = torch.ones((self.batch,), device=device, dtype=dtype)
            dl_gain[:, i] = dl_gain[:, i + 1] * g

        N_eff_b = N_eff.to(device=device, dtype=dtype)

        # ----- noise sources -----
        S_ref = ref_spec.L_lin                                       # [B, F]
        S_pfd = self.pfd_cp.noise_psd_lin(offsets)                   # [B, F]
        S_vco = self.vco.noise_psd_lin(offsets)                      # [B, F]
        S_lf = lf_thermal_psd_lin(
            offsets=offsets,
            r_eff=self.loop_filter.r_thermal,
            k_vco=self.vco.K_vco_hz,
        )

        # in-band sources: (S_lin, G_to_pfd_per_batch).  Reference / PFD
        # are at the PFD itself (G = dl_gain[n] = 1).
        ones = torch.ones((self.batch,), device=device, dtype=dtype)
        in_band: list[tuple[torch.Tensor, torch.Tensor]] = [
            (S_ref, ones),
            (S_pfd, ones),
        ]

        # Per-stage own-noise sources + external aux sources.
        F = offsets.numel()
        for i, s in enumerate(self._stages):
            G_self = dl_gain[:, i + 1]                               # downstream of stage i

            if s.kind == "div":
                S_div_self = self.dividers[div_lookup[i]].noise_psd_lin(offsets)
                in_band.append((S_div_self, G_self))
            elif s.kind == "mult":
                S_mult = (self._mult_floor_lin
                          .to(device=device, dtype=dtype)
                          .unsqueeze(-1)
                          .expand(self.batch, F))
                in_band.append((S_mult, G_self))
            elif s.kind == "ddsdiv":
                S_dds = (self._dds_floor_lin
                         .to(device=device, dtype=dtype)
                         .unsqueeze(-1)
                         .expand(self.batch, F))
                in_band.append((S_dds, G_self))
                # External DDS clock PN: its phase, after the DDS-divider,
                # appears at the stage's output divided by R. So at the
                # stage output port, S_clk_at_port = S_clk_in / R^2; from
                # there it propagates with G_self downstream.
                # Equivalent: total gain from clock input to PFD =
                # (1/R) * G_self.
                if aux_dds_clk_spec is not None:
                    inv_R = torch.full(
                        (self.batch,), 1.0 / float(s.arg),
                        device=device, dtype=dtype,
                    )
                    G_clk = G_self * inv_R
                    in_band.append((aux_dds_clk_spec.L_lin, G_clk))
            elif s.kind == "mix":
                S_mix = (self._mix_floor_lin
                         .to(device=device, dtype=dtype)
                         .unsqueeze(-1)
                         .expand(self.batch, F))
                in_band.append((S_mix, G_self))
                # External LO PN: enters at the mixer's IF-side output
                # with unity gain (high-side mixer).  Then propagates
                # downstream with G_self.  This produces the canonical
                # offset-PLL signature: when only ``mix:lo|div:N``,
                # G_LO = 1/N, contribution = S_lo * (1/N)^2 * N^2 *|H|^2 = S_lo*|H|^2.
                if aux_lo_spec is not None:
                    in_band.append((aux_lo_spec.L_lin, G_self))

        # Fractional-N: inject MASH ΣΔ quantization noise at the PFD
        # whenever N_eff is non-integer.  Integer-N operation (including
        # frac-capable chips locked on an integer boundary) stays silent.
        S_sd = self._sigma_delta_psd(offsets, N_eff_b, ref_spec.f_center)

        L_out = combine_pll_noise_generic(
            H_jw_mag2=H_mag2,
            one_minus_H_mag2=oneH_mag2,
            N_eff=N_eff_b,
            in_band_sources=in_band,
            S_vco=S_vco,
            S_lf_phi=S_lf,
            S_sigma_delta=S_sd,
        )

        # ----- output carrier -----
        f_lo = aux_lo_spec.f_center if aux_lo_spec is not None else None
        f_clk = aux_dds_clk_spec.f_center if aux_dds_clk_spec is not None else None
        f_out = self.carrier_from_ref(ref_spec.f_center, f_lo=f_lo, f_dds_clk=f_clk)

        # Forward spurs additively (best-effort; the canonical mixer/DDS
        # spur tables are NOT modelled here, matching the OffsetLoopPLL
        # PN-only convention).
        spurs_out = ref_spec.spurs
        if aux_lo_spec is not None:
            spurs_out = spurs_out + aux_lo_spec.spurs
        if aux_dds_clk_spec is not None:
            spurs_out = spurs_out + aux_dds_clk_spec.spurs

        return replace(ref_spec, L_lin=L_out, f_center=f_out, spurs=spurs_out)

    def _sigma_delta_psd(
        self,
        offsets: torch.Tensor,
        n_eff: torch.Tensor,
        f_pfd: torch.Tensor | float,
    ) -> torch.Tensor | None:
        """MASH ΣΔ PSD at the PFD when ``N_eff`` is fractional, else None."""
        from rfnn.physics.sigma_delta import mash_quantization_psd_lin

        n_mean = float(n_eff.detach().mean().item())
        frac = abs(n_mean - round(n_mean))
        if frac <= 1.0e-6:
            return None
        order = int(self._mash_order)
        if order < 0:
            return None
        if order == 0:
            order = 3  # auto
        if isinstance(f_pfd, torch.Tensor):
            f_pfd_t = f_pfd.to(device=n_eff.device, dtype=n_eff.dtype)
            if f_pfd_t.ndim == 0:
                f_pfd_t = f_pfd_t.expand(int(n_eff.shape[0]))
            elif f_pfd_t.shape[0] != int(n_eff.shape[0]):
                f_pfd_t = f_pfd_t.reshape(-1)[:1].expand(int(n_eff.shape[0]))
        else:
            f_pfd_t = torch.full(
                (int(n_eff.shape[0]),), float(f_pfd),
                device=n_eff.device, dtype=n_eff.dtype,
            )
        f_pfd_t = f_pfd_t.clamp_min(1.0e3)
        ideal = mash_quantization_psd_lin(
            offsets=offsets, f_pfd=f_pfd_t, order=order,
        )
        gain = 10.0 ** (float(self._mash_impl_loss_db) / 10.0)
        return ideal * gain

    # ------------------------------------------------------- physical_loss

    def physical_loss(self) -> torch.Tensor:
        device = self.pfd_cp.k_phi.device
        dtype = self.pfd_cp.k_phi.dtype
        omega = 2.0 * math.pi * torch.logspace(2, 7, 200, device=device, dtype=dtype)
        N_eff = self.n_eff(device=device, dtype=dtype)
        _, pm_rad = crossover_and_phase_margin(
            open_loop(
                Z_jw=self.loop_filter.impedance(omega),
                K_phi=self.pfd_cp.k_phi,
                K_vco_rad=self.vco.K_vco_rad,
                N_div=N_eff,
                omega=omega,
            ),
            omega,
        )
        loss = phase_margin_penalty(pm_rad, target_deg=45.0)
        for child in (self.pfd_cp, self.loop_filter, self.vco):
            loss = loss + child.physical_loss()
        for d in self.dividers:
            loss = loss + d.physical_loss()
        return loss

    # --------------------------------------------------- (de)serialisation

    def to_dict(self) -> dict:
        """Override default to_dict to embed the recipe string verbatim.

        ``ParamSpec`` doesn't natively support string parameters, so we
        emit ``recipe`` outside the numeric ``get_param_value`` path.
        """
        params: dict = {}
        for ps in type(self).NODE_SPEC.params:
            if ps.name == "recipe":
                params[ps.name] = self._recipe_str
                continue
            try:
                params[ps.name] = self.get_param_value(ps.name)
            except (AttributeError, NotImplementedError):
                continue
        return {"type": type(self).NODE_SPEC.type_name, "params": params}

    _PARAM_DELEGATES: ClassVar[dict[str, tuple[str, str]]] = {
        "k_phi_a_per_rad":    ("pfd_cp",      "k_phi_a_per_rad"),
        "pfd_fom_dbc_hz":     ("pfd_cp",      "fom_pfd_dbc_hz"),
        "pfd_flicker_dbc_hz": ("pfd_cp",      "flicker_dbc_hz"),
        "pfd_corner_hz":      ("pfd_cp",      "f_corner_hz"),
        "f_pfd_hz":           ("pfd_cp",      "f_pfd_hz"),
        "k_vco_hz_per_v":     ("vco",         "k_vco_hz_per_v"),
        "vco_carrier_hz":     ("vco",         "f_carrier_hz"),
        "vco_q":              ("vco",         "q_loaded"),
        "vco_nf_db":          ("vco",         "noise_figure_db"),
        "vco_corner_hz":      ("vco",         "f_corner_hz"),
        "lf_r_ohm":           ("loop_filter", "R"),
        "lf_c1_f":            ("loop_filter", "C1"),
        "lf_c2_f":            ("loop_filter", "C2"),
    }

    def get_param_value(self, name: str) -> float:
        if name == "recipe":
            # Numeric callers shouldn't reach here (recipe is a string);
            # fall back to a stable hash so older test paths don't crash.
            return 0.0
        if name == "mash_order":
            return float(self._mash_order)
        if name == "mash_impl_loss_db":
            return float(self._mash_impl_loss_db)
        if name == "div_floor_dbc_hz":
            if len(self.dividers) == 0:
                return -160.0
            return self.dividers[0].get_param_value("floor_dbc_hz")
        if name in ("mixer_floor_dbc_hz",
                    "mult_floor_dbc_hz",
                    "dds_floor_dbc_hz"):
            buf_attr = {
                "mixer_floor_dbc_hz": "_mix_floor_lin",
                "mult_floor_dbc_hz":  "_mult_floor_lin",
                "dds_floor_dbc_hz":   "_dds_floor_lin",
            }[name]
            lin = float(getattr(self, buf_attr).detach().mean().item())
            return float(10.0 * math.log10(max(lin, 1.0e-30)))
        if name in self._PARAM_DELEGATES:
            child_name, child_param = self._PARAM_DELEGATES[name]
            return getattr(self, child_name).get_param_value(child_param)
        return super().get_param_value(name)

    @classmethod
    def from_dict(cls, data: dict, **extra_kwargs) -> "LoopMotif":
        """Rebuild a LoopMotif from a serialised dict.

        Override ``RFNode.from_dict`` because ``ParamSpec`` only supports
        numeric ranges -- the recipe string lives in ``params["recipe"]``
        and must be threaded through unchanged.
        """
        params = dict(data.get("params", {}))
        recipe = params.pop("recipe", "div:96")
        kwargs: dict = {"recipe": str(recipe)}
        # Map remaining numeric params via the same heuristic ``RFNode.from_dict``
        # uses; we re-implement a slim version because we already special-cased
        # the recipe above and we want to avoid the type-check there.
        import inspect
        sig = inspect.signature(cls.__init__)
        accepted = set(sig.parameters.keys()) - {"self"}
        for name, value in params.items():
            if name in accepted and name not in kwargs:
                kwargs[name] = value
        kwargs.update(extra_kwargs)
        return cls(**kwargs)
