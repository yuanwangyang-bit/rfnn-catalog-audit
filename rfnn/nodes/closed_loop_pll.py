"""ClosedLoopPLL: a single-node integer-N PLL macro that **takes the
reference noise from an upstream SpectrumObject** instead of owning an
internal :class:`ReferenceOscillator`.

This is the M13.5 building block that lets the open-DAG search insert
"a complete PLL" anywhere in a chain (e.g. ``DDS -> PLL -> Mixer``,
``Mixer -> PLL -> Amp``, or even nested ``PLL -> PLL`` translation
loops). The DAG executor dispatches it as a normal chain-style node:
one ``ref_in`` spectrum input, one ``out`` spectrum output at the
closed-loop carrier ``N * f_ref``.

Internally the closed-loop physics is identical to
:class:`rfnn.nodes.integer_pll.IntegerNPLL` (loop dynamics from
:func:`rfnn.physics.stability.open_loop` /
:func:`closed_loop_responses`, additive noise summation from
:func:`rfnn.physics.noise_combine.combine_pll_noise`); we only
substitute the input spectrum's ``L_lin`` for the open-loop reference
PSD ``S_ref`` so PLLs can be cascaded with arbitrary upstream sources.
"""

from __future__ import annotations

import math
from dataclasses import replace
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
from rfnn.physics.noise_combine import combine_pll_noise, lf_thermal_psd_lin
from rfnn.physics.stability import (
    closed_loop_responses,
    crossover_and_phase_margin,
    open_loop,
    phase_margin_penalty,
)


class ClosedLoopPLL(RFNode):
    """Integer-N PLL packaged as a single chain-style node.

    Accepts one ``ref_in`` SpectrumObject (treated as the reference
    phase-noise PSD) and emits one ``out`` SpectrumObject at carrier
    ``N * f_ref`` carrying the closed-loop output PN.

    The internal PFD/CP, LF, VCO, divider components are constructed
    with conservative defaults that yield ~30 kHz loop bandwidth and
    ~50° PM at the time the node is built; their parameters remain
    learnable so an outer training loop can refine them.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="ClosedLoopPLL",
        category="pll",
        description=(
            "Integer-N charge-pump PLL macro: one external reference "
            "spectrum in, closed-loop output spectrum at N*f_ref out. "
            "Internally evaluates loop dynamics + noise combine like "
            "IntegerNPLL, but substitutes the input SpectrumObject for "
            "the open-loop reference PSD so the cell is composable in "
            "open DAGs (no feedback edge needs to be drawn)."
        ),
        ports=[
            PortSpec("ref_in", "noise_psd", "in",  "External reference phase noise"),
            PortSpec("out",    "noise_psd", "out", "Closed-loop output PN at N*f_ref"),
        ],
        params=[
            ParamSpec("n_div",          "1", 1.0, 4096.0, 96.0,
                      description="divide ratio N (may be fractional on frac-N chips)"),
            ParamSpec("mash_order", "1", 0.0, 4.0, 0.0, integer=True,
                      description="MASH ΣΔ order when N is fractional "
                                  "(0 = auto: order 3 if N non-integer)"),
            ParamSpec("mash_impl_loss_db", "dB", -10.0, 10.0, 0.0,
                      description="ΣΔ excess-noise multiplier (0 = ideal MASH)"),
            ParamSpec("k_phi_a_per_rad", "A/rad", 1.0e-6, 5.0e-3, 100.0e-6,
                      description="charge-pump current scaled to A/rad"),
            ParamSpec("k_vco_hz_per_v", "Hz/V", 1.0e5, 1.0e9, 2.0e6,
                      description="VCO tuning sensitivity"),
            ParamSpec("vco_carrier_hz", "Hz", 1.0e6, 1.0e11, 2.4e9,
                      description="nominal VCO carrier (overridden by N*f_ref at runtime)"),
            ParamSpec("vco_q",          "1", 5.0, 200.0, 20.0,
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
            ParamSpec("output_mult", "1", 1.0, 8.0, 1.0,
                      description="on-chip post-VCO RF multiplier (1=none, 2=doubler)"),
            ParamSpec("channel_div", "1", 1.0, 512.0, 1.0,
                      description="on-chip post-VCO channel/output divider"),
            ParamSpec("output_mult_floor_dbc_hz", "dBc/Hz", -220.0, -120.0, -200.0,
                      description="additive floor of the on-chip output multiplier"),
        ],
    )

    # ------------------------------------------------------------------ ctor

    def __init__(
        self,
        batch: int = 1,
        n_div: int = 96,
        k_phi_a_per_rad: float = 100.0e-6,
        k_vco_hz_per_v: float = 2.0e6,
        vco_carrier_hz: float = 2.4e9,
        vco_q: float = 20.0,
        vco_nf_db: float = 8.0,
        vco_corner_hz: float = 100.0e3,
        lf_r_ohm: float = 47.0e3,
        lf_c1_f: float = 100.0e-12,
        lf_c2_f: float = 2.2e-9,
        div_floor_dbc_hz: float = -155.0,
        pfd_fom_dbc_hz: float = -227.0,
        pfd_flicker_dbc_hz: float = -120.0,
        pfd_corner_hz: float = 10.0e3,
        vco_pn_offsets_hz: list[float] | None = None,
        vco_pn_dbc_hz: list[float] | None = None,
        output_mult: int = 1,
        channel_div: int = 1,
        output_mult_floor_dbc_hz: float = -200.0,
        mash_order: int = 0,
        mash_impl_loss_db: float = 0.0,
    ) -> None:
        super().__init__()
        self._n_div_init = float(n_div)
        self._output_mult = max(int(round(float(output_mult))), 1)
        self._channel_div = max(int(round(float(channel_div))), 1)
        self._output_mult_floor_dbc_hz = float(output_mult_floor_dbc_hz)
        self._mash_order = int(mash_order)
        self._mash_impl_loss_db = float(mash_impl_loss_db)
        # f_pfd is informational only (PFD CP noise scales with it). Pick a
        # sensible default; the actual closed-loop math uses the input
        # spectrum's f_center, not the PFD assumption.
        f_pfd_hz = max(float(vco_carrier_hz) / max(float(n_div), 1.0), 1.0e3)

        self.pfd_cp = PfdChargePump(
            batch=batch,
            fom_pfd_dbc_hz=float(pfd_fom_dbc_hz),
            flicker_dbc_hz=float(pfd_flicker_dbc_hz),
            f_corner_hz=float(pfd_corner_hz),
            k_phi_a_per_rad=float(k_phi_a_per_rad),
            f_pfd_hz=f_pfd_hz,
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
            pn_offsets_hz=vco_pn_offsets_hz,
            pn_dbc_hz=vco_pn_dbc_hz,
        )
        # Keep N as float so fractional-N chips (LMX2820 etc.) can
        # land exact RFout at a fixed crystal.  On-chip N-divider keeps
        # f_corner_hz=0 (pure floor): chip in-band PN / FOM already
        # covers divider flicker -- do not double-count.
        self.divider = IntegerDivider(
            batch=batch, n_div=float(n_div),
            floor_dbc_hz=float(div_floor_dbc_hz),
            f_corner_hz=0.0,
        )

    # ------------------------------------------------------------- introspection

    # name on us → (child, name on child)
    _PARAM_DELEGATES: ClassVar[dict[str, tuple[str, str]]] = {
        "n_div":              ("divider",     "n_div"),
        "div_floor_dbc_hz":   ("divider",     "floor_dbc_hz"),
        "k_phi_a_per_rad":    ("pfd_cp",      "k_phi_a_per_rad"),
        "pfd_fom_dbc_hz":     ("pfd_cp",      "fom_pfd_dbc_hz"),
        "pfd_flicker_dbc_hz": ("pfd_cp",      "flicker_dbc_hz"),
        "pfd_corner_hz":      ("pfd_cp",      "f_corner_hz"),
        "k_vco_hz_per_v":     ("vco",         "k_vco_hz_per_v"),
        "vco_carrier_hz":     ("vco",         "f_carrier_hz"),
        "vco_q":              ("vco",         "q_loaded"),
        "vco_nf_db":          ("vco",         "noise_figure_db"),
        "vco_corner_hz":      ("vco",         "f_corner_hz"),
        "lf_r_ohm":           ("loop_filter", "R"),
        "lf_c1_f":             ("loop_filter", "C1"),
        "lf_c2_f":             ("loop_filter", "C2"),
    }

    @property
    def output_mult(self) -> float:
        return float(self._output_mult)

    @property
    def channel_div(self) -> float:
        return float(self._channel_div)

    @property
    def output_mult_floor_dbc_hz(self) -> float:
        return float(self._output_mult_floor_dbc_hz)

    def get_param_value(self, name: str) -> float:
        if name == "mash_order":
            return float(self._mash_order)
        if name == "mash_impl_loss_db":
            return float(self._mash_impl_loss_db)
        if name == "output_mult":
            return float(self._output_mult)
        if name == "channel_div":
            return float(self._channel_div)
        if name == "output_mult_floor_dbc_hz":
            return float(self._output_mult_floor_dbc_hz)
        if name in self._PARAM_DELEGATES:
            child_name, child_param = self._PARAM_DELEGATES[name]
            return getattr(self, child_name).get_param_value(child_param)
        return super().get_param_value(name)

    # ------------------------------------------------------------------ forward

    def loop_dynamics(
        self, omega: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Z = self.loop_filter.impedance(omega)
        G = open_loop(
            Z_jw=Z,
            K_phi=self.pfd_cp.k_phi,
            K_vco_rad=self.vco.K_vco_rad,
            N_div=self.divider.N,
            omega=omega,
        )
        H_mag2, oneH_mag2 = closed_loop_responses(G)
        return G, H_mag2, oneH_mag2

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Treat ``spec.L_lin`` as the open-loop reference PSD ``S_ref``
        and return the closed-loop output spectrum at
        ``f_out = N · f_ref · M / D``.

        The loop itself always locks the *VCO core* (``f_vco = N·f_ref``).
        An on-chip post-VCO multiplier ``M`` (doubler) and/or channel
        divider ``D`` then map that core onto the RFout pin:

        * ``M > 1`` → ``L_out ← L_vco · M² + S_mult_floor``, ``f ← f·M``
        * ``D > 1`` → ``L_out ← L / D²``, ``f ← f / D``

        M14.7: the VCO-core path delegates to :class:`LoopMotif`
        configured as ``div:N``.
        """
        n_val = float(self.divider.N.detach().mean().item())
        motif = self._loop_motif_shim(n_val)
        out = motif(spec)

        m = max(int(self._output_mult), 1)
        d = max(int(self._channel_div), 1)
        if m == 1 and d == 1:
            return out

        L = out.L_lin
        f_c = out.f_center
        if m > 1:
            # Outside the loop: every radian at the VCO becomes M radians
            # at RFout (+20·log10 M) plus the doubler additive floor.
            floor_lin = 10.0 ** (float(self._output_mult_floor_dbc_hz) / 10.0)
            L = L * float(m * m) + floor_lin
            f_c = f_c * float(m)
        if d > 1:
            L = L / float(d * d)
            f_c = f_c / float(d)
        return replace(out, L_lin=L, f_center=f_c)

    def _loop_motif_shim(self, n_div: float) -> "LoopMotif":  # type: ignore[name-defined]
        """Build a LoopMotif that aliases this node's learnable sub-blocks.

        We reuse PFD/CP, LF, VCO and the existing :class:`IntegerDivider`
        instance by reaching into the freshly-constructed motif and
        re-binding its sub-modules to ours.  This keeps a single source
        of truth for parameters (so back-prop through ``forward`` updates
        the canonical attributes) while letting the motif handle the
        generic noise combine.  ``n_div`` may be fractional.
        """
        from rfnn.nodes.loop_motif import LoopMotif

        motif = LoopMotif(
            recipe=f"div:{float(n_div):.12g}",
            batch=int(self.divider.N.shape[0]),
            mash_order=int(self._mash_order),
            mash_impl_loss_db=float(self._mash_impl_loss_db),
        )
        motif.pfd_cp = self.pfd_cp
        motif.loop_filter = self.loop_filter
        motif.vco = self.vco
        # Reuse the existing divider (so its noise floor stays learnable).
        motif.dividers[0] = self.divider
        return motif

    # -------------------------------------------------------- physical loss

    def physical_loss(self) -> torch.Tensor:
        device = self.divider.N.device
        dtype = self.divider.N.dtype
        omega = 2.0 * math.pi * torch.logspace(2, 7, 200, device=device, dtype=dtype)
        _, pm_rad = crossover_and_phase_margin(
            open_loop(
                Z_jw=self.loop_filter.impedance(omega),
                K_phi=self.pfd_cp.k_phi,
                K_vco_rad=self.vco.K_vco_rad,
                N_div=self.divider.N,
                omega=omega,
            ),
            omega,
        )
        loss = phase_margin_penalty(pm_rad, target_deg=45.0)
        for child in (self.pfd_cp, self.loop_filter, self.vco, self.divider):
            loss = loss + child.physical_loss()
        return loss

    @staticmethod
    def _to_param(x: torch.Tensor) -> nn.Parameter:    # pragma: no cover
        return nn.Parameter(x.clone().detach())
