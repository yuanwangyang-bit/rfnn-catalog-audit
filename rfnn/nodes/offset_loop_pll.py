"""OffsetLoopPLL: integer-N PLL with a *mixer in the feedback path*.

Classic offset-PLL / translation-loop topology:

::

       f_ref --→ PFD ←-- f_if_div = f_if / N
                  ↓
                 CP/LF
                  ↓
                 VCO ──→ f_out (RF output)
                       ↘
                        Mixer ──→ f_if = |f_out − f_lo| ──→ /N ──→ feedback
                       ↑
                     f_lo  (offset LO from another synthesiser)

At lock the PFD forces ``f_if / N = f_ref`` so

    f_out  =  f_lo  +  N · f_ref          (high-side default)

In phase-domain, linearised around the lock point:

    φ_out  =  φ_lo  +  N · φ_ref

i.e. the LO phase noise appears at the output **with unity gain
in-band** (|H|², no N² scaling), while the reference and PFD/divider
channels still carry the familiar N²·|H|² weighting. Outside loop
bandwidth the VCO's free-running PN takes over via the |1 − H|²
high-pass shape, exactly like an ordinary integer-N PLL.

This is *the* canonical reason engineers reach for an offset PLL:
multiplying a clean low-frequency reference by a large N would inflate
the PFD/CP noise floor by 20·log₁₀(N); translating with a large
``f_lo`` instead lets the loop run at low N, dramatically lowering the
in-loop floor at the cost of inheriting the LO's PN.

Implementation notes
--------------------

* Two spectrum inputs (``ref_in``, ``lo_in``); one output (``out``).
* The DAG executor dispatches it via the M14.4-pre-2 ``_dispatch_offset_pll``
  handler (it's not a pure source nor a single-input chain node).
* Internal sub-nodes: PFD/CP, LoopFilter2, LeesonVCO, IntegerDivider --
  identical to :class:`ClosedLoopPLL` -- plus a configurable mixer noise
  floor expressed in dBc/Hz (the mixer's nonlinear spur table is *not*
  modelled here; this is the steady-state PN-only macro).
* No DAG cycle is drawn: the feedback path is solved analytically inside
  ``forward()`` so the surrounding flow graph stays acyclic.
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
from rfnn.utils.units import dbc_hz_to_linear


class OffsetLoopPLL(RFNode):
    """Integer-N PLL with a feedback-path mixer (offset-PLL macro).

    Two spectrum inputs:

    * ``ref_in`` -- reference phase noise PSD (treated as ``S_ref``)
    * ``lo_in``  -- offset LO phase noise PSD (treated as ``S_lo``)

    One output ``out`` at carrier ``f_out = f_lo + N · f_ref``.

    The internal PFD/CP, LF, VCO, divider components are constructed
    with conservative defaults (~30 kHz loop BW, ~50° PM at build
    time); their parameters remain learnable so an outer training loop
    can refine them. The feedback mixer is modelled as an additive
    PN floor (``mixer_floor_dbc_hz``) at the IF input; its spur table
    is intentionally omitted -- this node captures the *PN* physics only.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="OffsetLoopPLL",
        category="pll",
        description=(
            "Integer-N charge-pump PLL with a feedback-path mixer. "
            "Two external spectrum inputs (reference + offset LO); one "
            "output at f_lo + N*f_ref. The LO PN appears at the output "
            "with unity in-band gain (|H|^2), enabling true translation-"
            "loop architectures the search couldn't otherwise express."
        ),
        ports=[
            PortSpec("ref_in", "noise_psd", "in",  "External reference phase noise"),
            PortSpec("lo_in",  "noise_psd", "in",  "Offset LO phase noise"),
            PortSpec("out",    "noise_psd", "out", "Closed-loop output PN at f_lo+N*f_ref"),
        ],
        params=[
            ParamSpec("n_div",          "1", 1.0, 4096.0, 64.0,
                      description="integer divide ratio N (IF-to-PFD)"),
            ParamSpec("k_phi_a_per_rad", "A/rad", 1.0e-6, 5.0e-3, 100.0e-6,
                      description="charge-pump current scaled to A/rad"),
            ParamSpec("k_vco_hz_per_v", "Hz/V", 1.0e5, 1.0e9, 5.0e6,
                      description="VCO tuning sensitivity"),
            ParamSpec("vco_carrier_hz", "Hz", 1.0e6, 1.0e11, 12.0e9,
                      description="nominal VCO carrier (= f_out at lock)"),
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
            ParamSpec("mixer_floor_dbc_hz", "dBc/Hz", -200.0, -100.0, -150.0,
                      description="feedback-mixer additive PN floor (white)"),
        ],
    )

    # ------------------------------------------------------------------ ctor

    def __init__(
        self,
        batch: int = 1,
        n_div: int = 64,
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
        mixer_floor_dbc_hz: float = -150.0,
    ) -> None:
        super().__init__()
        self._n_div_init = float(n_div)
        # f_pfd is informational (PFD CP noise scales with it); the actual
        # closed-loop math uses the input ref spectrum's f_center.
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
        )
        self.divider = IntegerDivider(
            batch=batch, n_div=int(round(n_div)),
            floor_dbc_hz=float(div_floor_dbc_hz),
        )
        # The feedback mixer is a PN-only model -- no nonlinear spur table.
        # We stash its floor as a buffer so it moves with .to() / .cuda().
        floor_lin = float(dbc_hz_to_linear(float(mixer_floor_dbc_hz)).item())
        self.register_buffer(
            "_mixer_floor_lin",
            torch.full((batch,), floor_lin),
        )

    # ------------------------------------------------------------- introspection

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
        "lf_c1_f":            ("loop_filter", "C1"),
        "lf_c2_f":            ("loop_filter", "C2"),
    }

    def get_param_value(self, name: str) -> float:
        if name in self._PARAM_DELEGATES:
            child_name, child_param = self._PARAM_DELEGATES[name]
            return getattr(self, child_name).get_param_value(child_param)
        if name == "mixer_floor_dbc_hz":
            # Convert the buffered linear value back to dBc/Hz for display.
            lin = float(self._mixer_floor_lin.detach().mean().item())
            return float(10.0 * math.log10(max(lin, 1.0e-30)))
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

    def forward(
        self,
        ref_spec: SpectrumObject,
        lo_spec: SpectrumObject,
    ) -> SpectrumObject:
        """Return the closed-loop output spectrum at ``f_out = f_lo + N · f_ref``.

        ``ref_spec.L_lin`` plays the role of ``S_ref`` (PFD reference PN);
        ``lo_spec.L_lin`` is added with **unity in-band gain** to model
        the offset LO leaking straight through the mixer-divider feedback
        path.

        M14.7: this method delegates to :class:`LoopMotif` configured as
        ``mix:lo|div:N``.  The new generic combiner gets the slightly
        cleaner mixer-noise placement (mix floor weighted by ``|H|^2``
        instead of the legacy ``N^2 |H|^2``); functional behaviour --
        the canonical *offset-PLL signature* of unity in-band LO PN gain
        and high-side carrier transform -- is preserved bit-for-bit.
        """
        from rfnn.nodes.loop_motif import LoopMotif

        n_int = int(round(float(self.divider.N.detach().mean().item())))
        motif = LoopMotif(
            recipe=f"mix:lo|div:{n_int}",
            batch=int(self.divider.N.shape[0]),
        )
        motif.pfd_cp = self.pfd_cp
        motif.loop_filter = self.loop_filter
        motif.vco = self.vco
        motif.dividers[0] = self.divider
        motif._mix_floor_lin = self._mixer_floor_lin

        return motif(ref_spec, aux_lo_spec=lo_spec)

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
