"""IntegerNPLL: top-level composer for an integer-N charge-pump PLL.

Wires together the five M1 noise sources (Reference, PFD/CP, LF, VCO, Divider)
and applies the closed-loop weighting from Guide v2 section 4.1:

    S_out = (S_ref + S_pfd + S_cp / K_phi^2) * N^2 * |H|^2     [in-band]
          + (S_vco + S_LF_R) * |1 - H|^2                       [out-of-band]
          + S_div * N^2 * |H|^2                                [feedback]

Returns a :class:`SpectrumObject` whose ``L_lin`` field is exactly that sum,
ready for plotting or for use in a downstream loss.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from rfnn.core.node import RFNode
from rfnn.core.spectrum import SpectrumObject
from rfnn.nodes.divider import IntegerDivider
from rfnn.nodes.loop_filter import LoopFilter2
from rfnn.nodes.pfd_cp import PfdChargePump
from rfnn.nodes.reference import ReferenceOscillator
from rfnn.nodes.vco import LeesonVCO
from rfnn.physics.noise_combine import combine_pll_noise, lf_thermal_psd_lin
from rfnn.physics.stability import (
    closed_loop_responses,
    crossover_and_phase_margin,
    open_loop,
    phase_margin_penalty,
)


class IntegerNPLL(RFNode):
    """Integer-N charge-pump PLL composer.

    Parameters
    ----------
    reference, pfd_cp, loop_filter, vco, divider:
        Pre-instantiated child nodes. All must share the same ``batch`` size.
    """

    def __init__(
        self,
        reference: ReferenceOscillator,
        pfd_cp: PfdChargePump,
        loop_filter: LoopFilter2,
        vco: LeesonVCO,
        divider: IntegerDivider,
    ) -> None:
        super().__init__()
        self.reference = reference
        self.pfd_cp = pfd_cp
        self.loop_filter = loop_filter
        self.vco = vco
        self.divider = divider

    # ------------------------------------------------------- factory shortcut

    @classmethod
    def adf4351_like(
        cls,
        batch: int = 1,
        f_carrier_hz: float = 2.4e9,
        f_pfd_hz: float = 10.0e6,
    ) -> IntegerNPLL:
        """Build an ADF4351-class baseline that is **stable out of the box**.

        Targets ~30 kHz loop bandwidth and ~50 deg phase margin with a
        2nd-order passive LF. Real ADF4351 evaluation boards reach those
        numbers with a 3rd-order LF and 2x larger CP current; we'll match
        that exactly in M3 once 3rd-order LF is added.
        """
        n_div = round(f_carrier_hz / f_pfd_hz)
        return cls(
            reference=ReferenceOscillator(
                batch=batch,
                floor_dbc_hz=-165.0,
                flicker_dbc_hz=-130.0,
                f_corner_hz=100.0,
            ),
            pfd_cp=PfdChargePump(
                batch=batch,
                fom_pfd_dbc_hz=-227.0,
                flicker_dbc_hz=-120.0,
                f_corner_hz=10.0e3,
                k_phi_a_per_rad=100.0e-6,    # 100 uA - keeps PLL stable
                                             # with 2nd-order LF
                f_pfd_hz=f_pfd_hz,
            ),
            loop_filter=LoopFilter2(
                batch=batch,
                r_init=47.0e3,
                c1_init=100.0e-12,           # small HF bypass cap
                c2_init=2.2e-9,              # large integration cap
            ),
            vco=LeesonVCO(
                batch=batch,
                f_carrier_hz=f_carrier_hz,
                noise_figure_db=8.0,
                p_sig_dbm=-3.0,
                q_loaded=20.0,
                f_corner_hz=100.0e3,
                k_vco_hz_per_v=2.0e6,        # 2 MHz/V (narrow-tune VCO)
            ),
            divider=IntegerDivider(batch=batch, n_div=n_div, floor_dbc_hz=-155.0),
        )

    # ----------------------------------------------------------- core compute

    def loop_dynamics(
        self, omega: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``G(j omega)``, ``|H|^2``, ``|1 - H|^2`` for the given grid."""
        Z = self.loop_filter.impedance(omega)                     # [B, F] complex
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
        """Compute closed-loop output phase noise and write it into ``spec.L_lin``.

        Note: this *replaces* spec.L_lin (rather than adding) because the PLL
        output is an absolute quantity, not an additive contribution.
        """
        offsets = spec.offsets
        omega = 2.0 * math.pi * offsets

        # Loop dynamics.
        _, H_mag2, oneH_mag2 = self.loop_dynamics(omega)

        # Each source's open-loop / referred PSD.
        S_ref = self.reference.noise_psd_lin(offsets)
        S_pfd = self.pfd_cp.noise_psd_lin(offsets)
        S_cp = torch.zeros_like(S_pfd)        # CP current noise rolled into S_pfd in M1
        S_vco = self.vco.noise_psd_lin(offsets)
        S_div = self.divider.noise_psd_lin(offsets)
        S_lf = lf_thermal_psd_lin(
            offsets=offsets,
            r_eff=self.loop_filter.r_thermal,
            k_vco=self.vco.K_vco_hz,
        )

        L_out = combine_pll_noise(
            H_jw_mag2=H_mag2,
            one_minus_H_mag2=oneH_mag2,
            N_div=self.divider.N,
            S_ref=S_ref,
            S_pfd=S_pfd,
            S_cp=S_cp,
            K_phi=self.pfd_cp.k_phi,
            S_vco=S_vco,
            S_div=S_div,
            S_lf_phi=S_lf,
        )
        return replace(spec, L_lin=L_out)

    # -------------------------------------------------------------- diagnostics

    def diagnostics(self, offsets: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return useful inspection quantities (for plotting / logging)."""
        omega = 2.0 * math.pi * offsets
        G, H_mag2, oneH_mag2 = self.loop_dynamics(omega)
        omega_c, pm_rad = crossover_and_phase_margin(G, omega)
        return {
            "omega": omega,
            "G_jw": G,
            "H_mag2": H_mag2,
            "one_minus_H_mag2": oneH_mag2,
            "omega_c": omega_c,
            "f_c_hz": omega_c / (2.0 * math.pi),
            "phase_margin_rad": pm_rad,
            "phase_margin_deg": pm_rad * 180.0 / math.pi,
        }

    # ---------------------------------------------------------- physics losses

    def physical_loss(self) -> torch.Tensor:
        """Aggregate physical/engineering penalties from all child nodes
        plus a phase-margin >= 45 deg constraint."""
        # Build a small omega grid just for the stability check.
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
        for child in [self.reference, self.pfd_cp, self.loop_filter,
                      self.vco, self.divider]:
            loss = loss + child.physical_loss()
        return loss
