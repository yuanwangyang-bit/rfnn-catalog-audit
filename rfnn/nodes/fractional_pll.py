"""FractionalNPLL: Frac-N PLL with MASH Sigma-Delta quantization noise.

Extends :class:`IntegerNPLL` with a sixth noise source - the MASH modulator -
and overrides :meth:`forward` to feed it into :func:`combine_pll_noise` with
the correct ``N^2 |H|^2`` weighting (Guide v2 section 4.1, last term).

Architecturally the only differences from M1 are:

* Divide ratio ``N`` may be non-integer (``N_int + k/M``).
* A :class:`SigmaDeltaModulator` child is added; its ``f_pfd`` buffer is
  copied from the PFD/CP node so the two stay consistent.
* ``adf4351_like`` factory builds the canonical MASH 1-1-1 (3rd-order)
  variant, matching the ADF4351's actual on-chip modulator.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from rfnn.core.spectrum import SpectrumObject
from rfnn.nodes.divider import IntegerDivider
from rfnn.nodes.integer_pll import IntegerNPLL
from rfnn.nodes.loop_filter import LoopFilter2
from rfnn.nodes.pfd_cp import PfdChargePump
from rfnn.nodes.reference import ReferenceOscillator
from rfnn.nodes.sigma_delta import SigmaDeltaModulator
from rfnn.nodes.vco import LeesonVCO
from rfnn.physics.noise_combine import combine_pll_noise, lf_thermal_psd_lin


class FractionalNPLL(IntegerNPLL):
    """Fractional-N charge-pump PLL composer with MASH Sigma-Delta dither."""

    def __init__(
        self,
        reference: ReferenceOscillator,
        pfd_cp: PfdChargePump,
        loop_filter: LoopFilter2,
        vco: LeesonVCO,
        divider: IntegerDivider,
        sigma_delta: SigmaDeltaModulator,
    ) -> None:
        super().__init__(
            reference=reference,
            pfd_cp=pfd_cp,
            loop_filter=loop_filter,
            vco=vco,
            divider=divider,
        )
        self.sigma_delta = sigma_delta

    # -------------------------------------------------------------- factory

    @classmethod
    def adf4351_like(                                   # type: ignore[override]
        cls,
        batch: int = 1,
        f_carrier_hz: float = 2.4e9,
        f_pfd_hz: float = 25.0e6,
        n_int: int | None = None,
        k_frac: int = 0,
        m_frac: int = 4096,
        mash_order: int = 3,
    ) -> FractionalNPLL:
        """Build an ADF4351-class Frac-N baseline (MASH 1-1-1 by default).

        Parameters
        ----------
        n_int, k_frac, m_frac:
            Divide ratio ``N = n_int + k_frac / m_frac``. If ``n_int`` is
            ``None`` it defaults to ``round(f_carrier / f_pfd)``.
        mash_order:
            MASH modulator order (2 = MASH 1-1, 3 = MASH 1-1-1).
        """
        if n_int is None:
            n_int = round(f_carrier_hz / f_pfd_hz)
        n_div = float(n_int) + float(k_frac) / float(m_frac)

        intn = IntegerNPLL.adf4351_like(
            batch=batch, f_carrier_hz=f_carrier_hz, f_pfd_hz=f_pfd_hz
        )
        # Override divider N to the fractional value.
        intn.divider.N = torch.full_like(intn.divider.N, n_div)
        # Build the MASH modulator with the same f_pfd as the PFD/CP node.
        sd = SigmaDeltaModulator(
            batch=batch,
            order=mash_order,
            f_pfd_hz=f_pfd_hz,
            impl_loss_db=0.0,
        )
        return cls(
            reference=intn.reference,
            pfd_cp=intn.pfd_cp,
            loop_filter=intn.loop_filter,
            vco=intn.vco,
            divider=intn.divider,
            sigma_delta=sd,
        )

    # ----------------------------------------------------------- forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Closed-loop output PN with all 6 sources combined."""
        offsets = spec.offsets
        omega = 2.0 * math.pi * offsets

        _, H_mag2, oneH_mag2 = self.loop_dynamics(omega)

        S_ref = self.reference.noise_psd_lin(offsets)
        S_pfd = self.pfd_cp.noise_psd_lin(offsets)
        S_cp = torch.zeros_like(S_pfd)
        S_vco = self.vco.noise_psd_lin(offsets)
        S_div = self.divider.noise_psd_lin(offsets)
        S_lf = lf_thermal_psd_lin(
            offsets=offsets,
            r_eff=self.loop_filter.r_thermal,
            k_vco=self.vco.K_vco_hz,
        )
        # Integer division has no fractional modulus, so the MASH
        # quantizer is silent. Leaving it on at k_frac = 0 paints a
        # high-offset lobe that is not an integer-N spectrum.
        n_div = float(self.divider.N.detach().mean())
        if abs(n_div - round(n_div)) <= 1.0e-6:
            S_sd = torch.zeros_like(S_pfd)
        else:
            S_sd = self.sigma_delta.noise_psd_lin(offsets)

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
            S_sigma_delta=S_sd,
        )
        return replace(spec, L_lin=L_out)

    # -------------------------------------------------------------- losses

    def physical_loss(self) -> torch.Tensor:
        return super().physical_loss() + self.sigma_delta.physical_loss()
