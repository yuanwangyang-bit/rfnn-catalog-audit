"""PLLSuperNet: differentiable architecture search over LF order x MASH order.

Following Guide v2 §5.1, every architectural choice is a node in a small
super-graph and gets a real-valued **logit** ``alpha``. At forward time we
soft-mix the candidate primitives via Gumbel-Softmax weights:

* **Loop filter order**: ``LoopFilter2``, ``LoopFilter3``, ``LoopFilter4``
* **MASH order**: ``1``, ``2``, ``3`` (Σ-Δ)

Both choices are independent (a 3 x 3 = 9-cell DARTS-style super-net would
also be possible, but the two axes are uncorrelated for our PLL so we
keep them factorised).

The implementation is *physically* meaningful: because the LF impedance
``Z(jω)`` enters linearly in the open-loop gain ``G = K_phi * Z * K_vco /
(s N)``, mixing impedances ``Z_mix = sum_i w_i * Z_i`` is exactly the
behaviour of a parallel-bank LF whose mixing weights are the Gumbel-
Softmax outputs - so the soft super-net is itself a valid PLL design.

Discrete export (``argmax`` of the logits) yields a deterministic
architecture that we then re-instantiate with the trained component
parameters for downstream evaluation / BOM generation (M6).
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.spectrum import SpectrumObject
from rfnn.nodes.divider import IntegerDivider
from rfnn.nodes.loop_filter import LoopFilter2, LoopFilter3, LoopFilter4
from rfnn.nodes.pfd_cp import PfdChargePump
from rfnn.nodes.reference import ReferenceOscillator
from rfnn.nodes.sigma_delta import SigmaDeltaModulator
from rfnn.nodes.vco import LeesonVCO
from rfnn.physics.noise_combine import combine_pll_noise, lf_thermal_psd_lin
from rfnn.physics.stability import (
    closed_loop_responses,
    crossover_and_phase_margin,
    open_loop,
    phase_margin_penalty,
)
from rfnn.search.gumbel import alpha_to_probs, gumbel_softmax

# Maps a public LF-order int to the constructor.
_LF_REGISTRY: dict[int, type[LoopFilter2]] = {
    2: LoopFilter2,
    3: LoopFilter3,
    4: LoopFilter4,
}


class PLLSuperNet(RFNode):
    """Super-net composing one of {LF2, LF3, LF4} with one of {MASH 1,2,3}.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs (usually 1 in M5 demo).
    f_carrier_hz, f_pfd_hz:
        Operating point. Used both to size the divider and to seed the
        MASH PSD reference frequency.
    n_int, k_frac, m_frac:
        Frac-N divide ratio (``N = n_int + k_frac / m_frac``).
    lf_choices:
        Tuple of LF orders to include in the super-net (default 2, 3, 4).
    mash_choices:
        Tuple of MASH orders to include (default 1, 2, 3).
    lf_init_kwargs:
        Optional ``{order: dict_of_init_kwargs}`` so each LF in the super-net
        can start at a known-stable working point.
    """

    def __init__(
        self,
        batch: int = 1,
        f_carrier_hz: float = 2.2e9,
        f_pfd_hz: float = 25.0e6,
        n_int: int | None = None,
        k_frac: int = 0,
        m_frac: int = 4096,
        lf_choices: tuple[int, ...] = (2, 3, 4),
        mash_choices: tuple[int, ...] = (1, 2, 3),
        lf_init_kwargs: dict[int, dict] | None = None,
    ) -> None:
        super().__init__()
        if not lf_choices:
            raise ValueError("lf_choices must be non-empty")
        if not mash_choices:
            raise ValueError("mash_choices must be non-empty")
        for o in lf_choices:
            if o not in _LF_REGISTRY:
                raise ValueError(f"unsupported LF order {o}; expected 2|3|4")
        for o in mash_choices:
            if o < 1 or o > 4:
                raise ValueError(f"unsupported MASH order {o}; expected 1..4")

        self.lf_choices = tuple(lf_choices)
        self.mash_choices = tuple(mash_choices)

        if n_int is None:
            n_int = round(f_carrier_hz / f_pfd_hz)
        n_div = float(n_int) + float(k_frac) / float(m_frac)

        # Shared (non-architectural) child nodes.
        # NOTE: PLLSuperNet currently models a PLL without an explicit R
        # (reference) divider, so the reference oscillator output frequency
        # equals the PFD comparison frequency. Users can override this in the
        # GUI by editing the ReferenceOscillator's f_carrier_hz parameter.
        self.reference = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-165.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0, f_carrier_hz=float(f_pfd_hz),
        )
        self.pfd_cp = PfdChargePump(
            batch=batch, fom_pfd_dbc_hz=-227.0, flicker_dbc_hz=-120.0,
            f_corner_hz=10.0e3, k_phi_a_per_rad=100.0e-6, f_pfd_hz=f_pfd_hz,
        )
        self.vco = LeesonVCO(
            batch=batch, f_carrier_hz=f_carrier_hz, noise_figure_db=8.0,
            p_sig_dbm=-3.0, q_loaded=20.0, f_corner_hz=100.0e3,
            k_vco_hz_per_v=2.5e6,
        )
        self.divider = IntegerDivider(
            batch=batch, n_div=int(round(n_div)), floor_dbc_hz=-155.0,
        )
        # Override divider N to the fractional value.
        with torch.no_grad():
            self.divider.N = torch.full_like(self.divider.N, n_div)

        # Per-choice LF modules.
        lf_init_kwargs = lf_init_kwargs or {}
        self.loop_filters = nn.ModuleList()
        for order in self.lf_choices:
            cls = _LF_REGISTRY[order]
            kwargs = lf_init_kwargs.get(order, {})
            self.loop_filters.append(cls(batch=batch, **kwargs))

        # Per-choice SD modulators.
        self.sigma_deltas = nn.ModuleList([
            SigmaDeltaModulator(batch=batch, order=o, f_pfd_hz=f_pfd_hz)
            for o in self.mash_choices
        ])

        # Architecture logits.
        self.alpha_lf = nn.Parameter(torch.zeros(len(self.lf_choices)))
        self.alpha_mash = nn.Parameter(torch.zeros(len(self.mash_choices)))

    # ------------------------------------------------------------ helpers

    def _mix_lf_impedance(
        self, omega: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Soft-mixed loop-filter impedance ``[B, F]`` (complex)."""
        Zs = [lf.impedance(omega) for lf in self.loop_filters]
        out = weights[0] * Zs[0]
        for w, Z in zip(weights[1:], Zs[1:], strict=True):
            out = out + w * Z
        return out

    def _mix_lf_thermal(self, weights: torch.Tensor) -> torch.Tensor:
        """Soft-mixed effective resistance for thermal-noise term."""
        Rs = [lf.r_thermal for lf in self.loop_filters]
        out = weights[0] * Rs[0]
        for w, R in zip(weights[1:], Rs[1:], strict=True):
            out = out + w * R
        return out

    def _mix_sd_psd(
        self, offsets: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Soft-mixed SD quantization-noise PSD ``[B, F]`` (linear, rad^2/Hz)."""
        Ss = [sd.noise_psd_lin(offsets) for sd in self.sigma_deltas]
        out = weights[0] * Ss[0]
        for w, S in zip(weights[1:], Ss[1:], strict=True):
            out = out + w * S
        return out

    def architecture_weights(
        self,
        tau: float | torch.Tensor,
        *,
        hard: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (LF, MASH) Gumbel-Softmax weights at temperature ``tau``."""
        w_lf = gumbel_softmax(self.alpha_lf, tau, hard=hard, generator=generator)
        w_sd = gumbel_softmax(self.alpha_mash, tau, hard=hard, generator=generator)
        return w_lf, w_sd

    def loop_dynamics_for_weights(
        self, omega: torch.Tensor, w_lf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Z = self._mix_lf_impedance(omega, w_lf)
        G = open_loop(
            Z_jw=Z,
            K_phi=self.pfd_cp.k_phi,
            K_vco_rad=self.vco.K_vco_rad,
            N_div=self.divider.N,
            omega=omega,
        )
        H_mag2, oneH_mag2 = closed_loop_responses(G)
        return G, H_mag2, oneH_mag2

    # --------------------------------------------------------------- forward

    def forward(
        self,
        spec: SpectrumObject,
        *,
        tau: float | torch.Tensor = 1.0,
        hard: bool = False,
        generator: torch.Generator | None = None,
        weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> SpectrumObject:
        """Compute soft-mixed closed-loop PN at the requested temperature.

        Either pass ``tau`` to draw fresh Gumbel weights, or pass an explicit
        ``weights = (w_lf, w_sd)`` pair (used by the bilevel script so the
        inner / outer optimisation steps can share the same noise sample).
        """
        offsets = spec.offsets
        omega = 2.0 * math.pi * offsets

        if weights is None:
            w_lf, w_sd = self.architecture_weights(tau, hard=hard, generator=generator)
        else:
            w_lf, w_sd = weights

        _, H_mag2, oneH_mag2 = self.loop_dynamics_for_weights(omega, w_lf)

        S_ref = self.reference.noise_psd_lin(offsets)
        S_pfd = self.pfd_cp.noise_psd_lin(offsets)
        S_cp = torch.zeros_like(S_pfd)
        S_vco = self.vco.noise_psd_lin(offsets)
        S_div = self.divider.noise_psd_lin(offsets)
        S_lf = lf_thermal_psd_lin(
            offsets=offsets,
            r_eff=self._mix_lf_thermal(w_lf),
            k_vco=self.vco.K_vco_hz,
        )
        S_sd = self._mix_sd_psd(offsets, w_sd)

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

    # -------------------------------------------------------------- diagnose

    def diagnostics(
        self,
        offsets: torch.Tensor,
        *,
        weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        omega = 2.0 * math.pi * offsets
        if weights is None:
            with torch.no_grad():
                w_lf = alpha_to_probs(self.alpha_lf)
                w_sd = alpha_to_probs(self.alpha_mash)
        else:
            w_lf, w_sd = weights
        G, H_mag2, oneH_mag2 = self.loop_dynamics_for_weights(omega, w_lf)
        omega_c, pm_rad = crossover_and_phase_margin(G, omega)
        return {
            "G_jw": G,
            "H_mag2": H_mag2,
            "one_minus_H_mag2": oneH_mag2,
            "omega_c": omega_c,
            "f_c_hz": omega_c / (2.0 * math.pi),
            "phase_margin_rad": pm_rad,
            "phase_margin_deg": pm_rad * 180.0 / math.pi,
            "alpha_lf_probs": w_lf.detach(),
            "alpha_mash_probs": w_sd.detach(),
        }

    # --------------------------------------------------------- losses + arch

    def physical_loss(self) -> torch.Tensor:
        # Stability penalty using the *expected* (softmax-weighted) loop dynamics
        # so that gradients flow into alpha_lf as well as into the LF parameters.
        device = self.divider.N.device
        dtype = self.divider.N.dtype
        omega = 2.0 * math.pi * torch.logspace(2, 7, 200, device=device, dtype=dtype)
        w_lf = alpha_to_probs(self.alpha_lf)
        Z = self._mix_lf_impedance(omega, w_lf)
        G = open_loop(
            Z_jw=Z, K_phi=self.pfd_cp.k_phi, K_vco_rad=self.vco.K_vco_rad,
            N_div=self.divider.N, omega=omega,
        )
        _, pm_rad = crossover_and_phase_margin(G, omega)
        loss = phase_margin_penalty(pm_rad, target_deg=45.0)
        for child in [self.reference, self.pfd_cp, self.vco, self.divider]:
            loss = loss + child.physical_loss()
        for lf in self.loop_filters:
            loss = loss + lf.physical_loss()
        for sd in self.sigma_deltas:
            loss = loss + sd.physical_loss()
        return loss

    # ---- parameter groups ------------------------------------------------

    def alpha_parameters(self) -> list[nn.Parameter]:
        """Architecture (logit) parameters - the **outer** opt group."""
        return [self.alpha_lf, self.alpha_mash]

    def theta_parameters(self) -> list[nn.Parameter]:
        """Component (continuous) parameters - the **inner** opt group."""
        alphas = {id(p) for p in self.alpha_parameters()}
        return [p for p in self.parameters() if id(p) not in alphas]

    # ---- discrete export -------------------------------------------------

    def export_arch(self) -> dict:
        """Return ``argmax_i alpha_i`` selection plus probability vectors."""
        with torch.no_grad():
            p_lf = alpha_to_probs(self.alpha_lf)
            p_sd = alpha_to_probs(self.alpha_mash)
            lf_idx = int(self.alpha_lf.argmax())
            sd_idx = int(self.alpha_mash.argmax())
        return {
            "lf_order": self.lf_choices[lf_idx],
            "mash_order": self.mash_choices[sd_idx],
            "alpha_lf_probs": p_lf.cpu().tolist(),
            "alpha_mash_probs": p_sd.cpu().tolist(),
            "lf_choices": list(self.lf_choices),
            "mash_choices": list(self.mash_choices),
        }
