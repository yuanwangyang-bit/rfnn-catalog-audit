"""Leeson phase noise model for free-running oscillators.

Reference: D. B. Leeson, "A Simple Model of Feedback Oscillator Noise Spectrum,"
Proc. IEEE, vol. 54, no. 2, pp. 329-330, Feb. 1966; revised by Lee & Hajimiri.

The single-sideband phase noise of a free-running oscillator is approximated by

    L(f) = 10 log10( (2 F k T / P_sig) *
                     (1 + (f0 / (2 Q_L f))^2) *
                     (1 + f_c / f) )                                  [dBc/Hz]

where
    F      : oscillator noise figure (linear, > 1)
    k T    : Boltzmann times absolute temperature           (J)
    P_sig  : carrier power into the resonator               (W)
    f0     : carrier (oscillation) frequency                (Hz)
    Q_L    : loaded quality factor of the tank              (-)
    f      : offset frequency from carrier                  (Hz)
    f_c    : 1/f noise corner of the active device          (Hz)

This module provides a fully differentiable implementation in linear domain
(L_lin in 1/Hz) suitable for autograd. All inputs are tensors with batch dim B.
"""

from __future__ import annotations

import torch

from rfnn.utils.constants import KT_J


def leeson_psd_lin(
    offsets: torch.Tensor,
    f_carrier: torch.Tensor,
    noise_figure: torch.Tensor,
    p_sig: torch.Tensor,
    q_loaded: torch.Tensor,
    f_corner: torch.Tensor,
) -> torch.Tensor:
    """Compute Leeson single-sideband phase noise in **linear** domain.

    Parameters
    ----------
    offsets:
        Offset-frequency grid ``[F]`` in Hz (shared across batch).
    f_carrier:
        Carrier frequency ``[B]`` in Hz.
    noise_figure:
        Oscillator noise figure ``[B]`` (linear, dimensionless, must be > 1).
    p_sig:
        Carrier power ``[B]`` in watts.
    q_loaded:
        Loaded quality factor ``[B]`` (dimensionless, must be > 0).
    f_corner:
        Flicker (1/f) noise corner ``[B]`` in Hz.

    Returns
    -------
    torch.Tensor
        Phase noise ``L_lin`` of shape ``[B, F]`` in 1/Hz (linear domain).

    Notes
    -----
    * Inputs may be 0-D tensors and will broadcast.
    * The function is differentiable end-to-end with respect to all parameters.
    """
    # Reshape: parameters -> [B, 1], offsets -> [1, F]
    f = offsets.unsqueeze(0)                 # [1, F]
    fc = f_carrier.unsqueeze(-1)             # [B, 1]
    F_ = noise_figure.unsqueeze(-1)
    Ps = p_sig.unsqueeze(-1)
    Q = q_loaded.unsqueeze(-1)
    fcorner = f_corner.unsqueeze(-1)

    # Thermal floor 2 F k T / P_sig
    floor = 2.0 * F_ * KT_J / Ps                            # [B, 1]

    # Lorentzian shoulder: (f0 / (2 Q f))^2
    shoulder = 1.0 + (fc / (2.0 * Q * f)) ** 2              # [B, F]

    # Flicker bend: (1 + f_c / f)
    flicker = 1.0 + fcorner / f                             # [B, F]

    return floor * shoulder * flicker                       # [B, F], linear 1/Hz
