"""PLL stability metrics: open-loop gain, unity-gain crossover, phase margin.

A passive, type-II Charge-Pump PLL has open-loop transfer

    G(s) = K_phi * Z(s) * K_vco / (s * N)

with the integrator ``1/s`` coming from the VCO and an additional pole at the
origin from the loop filter ``Z(s)``. The closed-loop transfer is

    H(s) = G(s) / (1 + G(s))

We work entirely in ``omega = 2 pi f`` and use complex tensors so autograd flows
through the magnitude / phase operations.
"""

from __future__ import annotations

import math

import torch

TWO_PI = 2.0 * math.pi


def open_loop(
    Z_jw: torch.Tensor,
    K_phi: torch.Tensor,
    K_vco_rad: torch.Tensor,
    N_div: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    """Compute the open-loop transfer ``G(j omega)`` of a CP-PLL.

    Parameters
    ----------
    Z_jw:
        Loop-filter trans-impedance ``Z(j omega)``, complex tensor ``[B, F]``,
        units Ohm.
    K_phi:
        Charge-pump gain ``[B]``, A/rad.
    K_vco_rad:
        VCO tuning sensitivity expressed in **rad/s/V** ``[B]``
        (i.e. ``2 pi * K_vco_Hz``).
    N_div:
        Loop divide ratio ``[B]``.
    omega:
        Offset angular frequency grid ``[F]`` in rad/s.

    Returns
    -------
    torch.Tensor
        Complex ``G(j omega)`` of shape ``[B, F]``.
    """
    if not torch.is_complex(Z_jw):
        raise ValueError("Z_jw must be a complex tensor")

    j_omega = (1j * omega).to(Z_jw.dtype).unsqueeze(0)                  # [1, F]
    Kphi = K_phi.to(Z_jw.real.dtype).unsqueeze(-1)                      # [B, 1]
    Kvco = K_vco_rad.to(Z_jw.real.dtype).unsqueeze(-1)                  # [B, 1]
    N = N_div.to(Z_jw.real.dtype).unsqueeze(-1)                         # [B, 1]
    return Kphi * Z_jw * Kvco / (j_omega * N)                           # [B, F]


def closed_loop_responses(G_jw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``|H|^2`` and ``|1 - H|^2`` from the open-loop ``G``.

    H = G / (1 + G), so 1 - H = 1 / (1 + G).
    """
    one = torch.ones_like(G_jw)
    H = G_jw / (one + G_jw)
    one_minus_H = one / (one + G_jw)
    return H.abs() ** 2, one_minus_H.abs() ** 2


def crossover_and_phase_margin(
    G_jw: torch.Tensor, omega: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linearly-interpolated unity-gain crossover and phase margin.

    The crossover ``omega_c`` is the smallest ``omega`` where ``|G| = 1``. Phase
    margin is ``180 deg + angle(G(j omega_c))``.

    Parameters
    ----------
    G_jw:
        Complex open-loop transfer ``[B, F]``.
    omega:
        Angular-frequency grid ``[F]`` in rad/s (must be strictly monotonic).

    Returns
    -------
    omega_c:
        Crossover frequency ``[B]`` in rad/s. Returns ``omega[-1]`` if no
        crossing is found in the grid (saturating fallback for autograd).
    phase_margin_rad:
        Phase margin ``[B]`` in radians.

    Notes
    -----
    Uses log-omega linear-mag interpolation, which is differentiable. For a
    well-designed PLL the crossover sits well inside the grid; the saturating
    fallback only matters during early random initialization in optimization.
    """
    mag_db = 20.0 * torch.log10(G_jw.abs().clamp_min(1e-30))            # [B, F]
    log_w = torch.log(omega.clamp_min(1e-30))                           # [F]

    # Find first index where mag drops to <=0 dB.
    below = mag_db <= 0.0                                               # [B, F]
    # argmax of a bool gives the first True; if no True, returns 0 -> we mask later.
    first_below = below.float().argmax(dim=-1)                          # [B]
    has_crossing = below.any(dim=-1)                                    # [B]

    B, F = mag_db.shape
    idx = first_below.clamp(min=1, max=F - 1)                           # [B]
    i0 = idx - 1
    i1 = idx

    batch_idx = torch.arange(B, device=mag_db.device)
    m0 = mag_db[batch_idx, i0]
    m1 = mag_db[batch_idx, i1]
    w0 = log_w[i0]
    w1 = log_w[i1]
    # Linear interp on log-omega for the zero-dB crossing: fraction t in [0,1]
    denom = (m1 - m0)
    t = torch.where(denom.abs() > 1e-12, (0.0 - m0) / denom, torch.zeros_like(m0))
    t = t.clamp(0.0, 1.0)
    log_wc = w0 + t * (w1 - w0)
    omega_c = torch.exp(log_wc)

    # Phase angle interpolated likewise.
    ph0 = G_jw[batch_idx, i0].angle()
    ph1 = G_jw[batch_idx, i1].angle()
    ph_c = ph0 + t * (ph1 - ph0)
    phase_margin = math.pi + ph_c                                       # rad

    # Fallback: if there's no crossing in-grid, return the last grid point.
    omega_c = torch.where(has_crossing, omega_c, omega[-1].expand_as(omega_c))
    phase_margin = torch.where(
        has_crossing, phase_margin, torch.zeros_like(phase_margin)
    )
    return omega_c, phase_margin


def phase_margin_penalty(
    phase_margin_rad: torch.Tensor, target_deg: float = 45.0
) -> torch.Tensor:
    """Hinge penalty for phase margin below ``target_deg`` (default 45 deg).

    Returns a non-negative scalar (averaged across batch) that grows
    quadratically as the margin falls below the target.
    """
    target_rad = math.radians(target_deg)
    deficit = torch.relu(target_rad - phase_margin_rad)
    return (deficit ** 2).mean()
