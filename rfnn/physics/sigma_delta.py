"""MASH Sigma-Delta quantization noise (Guide v2 section 4.1).

For an n-th-order MASH (1-1-...-1) modulator dithering the fractional part of
the divide ratio, the quantization-noise contribution **referred to the PFD
input phase** is the well-known Riley/Banerjee formula

    S_phi,SD(f) = (2 pi)^2 / (12 * f_pfd) * [2 sin(pi f / f_pfd)]^(2(n-1))
                                                                [rad^2 / Hz]

* The exponent ``2(n-1)`` is the noise-shaping order: a 1st-order MASH (n=1) is
  flat (no shaping), MASH 1-1 (n=2) gives a +20 dB/dec slope, MASH 1-1-1
  (n=3) gives +40 dB/dec, etc.
* The PSD must be applied at the PFD - the PLL combiner then multiplies by
  ``N^2 * |H(f)|^2`` to get the contribution at the output (just like
  reference / PFD / divider noise sources).
* For ``f -> f_pfd / 2`` the ``2 sin(pi f / f_pfd)`` factor saturates at 2,
  so the curve flattens. For ``f >> f_pfd / 2`` the formula is no longer
  meaningful (the loop filter has long since rolled off), but we keep the
  expression mathematically defined so that ``offsets`` larger than the PFD
  produce harmless aliased values.

References
----------
* Riley, Copeland, Kwasniewski, "Delta-Sigma Modulation in Fractional-N
  Frequency Synthesis", IEEE JSSC, May 1993.
* Dean Banerjee, "PLL Performance, Simulation and Design" (4th ed., 2006),
  Chapter 17.
"""

from __future__ import annotations

import math

import torch


def mash_quantization_psd_lin(
    offsets: torch.Tensor,
    f_pfd: torch.Tensor,
    order: int,
) -> torch.Tensor:
    """Single-sideband quantization-noise PSD of an n-th-order MASH modulator.

    Parameters
    ----------
    offsets:
        Offset frequencies ``[F]`` in Hz (positive, monotonic).
    f_pfd:
        Reference / PFD update rate ``[B]`` in Hz.
    order:
        MASH order ``n`` (>= 1). Common values: 2 (MASH 1-1), 3 (MASH 1-1-1),
        4 (MASH 2-2 / 1-1-1-1).

    Returns
    -------
    torch.Tensor
        ``[B, F]`` linear PSD in rad^2/Hz, **referred to PFD input phase**.

    Notes
    -----
    A 1st-order MASH (``order == 1``) returns a flat PSD set by the dither
    quantization, without any noise shaping; this is mostly useful as a
    sanity-check baseline.
    """
    if order < 1:
        raise ValueError(f"MASH order must be >= 1, got {order}")

    f = offsets.to(torch.float32).unsqueeze(0)            # [1, F]
    fr = f_pfd.to(torch.float32).unsqueeze(-1)            # [B, 1]

    # (2 pi)^2 / (12 * f_pfd)
    base = (2.0 * math.pi) ** 2 / (12.0 * fr)              # [B, 1]

    if order == 1:
        # No noise shaping. Broadcast the flat base to the offset axis.
        return base.expand(-1, f.shape[-1])

    # Shaping factor: [2 sin(pi f / f_pfd)]^(2(n-1))
    # Use clamp_min on the argument to be numerically robust at f -> 0.
    arg = math.pi * f / fr
    shape_lin = (2.0 * torch.sin(arg)).abs()
    # Clamp to a tiny positive value to keep gradients finite at f=0.
    shape_lin = shape_lin.clamp_min(1.0e-30)
    shaping = shape_lin ** (2 * (order - 1))                # [B, F]

    return base * shaping
