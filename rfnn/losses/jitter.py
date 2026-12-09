"""RMS integrated jitter (Guide v2 §6.3).

Industry phase-noise specs always quote the RMS jitter integrated from
12 kHz to 20 MHz (the JESD204B / clock-distribution band). Mathematically:

    sigma_t^2 = ( 1 / (2 pi f_o)^2 ) * 2 * integral_{f1}^{f2} L(f) df

where ``L(f)`` is the **single-sideband** linear-domain phase-noise PSD
(units 1/Hz). The factor of 2 turns SSB into DSB. The integral is done with
the trapezoidal rule on the **linear-f** grid (offsets are stored
log-spaced, but the integration weights are simply ``df = f[i+1] - f[i]``).

We return jitter in **seconds** so the user can multiply by ``1e15`` for
femto-seconds, the unit usual on datasheets.
"""

from __future__ import annotations

import math

import torch

from rfnn.core.spectrum import SpectrumObject

# Standard JESD-style integration band.
F_INT_LOW: float = 12.0e3
F_INT_HIGH: float = 20.0e6


def integrated_jitter_seconds(
    spec: SpectrumObject,
    *,
    f_low_hz: float = F_INT_LOW,
    f_high_hz: float = F_INT_HIGH,
    f_carrier_hz: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Return RMS integrated jitter ``[B]`` in seconds.

    Parameters
    ----------
    spec:
        Output of an RF-NN forward pass (uses ``spec.L_lin``).
    f_low_hz, f_high_hz:
        Integration band, defaults to 12 kHz - 20 MHz.
    f_carrier_hz:
        Override carrier frequency (else uses ``spec.f_center``).
    """
    if f_high_hz <= f_low_hz:
        raise ValueError(f"need f_high > f_low, got {f_low_hz=} {f_high_hz=}")
    if f_carrier_hz is None:
        f0 = spec.f_center
    elif isinstance(f_carrier_hz, torch.Tensor):
        f0 = f_carrier_hz
    else:
        f0 = torch.as_tensor(
            float(f_carrier_hz), device=spec.L_lin.device, dtype=spec.L_lin.dtype
        ).expand(spec.batch)

    in_band = (spec.offsets >= f_low_hz) & (spec.offsets <= f_high_hz)
    if not in_band.any():
        raise ValueError(
            f"integration band ({f_low_hz}, {f_high_hz}) Hz has no overlap with "
            f"spec.offsets [{float(spec.offsets[0]):.3g}, {float(spec.offsets[-1]):.3g}]"
        )
    f = spec.offsets[in_band]                                       # [F']
    L = spec.L_lin[..., in_band]                                    # [B, F']
    # Export evaluation does not go through the training loss. A
    # Nyquist-illegal spectrum can still be +inf here; a 0 dBc/Hz
    # stand-in keeps the reported jitter finite and large.
    L = torch.nan_to_num(L, nan=1.0, posinf=1.0, neginf=0.0)
    if f.numel() < 2:
        raise ValueError(
            "integration band has < 2 grid points; increase spectrum resolution"
        )

    df = f[1:] - f[:-1]                                             # [F'-1]
    integrand = 0.5 * (L[..., 1:] + L[..., :-1])                    # trapezoidal
    integral = (integrand * df).sum(dim=-1)                         # [B], 1/Hz * Hz

    sigma_phi2 = 2.0 * integral                                     # rad^2 (DSB)
    omega0 = 2.0 * math.pi * f0
    sigma_t2 = sigma_phi2 / (omega0 ** 2).clamp_min(1e-30)
    return sigma_t2.clamp_min(0.0).sqrt()


def integrated_jitter_loss(
    spec: SpectrumObject,
    *,
    target_sec: float,
    f_low_hz: float = F_INT_LOW,
    f_high_hz: float = F_INT_HIGH,
    reduction: str = "mean",
) -> torch.Tensor:
    """Hinge loss for ``sigma_t > target_sec`` (returns log-ratio violation).

    We use ``ReLU(log10(sigma_t / target))`` so a 10x miss costs 1.0 and a
    perfect match costs 0. Smooth and scale-free.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    sigma_t = integrated_jitter_seconds(
        spec, f_low_hz=f_low_hz, f_high_hz=f_high_hz
    )
    excess = torch.log10(sigma_t.clamp_min(1e-30) / float(target_sec)).clamp_min(0.0)
    if reduction == "mean":
        return excess.mean()
    return excess.sum()
