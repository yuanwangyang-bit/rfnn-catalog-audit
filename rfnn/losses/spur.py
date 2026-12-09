"""Spur LogSumExp soft-max loss with temperature annealing (Guide v2 §6.2).

The hard objective ``max_f spurs(f)`` is non-differentiable. We replace it
with the smooth surrogate

    L_spur(tau) = tau * log( sum_f exp( spur_dB(f) / tau ) )

which converges to ``max_f spur_dB(f)`` as ``tau -> 0`` and approaches the
mean as ``tau -> inf``. During training one anneals ``tau`` from a
"forgiving" value (~5 dB) to a sharp ~0.5 dB at convergence so the model
first learns the global noise budget and only then chases the worst spur.

We also expose :func:`spur_mask_hinge_loss`, a hard-mask variant matching
the PN mask hinge for spur "absolute level" specs.
"""

from __future__ import annotations

import torch

from rfnn.core.spectrum import SpectrumObject
from rfnn.utils.units import EPS_LIN, linear_to_db


def spur_logsumexp_loss(
    spec: SpectrumObject,
    *,
    tau_db: float = 2.0,
    band_hz: tuple[float, float] | None = None,
    reduce_batch: str = "mean",
) -> torch.Tensor:
    """Smooth max of ``spur_dB`` using LogSumExp with temperature ``tau_db``.

    Parameters
    ----------
    spec:
        Output of an RF-NN forward pass that has populated ``spec.spurs``.
    tau_db:
        Temperature in dB. Smaller -> closer to ``max``; typical anneal
        schedule: 5 dB -> 0.5 dB.
    band_hz:
        Optional ``(f_min, f_max)`` band restriction.
    reduce_batch:
        How to combine the per-design scalar across the batch. ``"mean"``
        (default) or ``"sum"`` or ``"none"``.

    Returns
    -------
    torch.Tensor
        Scalar (or ``[B]`` if ``reduce_batch == "none"``) in dB units.
    """
    if tau_db <= 0.0:
        raise ValueError(f"tau_db must be > 0, got {tau_db}")
    if reduce_batch not in ("mean", "sum", "none"):
        raise ValueError(f"unknown reduce_batch {reduce_batch!r}")

    s_db = linear_to_db(spec.spurs.clamp_min(EPS_LIN))              # [B, F]
    if band_hz is not None:
        f_min, f_max = band_hz
        in_band = (spec.offsets >= float(f_min)) & (spec.offsets <= float(f_max))
        if not in_band.any():
            raise ValueError(f"band {band_hz} contains no offset grid points")
        s_db = s_db[..., in_band]

    per_design = tau_db * torch.logsumexp(s_db / tau_db, dim=-1)    # [B]
    if reduce_batch == "mean":
        return per_design.mean()
    if reduce_batch == "sum":
        return per_design.sum()
    return per_design


def spur_mask_hinge_loss(
    spec: SpectrumObject,
    spur_mask_db: torch.Tensor,
    *,
    band_hz: tuple[float, float] | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """ReLU hinge for ``spur_dB(f) > mask_db(f)``."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    if spur_mask_db.shape[-1] != spec.resolution:
        raise ValueError(
            f"mask last dim must equal resolution={spec.resolution}, "
            f"got {tuple(spur_mask_db.shape)}"
        )
    s_db = linear_to_db(spec.spurs.clamp_min(EPS_LIN))
    if spur_mask_db.ndim == 1:
        mask = spur_mask_db.unsqueeze(0).to(s_db.device, s_db.dtype)
    else:
        mask = spur_mask_db.to(s_db.device, s_db.dtype)
    excess = (s_db - mask).clamp_min(0.0)

    if band_hz is not None:
        f_min, f_max = band_hz
        in_band = (spec.offsets >= float(f_min)) & (spec.offsets <= float(f_max))
        if not in_band.any():
            raise ValueError(f"band {band_hz} contains no offset grid points")
        excess = excess[..., in_band]

    if reduction == "mean":
        return excess.mean()
    return excess.sum()


def anneal_temperature(
    epoch: int,
    *,
    epochs: int,
    tau_start: float = 5.0,
    tau_end: float = 0.5,
) -> float:
    """Linear anneal of the LogSumExp temperature.

    Returns ``tau_start`` at ``epoch=0`` and ``tau_end`` at ``epoch=epochs-1``.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if epochs == 1:
        return float(tau_end)
    t = epoch / (epochs - 1)
    t = max(min(t, 1.0), 0.0)
    return float(tau_start + (tau_end - tau_start) * t)
