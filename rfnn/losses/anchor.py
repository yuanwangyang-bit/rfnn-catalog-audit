"""Anchor-point regression loss in the dB domain.

The PLL output PSD is computed in **linear** units (Guide v2 §3.2), but the
fit target - datasheet spot phase noise - lives in dBc/Hz. We therefore
convert the model output to dB just for the loss, and minimise

    L = (1/N) * sum_i ( 10*log10(L_lin_pred[anchor_i]) - L_db_target[i] )^2

Because dB = 10*log10(L_lin), gradients are well-behaved:
    dL/d(L_lin) = (10 / ln 10) * (1 / L_lin) * (delta_db)
which is the classical log-domain learning rate that makes Adam work cleanly
across the 60+ dB dynamic range of phase-noise spectra.
"""

from __future__ import annotations

import torch

from rfnn.core.spectrum import SpectrumObject
from rfnn.utils.units import EPS_LIN, linear_to_db


def _anchor_indices(offsets: torch.Tensor, anchors_hz: torch.Tensor) -> torch.Tensor:
    """Return the index in ``offsets`` closest to each anchor frequency."""
    # offsets:  [F]    anchors:  [A]
    diff = (offsets.unsqueeze(0) - anchors_hz.unsqueeze(1)).abs()       # [A, F]
    return diff.argmin(dim=-1)


def db_anchor_loss(
    spec: SpectrumObject,
    anchors_hz: torch.Tensor,
    target_dbc_hz: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Squared-error loss between predicted L(f) and target at anchor offsets.

    Parameters
    ----------
    spec:
        Output of an RF-NN forward pass. Uses ``spec.L_lin`` (linear domain).
    anchors_hz:
        Anchor frequencies ``[A]``.
    target_dbc_hz:
        Target phase-noise values ``[A]`` in dBc/Hz.
    reduction:
        ``"mean"`` (default) or ``"sum"``.

    Returns
    -------
    torch.Tensor
        Scalar loss in dB^2 (no batch dim - we average across batch as well).
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    idx = _anchor_indices(spec.offsets, anchors_hz)        # [A]
    L_lin_pred = spec.L_lin[..., idx]                       # [B, A]
    L_db_pred = linear_to_db(L_lin_pred.clamp_min(EPS_LIN))
    err2 = (L_db_pred - target_dbc_hz.unsqueeze(0)) ** 2    # [B, A]
    if reduction == "mean":
        return err2.mean()
    return err2.sum()


def db_anchor_errors(
    spec: SpectrumObject,
    anchors_hz: torch.Tensor,
    target_dbc_hz: torch.Tensor,
) -> torch.Tensor:
    """Per-anchor signed dB error ``L_pred[a] - L_target[a]`` ``[B, A]``."""
    idx = _anchor_indices(spec.offsets, anchors_hz)
    L_lin_pred = spec.L_lin[..., idx]
    L_db_pred = linear_to_db(L_lin_pred.clamp_min(EPS_LIN))
    return L_db_pred - target_dbc_hz.unsqueeze(0)
