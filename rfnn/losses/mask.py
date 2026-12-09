"""Phase-noise mask hinge loss (Guide v2 §6.1).

Given an engineering specification mask ``mask(f)`` in dBc/Hz, we only
penalize **excursions above the mask** (i.e. the prediction exceeding the
allowed phase-noise level). This replaces the brittle "single anchor MSE"
target with a band-wise, datasheet-style template:

    L_pn = 1/|F|  *  sum_f  ReLU( L_out_dB(f) - mask_dB(f) )

The mask can either be supplied as a dense ``[F]`` tensor on the same offset
grid as ``spec.offsets`` (use :func:`pn_mask_hinge_loss`), or as a sparse set
of (frequency, dBc/Hz) breakpoints that we linearly interpolate in log-f /
dB (use :func:`build_mask_from_breakpoints`).
"""

from __future__ import annotations

import torch

from rfnn.core.spectrum import SpectrumObject


def build_mask_from_breakpoints(
    offsets_hz: torch.Tensor,
    breakpoints_hz: torch.Tensor,
    breakpoints_dbc_hz: torch.Tensor,
) -> torch.Tensor:
    """Linearly interpolate a sparse mask in (log10(f), dB) space.

    Parameters
    ----------
    offsets_hz:
        ``[F]`` offset grid where the mask is wanted.
    breakpoints_hz, breakpoints_dbc_hz:
        ``[K]`` frequency / dB pairs. Must be strictly increasing in
        ``breakpoints_hz``. Outside the bracket we extrapolate the boundary
        value (clamp to nearest endpoint).
    """
    if breakpoints_hz.ndim != 1 or breakpoints_dbc_hz.ndim != 1:
        raise ValueError("breakpoints must be 1-D tensors")
    if breakpoints_hz.shape != breakpoints_dbc_hz.shape:
        raise ValueError(
            f"shape mismatch: {tuple(breakpoints_hz.shape)} vs "
            f"{tuple(breakpoints_dbc_hz.shape)}"
        )
    if breakpoints_hz.numel() < 2:
        raise ValueError("need at least 2 breakpoints for interpolation")

    # Use torch.searchsorted on the log-frequency axis.
    log_f = torch.log10(offsets_hz.clamp_min(1e-30))
    log_fp = torch.log10(breakpoints_hz.clamp_min(1e-30))
    yp = breakpoints_dbc_hz

    idx_right = torch.searchsorted(log_fp, log_f).clamp(1, log_fp.numel() - 1)
    idx_left = idx_right - 1

    x0 = log_fp[idx_left]
    x1 = log_fp[idx_right]
    y0 = yp[idx_left]
    y1 = yp[idx_right]
    t = ((log_f - x0) / (x1 - x0).clamp_min(1e-30)).clamp(0.0, 1.0)
    return y0 + t * (y1 - y0)


def pn_mask_hinge_loss(
    spec: SpectrumObject,
    mask_dbc_hz: torch.Tensor,
    *,
    band_hz: tuple[float, float] | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Mean (or sum) ``ReLU(L_dB(f) - mask_dB(f))`` over the offset grid.

    Parameters
    ----------
    spec:
        Output of an RF-NN forward pass.
    mask_dbc_hz:
        Either ``[F]`` (broadcast across batch) or ``[B, F]``.
    band_hz:
        Optional ``(f_min, f_max)`` window in Hz to restrict the loss to a
        sub-band (e.g. only in-loop noise). Defaults to the full grid.
    reduction:
        ``"mean"`` (default) or ``"sum"``.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    if mask_dbc_hz.shape[-1] != spec.resolution:
        raise ValueError(
            f"mask last dim must equal resolution={spec.resolution}, "
            f"got {tuple(mask_dbc_hz.shape)}"
        )

    L_db = spec.to_dBcHz()                                          # [B, F]
    if mask_dbc_hz.ndim == 1:
        mask = mask_dbc_hz.unsqueeze(0).to(L_db.device, L_db.dtype)
    else:
        mask = mask_dbc_hz.to(L_db.device, L_db.dtype)

    excess = (L_db - mask).clamp_min(0.0)                           # ReLU
    if band_hz is not None:
        f_min, f_max = band_hz
        in_band = (spec.offsets >= float(f_min)) & (spec.offsets <= float(f_max))
        if not in_band.any():
            raise ValueError(f"band {band_hz} contains no offset grid points")
        excess = excess[..., in_band]

    if reduction == "mean":
        return excess.mean()
    return excess.sum()
