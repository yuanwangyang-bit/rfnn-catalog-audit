"""Unit conversions for RF quantities.

Internal convention (see Guide v2 §3.1): all spectra are stored in **linear** domain
(power per Hz, normalized to carrier). Conversion to/from dBc/Hz only happens at
display, logging, or evaluation time.

Numerical floor ``EPS_LIN = 1e-30`` corresponds to ~ -300 dBc/Hz, well below any
physically meaningful noise level. It prevents ``log10(0)`` from producing NaNs.
"""

from __future__ import annotations

import torch

EPS_LIN: float = 1e-30
"""Numerical noise floor in linear domain (~-300 dBc/Hz)."""

ScalarOrTensor = float | torch.Tensor


def _as_tensor(x: ScalarOrTensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    return torch.as_tensor(x, dtype=torch.float32)


def db_to_linear(x_db: ScalarOrTensor) -> torch.Tensor:
    """Convert a dB value (10*log10) to linear power ratio.

    ``y = 10 ** (x_db / 10)``
    """
    x = _as_tensor(x_db)
    return torch.pow(10.0, x / 10.0)


def linear_to_db(x_lin: ScalarOrTensor) -> torch.Tensor:
    """Convert a linear power ratio to dB.

    Clamps the input to ``EPS_LIN`` from below to keep the result finite.
    """
    x = _as_tensor(x_lin)
    return 10.0 * torch.log10(x.clamp_min(EPS_LIN))


def dbc_hz_to_linear(L_dbc_hz: ScalarOrTensor) -> torch.Tensor:
    """Convert single-sideband phase noise L(f) [dBc/Hz] to linear [1/Hz]."""
    return db_to_linear(L_dbc_hz)


def linear_to_dbc_hz(L_lin: ScalarOrTensor) -> torch.Tensor:
    """Convert single-sideband phase noise L(f) from linear [1/Hz] to dBc/Hz."""
    return linear_to_db(L_lin)
