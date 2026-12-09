"""E96 / E24 standard component-value quantisation with Straight-Through gradient.

The IEC 60063 preferred-value series cover all real-world surface-mount
resistors and capacitors. We embed the **mantissa table** (24 / 96 entries
per decade) and snap arbitrary positive values to the nearest preferred
mantissa, preserving the decade.

For training, :class:`E96Quant` and :class:`E24Quant` are
``torch.autograd.Function`` wrappers that pass the upstream gradient through
unchanged (Straight-Through Estimator, STE), per Guide v2 §7.3. This lets
the optimiser explore the continuous landscape while the forward pass
already commits to a manufacturable value.

Usage::

    from rfnn.manufacturing.e96 import snap_to_e96, E96Quant

    r_quant = snap_to_e96(torch.tensor([5.6e3, 22.0e3]))   # forward only
    r_grad  = E96Quant.apply(raw_r)                        # STE in training
"""

from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- E24 table

# 24 mantissas per decade (5% tolerance series).
E24_MANTISSAS: tuple[float, ...] = (
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
)

# ---------------------------------------------------------------- E96 table

# 96 mantissas per decade (1% tolerance series), IEC 60063.
E96_MANTISSAS: tuple[float, ...] = (
    1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18,
    1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43,
    1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74,
    1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10,
    2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55,
    2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
    3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74,
    3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53,
    4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49,
    5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65,
    6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06,
    8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76,
)


# ---------------------------------------------------------------- snap helpers


def _snap_scalar(value: float, mantissas: tuple[float, ...]) -> float:
    """Snap a single positive scalar to the nearest preferred value (any decade).

    Works in log10 space so the snapping is *relative* (constant relative
    error within a decade). To handle the cross-decade boundary cleanly we
    also consider ``mantissas[0] * 10`` (i.e. ``1.0`` of the next decade)
    as a candidate; otherwise values just below ``10**N`` would snap down
    to ``9.76 * 10**(N-1)`` instead of up to ``1.00 * 10**N``.
    """
    if not (value > 0.0):
        raise ValueError(f"snap_to_eN requires value > 0, got {value}")
    log_val = math.log10(value)
    decade = math.floor(log_val)
    frac = log_val - decade           # in [0, 1)
    target = 10.0 ** frac             # in [1, 10)
    log_target = math.log10(target)
    # Candidate set: every mantissa, plus the next decade's "1.00" (=10.0).
    extended = list(mantissas) + [10.0]
    log_mantissas = [math.log10(m) for m in extended]
    best_i = min(range(len(extended)), key=lambda i: abs(log_mantissas[i] - log_target))
    return extended[best_i] * (10.0 ** decade)


def snap_to_e24(value: torch.Tensor | float) -> torch.Tensor:
    """Element-wise snap to nearest E24 (5%) preferred value."""
    return _snap_to_series(value, E24_MANTISSAS)


def snap_to_e96(value: torch.Tensor | float) -> torch.Tensor:
    """Element-wise snap to nearest E96 (1%) preferred value."""
    return _snap_to_series(value, E96_MANTISSAS)


def _snap_to_series(
    value: torch.Tensor | float, mantissas: tuple[float, ...]
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().reshape(-1).tolist()
        snapped = [_snap_scalar(float(v), mantissas) for v in flat]
        return torch.tensor(snapped, dtype=value.dtype, device=value.device).reshape(
            value.shape
        )
    return torch.tensor(_snap_scalar(float(value), mantissas))


# --------------------------------------------------------- STE autograd ops


class _STESnap(torch.autograd.Function):
    """Generic Straight-Through estimator: snap forward, pass-through backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, mantissas: tuple[float, ...]) -> torch.Tensor:  # type: ignore[override]
        return _snap_to_series(x, mantissas)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        # Straight-through: gradient of snap is identity.
        return grad_output, None


def quantize_e24(x: torch.Tensor) -> torch.Tensor:
    """Differentiable E24 snap with STE gradient."""
    return _STESnap.apply(x, E24_MANTISSAS)


def quantize_e96(x: torch.Tensor) -> torch.Tensor:
    """Differentiable E96 snap with STE gradient."""
    return _STESnap.apply(x, E96_MANTISSAS)


class E24Quant(torch.autograd.Function):
    """Public alias matching Guide v2 naming (forward = snap, backward = identity)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _snap_to_series(x, E24_MANTISSAS)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return grad_output


class E96Quant(torch.autograd.Function):
    """Public alias matching Guide v2 naming (forward = snap, backward = identity)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return _snap_to_series(x, E96_MANTISSAS)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        return grad_output


# ------------------------------------------------------------ pretty format


def format_value(value: float, unit: str) -> str:
    """Pretty-print a component value with engineering prefix.

    ``format_value(4.7e-9, 'F')`` -> ``"4.70 nF"``.
    """
    if not math.isfinite(value) or value == 0.0:
        return f"0 {unit}"
    prefixes = [
        (1.0e12, "T"), (1.0e9, "G"), (1.0e6, "M"), (1.0e3, "k"),
        (1.0, ""), (1.0e-3, "m"), (1.0e-6, "u"), (1.0e-9, "n"),
        (1.0e-12, "p"), (1.0e-15, "f"),
    ]
    for scale, prefix in prefixes:
        if abs(value) >= scale:
            return f"{value / scale:.3g} {prefix}{unit}"
    # Fallback: very small values.
    return f"{value:.3g} {unit}"
