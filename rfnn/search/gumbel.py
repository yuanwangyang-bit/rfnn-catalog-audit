"""Gumbel-Softmax discrete relaxation (Guide v2 §5.1).

Given logits ``alpha = (alpha_1, ..., alpha_N)`` over ``N`` discrete choices,
we compute differentiable mixing weights via

    y_i = exp((alpha_i + g_i) / tau) / sum_j exp((alpha_j + g_j) / tau)
        with g_i ~ Gumbel(0, 1)

For ``tau -> 0`` the distribution concentrates on the argmax (hard sample);
for ``tau -> inf`` it becomes uniform. The standard "Straight-Through"
trick :func:`gumbel_softmax_st` returns a one-hot vector in the forward
pass while keeping the soft gradient on the backward pass, so the
super-net can be trained as a *single discrete arch* in evaluation while
still receiving gradients in training.

We also export :func:`anneal_tau_cosine` (the schedule called out in v2
§7.1) and :func:`sample_gumbel`, exposed separately so callers can pre-draw
noise for variance-reduction tricks.
"""

from __future__ import annotations

import math

import torch

_EPS = 1.0e-20


def sample_gumbel(shape: torch.Size, *, device=None, dtype=torch.float32,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Draw i.i.d. Gumbel(0,1) noise of the requested shape."""
    u = torch.rand(shape, device=device, dtype=dtype, generator=generator)
    return -torch.log((-torch.log(u.clamp_min(_EPS))).clamp_min(_EPS))


def gumbel_softmax(
    logits: torch.Tensor,
    tau: float | torch.Tensor,
    *,
    hard: bool = False,
    dim: int = -1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Differentiable Gumbel-Softmax sample.

    Parameters
    ----------
    logits:
        Unnormalised log-probabilities of shape ``[..., N]``.
    tau:
        Temperature. Smaller -> sharper. Must be > 0.
    hard:
        If True, return the one-hot ``argmax`` in the forward pass while
        keeping the soft gradient (Straight-Through Estimator).
    dim:
        Axis to softmax over.
    generator:
        Optional ``torch.Generator`` for reproducible sampling.
    """
    if not isinstance(tau, torch.Tensor):
        tau_v = float(tau)
        if tau_v <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau_v}")
    g = sample_gumbel(logits.shape, device=logits.device,
                      dtype=logits.dtype, generator=generator)
    y_soft = torch.softmax((logits + g) / tau, dim=dim)
    if not hard:
        return y_soft
    # Straight-through one-hot.
    idx = y_soft.argmax(dim=dim, keepdim=True)
    y_hard = torch.zeros_like(y_soft).scatter_(dim, idx, 1.0)
    return (y_hard - y_soft).detach() + y_soft


def gumbel_softmax_st(
    logits: torch.Tensor,
    tau: float | torch.Tensor,
    *,
    dim: int = -1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Convenience: hard one-hot Straight-Through sample."""
    return gumbel_softmax(logits, tau, hard=True, dim=dim, generator=generator)


def anneal_tau_cosine(
    epoch: int,
    *,
    epochs: int,
    tau_start: float = 5.0,
    tau_end: float = 0.1,
) -> float:
    """Cosine anneal of the Gumbel temperature (Guide v2 §7.1).

    Returns ``tau_start`` at ``epoch=0`` and ``tau_end`` at ``epoch=epochs-1``,
    with a smooth half-cosine in between.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if epochs == 1:
        return float(tau_end)
    t = epoch / (epochs - 1)
    t = max(min(t, 1.0), 0.0)
    return float(tau_end + 0.5 * (tau_start - tau_end) * (1.0 + math.cos(math.pi * t)))


def alpha_to_probs(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Deterministic softmax of architecture logits (no Gumbel noise)."""
    return torch.softmax(logits, dim=dim)
