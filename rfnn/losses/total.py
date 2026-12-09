"""Total weighted multi-objective loss with z-score normalization (Guide v2 §6.5).

The four task losses introduced in M4 - PN mask, spur LSE, integrated jitter,
and (later) complexity / BOM - have wildly different magnitudes (dB^2 vs.
log-ratio vs. unitless count). We normalize each by a configurable
``(mu, sigma)`` so the optimizer sees comparable scales:

    z_k = (L_k - mu_k) / sigma_k
    L_task = sum_k w_k * z_k

A separate Lagrangian-style term ``mu_violation * sum(physical_loss)`` carries
hard physics constraints (phase margin, component bounds). We update
``mu_violation`` outside this function according to the running mean of the
constraint violation - that's a training-loop concern.

This module is **deliberately tiny**: it's a thin combinator. The interesting
schedule logic (LR cosine, tau anneal, mu update) belongs to the training
script.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class LossNormStats:
    """Running mean / std for z-score normalization of each loss component.

    ``mean`` and ``std`` map a loss key (string) to a scalar tensor. ``std``
    is clamped to ``min_std`` to avoid explosions when the component hasn't
    been observed yet.
    """

    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)
    min_std: float = 1.0e-3

    def normalize(self, key: str, value: torch.Tensor) -> torch.Tensor:
        mu = self.mean.get(key, 0.0)
        sigma = max(self.std.get(key, 1.0), self.min_std)
        return (value - mu) / sigma

    def update(
        self,
        key: str,
        observation: torch.Tensor,
        momentum: float = 0.05,
    ) -> None:
        """Exponential moving average update of mean / std (call each step)."""
        v = float(observation.detach().cpu())
        old_mu = self.mean.get(key, v)
        new_mu = (1.0 - momentum) * old_mu + momentum * v
        old_var = max(self.std.get(key, 1.0), self.min_std) ** 2
        new_var = (1.0 - momentum) * old_var + momentum * (v - new_mu) ** 2
        self.mean[key] = new_mu
        self.std[key] = max(new_var ** 0.5, self.min_std)


def total_loss(
    components: dict[str, torch.Tensor],
    weights: dict[str, float],
    *,
    norm: LossNormStats | None = None,
    physical_loss: torch.Tensor | None = None,
    mu_violation: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine task losses with z-score normalization + Lagrangian physics term.

    Parameters
    ----------
    components:
        Mapping ``{name: scalar_loss}``. Names must match keys in ``weights``.
    weights:
        Per-component scalar weight ``w_k``.
    norm:
        Optional :class:`LossNormStats` for z-score normalization. If
        ``None`` we use the raw values (M4 demo / unit tests).
    physical_loss:
        Aggregated physics-constraint loss (e.g. phase-margin hinge). The
        total adds ``mu_violation * physical_loss``.
    mu_violation:
        Lagrangian multiplier for the physics term (caller updates it).

    Returns
    -------
    total:
        Scalar autograd tensor (the loss to ``.backward()`` on).
    breakdown:
        Plain-Python dict ``{name: float}`` for logging (post-normalization).
    """
    if not components:
        raise ValueError("components dict is empty")

    breakdown: dict[str, float] = {}
    total: torch.Tensor | None = None
    for k, v in components.items():
        w = float(weights.get(k, 0.0))
        if w == 0.0:
            breakdown[k] = float(v.detach())
            continue
        z = norm.normalize(k, v) if norm is not None else v
        contribution = w * z
        breakdown[k] = float(z.detach())
        total = contribution if total is None else total + contribution

    if total is None:
        # All weights were zero; return a tracked zero with grad capability.
        anchor = next(iter(components.values()))
        total = anchor * 0.0

    if physical_loss is not None:
        total = total + float(mu_violation) * physical_loss
        breakdown["physical"] = float(physical_loss.detach())

    return total, breakdown


def update_lagrangian(
    mu: float,
    constraint_violation: float,
    *,
    growth: float = 1.5,
    decay: float = 0.95,
    mu_min: float = 1.0e-3,
    mu_max: float = 1.0e3,
) -> float:
    """Adaptive Lagrangian multiplier update (Guide v2 §7.1).

    If the constraint is violated (``> 0``), grow ``mu`` by ``growth``;
    otherwise shrink slightly. Clamped to ``[mu_min, mu_max]``.
    """
    new_mu = mu * growth if constraint_violation > 0.0 else mu * decay
    return float(max(min(new_mu, mu_max), mu_min))
