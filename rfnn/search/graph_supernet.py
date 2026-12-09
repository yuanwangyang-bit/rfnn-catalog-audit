"""Graph-level differentiable architecture super-nets (M12).

Two super-nets ship in M12:

* :class:`MacroSuperNet` (M12.1) -- a top-level Gumbel-Softmax over the
  five M11 family templates (PLL, DDS chain, heterodyne, phased array,
  reference distribution). The loss is a *soft mixture* of per-family
  spec-violation losses; gradients flow through both the per-family
  leaf parameters (θ) and the family logits (α). After training, the
  argmax family is exported as a baked :class:`FlowGraph`.

* :class:`DAGCellSuperNet` (M12.2) -- a fixed Source -> Multiplier ->
  ProcessCell x 3 -> OutputAmp scaffold where each cell is a
  Gumbel-Softmax slot picking among compatible RF node types. All
  process cells preserve carrier, so soft-mixed L_lin tensors stay
  physically well-defined.

Both super-nets share the same training entry point:
:func:`bilevel_train`, which alternates ``θ`` and ``α`` Adam steps and
anneals the Gumbel temperature on a half-cosine schedule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

from rfnn.core.spectrum import SpectrumObject
from rfnn.search.family_sim import (
    DDSChainFamilySim,
    FamilySimulator,
    HeterodyneFamilySim,
    PhasedArrayFamilySim,
    PLLFamilySim,
    RefDistFamilySim,
    best_heterodyne_knobs,
    best_phased_array_knobs,
    feasible_families,
)
from rfnn.search.gumbel import anneal_tau_cosine, gumbel_softmax

if TYPE_CHECKING:
    from rfnn.io.flow_graph import FlowGraph
    from rfnn.search.spec import DesignSpec


# ============================================================ helpers


def _family_loss(
    spec_obj: SpectrumObject,
    *,
    spec: DesignSpec,
    f_actual_hz: float,
    weights: dict[str, float],
) -> torch.Tensor:
    """Spec-violation loss for one family forward (scalar tensor).

    Combines hinge penalties on jitter, optional PN mask, carrier
    mismatch, and a constant cost regulariser. Scale-free: each term is
    a log10 ratio so 10x off costs 1.0.
    """
    f_low, f_high = spec.jitter_band_hz

    # ----- jitter (band-limited integral) — fully differentiable
    in_band = (spec_obj.offsets >= float(f_low)) & (spec_obj.offsets <= float(f_high))
    f = spec_obj.offsets[in_band]
    L = spec_obj.L_lin[..., in_band]
    df = f[1:] - f[:-1]
    integ = 0.5 * (L[..., 1:] + L[..., :-1])
    sigma_phi2 = 2.0 * (integ * df).sum(dim=-1)
    omega0 = 2.0 * math.pi * float(f_actual_hz)
    sigma_t = (sigma_phi2 / (omega0 ** 2 + 1e-30)).clamp_min(0.0).sqrt()
    jitter_loss = torch.log10(sigma_t.clamp_min(1e-30)
                              / float(spec.jitter_seconds_target)).clamp_min(0.0).mean()

    # ----- PN mask — log10 violation per pin, summed
    mask_loss = jitter_loss.new_zeros(())
    if spec.pn_mask_dbc_hz:
        # Convert L_lin to dBc/Hz (log space) and compare against pins.
        L_dbc = 10.0 * torch.log10(spec_obj.L_lin.clamp_min(1e-30))
        for off_hz, target_dbc in spec.pn_mask_dbc_hz.items():
            # Snap to nearest grid point (no interpolation needed for soft loss).
            idx = int(torch.argmin((spec_obj.offsets - float(off_hz)).abs()))
            actual = L_dbc[..., idx].mean()
            excess = (actual - float(target_dbc)).clamp_min(0.0)
            mask_loss = mask_loss + excess / 10.0  # 10 dB excess -> 1.0

    # ----- carrier — log-magnitude miss (strong gradient at multi-decade
    # mismatches) plus a small bounded relative term to keep the gradient
    # smooth near the target.
    f_target = float(spec.f_carrier_hz)
    f_safe = max(float(f_actual_hz), 1.0)
    import math as _math
    log_ratio = _math.log10(f_safe / f_target)
    rel_err = (float(f_actual_hz) - f_target) / f_target
    carrier_loss = jitter_loss.new_tensor(
        log_ratio ** 2 + 0.1 * min(rel_err ** 2, 1.0)
    )

    # ----- cost — placeholder constant per family (refined below by caller)
    cost_loss = jitter_loss.new_zeros(())

    return (
        float(weights.get("jitter", 1.0))   * jitter_loss
        + float(weights.get("mask", 0.5))   * mask_loss
        + float(weights.get("carrier", 2.0)) * carrier_loss
        + float(weights.get("cost", 0.1))    * cost_loss
    )


# ============================================================ MacroSuperNet


class MacroSuperNet(nn.Module):
    """Top-level Gumbel-Softmax over M11 family templates.

    The macro super-net keeps one :class:`FamilySimulator` per active
    family (filtered by :func:`feasible_families`) plus a single
    ``alpha_family`` logit vector. Forward returns the dictionary of
    per-family ``(f_actual, L_lin)`` pairs; training is driven by
    :func:`bilevel_train` which mixes the per-family losses by
    Gumbel-Softmax weights.
    """

    def __init__(self, design_spec: DesignSpec, *, batch: int = 1) -> None:
        super().__init__()
        self.design_spec = design_spec
        self.batch = int(batch)
        self.families: list[str] = feasible_families(design_spec.f_carrier_hz)
        if not self.families:
            raise ValueError(
                f"no feasible family for f_carrier_hz={design_spec.f_carrier_hz:.3e};"
                " widen the target frequency"
            )

        f_target = design_spec.f_carrier_hz
        sims: list[FamilySimulator] = []
        for fam in self.families:
            if fam == "pll":
                sims.append(PLLFamilySim(f_carrier_hz=f_target, batch=batch))
            elif fam == "dds_chain":
                sims.append(DDSChainFamilySim(f_carrier_hz=f_target, batch=batch))
            elif fam == "heterodyne":
                n, f_if, f_xo = best_heterodyne_knobs(f_target)
                sims.append(HeterodyneFamilySim(
                    f_carrier_hz=f_target, f_xo_hz=f_xo,
                    lo_mult_n=n, f_if_hz=f_if, batch=batch,
                ))
            elif fam == "phased_array":
                n, f_xo = best_phased_array_knobs(f_target)
                sims.append(PhasedArrayFamilySim(
                    f_carrier_hz=f_target, f_xo_hz=f_xo,
                    lo_mult_n=n, batch=batch,
                ))
            elif fam == "reference_distribution":
                sims.append(RefDistFamilySim(
                    f_carrier_hz=f_target, num_outputs=4, batch=batch,
                ))
        self.sims = nn.ModuleList(sims)

        # Family logits — initialised flat (uniform prior).
        self.alpha_family = nn.Parameter(torch.zeros(len(self.families)))

        # Per-family cost (number of nodes, normalised).
        self._cost = torch.tensor(
            [_family_node_count(f) for f in self.families], dtype=torch.float32,
        ) / 8.0

    # --------------------------------------------------------- introspect

    def family_weights(
        self, tau: float = 1.0, *, hard: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample (or argmax) Gumbel-Softmax weights over families."""
        return gumbel_softmax(
            self.alpha_family, tau, hard=hard, generator=generator,
        )

    def forward(
        self, offsets_hz: torch.Tensor, *, tau: float = 1.0,
    ) -> dict[str, SpectrumObject]:
        """Run *all* family forwards; return their spectra by name."""
        return {
            fam: self.sims[i](offsets_hz)
            for i, fam in enumerate(self.families)
        }

    def composite_loss(
        self,
        offsets_hz: torch.Tensor,
        *,
        tau: float,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        """Soft-mixed family loss + per-family losses + family weights.

        Each family contributes ``L_fam = _family_loss(family_forward)``;
        the macro loss is ``sum_i w_i * L_fam_i + lambda_cost * w_i *
        cost_i`` so the optimiser is incentivised to pick *cheaper*
        families when their spec losses tie.
        """
        w = self.family_weights(tau, hard=False, generator=generator)
        per_family: dict[str, torch.Tensor] = {}
        for i, fam in enumerate(self.families):
            spec_out = self.sims[i](offsets_hz)
            f_actual = self.sims[i].f_carrier_actual_hz
            per_family[fam] = _family_loss(
                spec_out, spec=self.design_spec,
                f_actual_hz=f_actual, weights=self.design_spec.weights,
            )

        loss_stack = torch.stack(list(per_family.values()))            # [F]
        spec_loss = (w * loss_stack).sum()
        cost = self._cost.to(loss_stack.device).to(loss_stack.dtype)
        cost_loss = float(self.design_spec.weights.get("cost", 0.1)) \
            * (w * cost).sum()
        return spec_loss + cost_loss, per_family, w

    def export_winner(self) -> tuple[str, FlowGraph]:
        """Argmax over ``alpha_family`` -> baked FlowGraph for the winner."""
        with torch.no_grad():
            idx = int(self.alpha_family.argmax())
        winner = self.families[idx]
        graph = self.sims[idx].to_flow_graph()
        return winner, graph


def _family_node_count(family: str) -> int:
    return {
        "pll":                    7,
        "dds_chain":              4,
        "heterodyne":             6,
        "phased_array":           5,
        "reference_distribution": 3,
    }.get(family, 5)


# ============================================================ bilevel train


@dataclass
class TrainHistory:
    """Per-step metrics recorded during :func:`bilevel_train`."""

    losses: list[float]
    family_weights: list[list[float]]   # [steps, F]
    family_losses: list[dict[str, float]]
    taus: list[float]
    final_alpha: list[float]
    winner: str

    def to_dict(self) -> dict:
        return {
            "losses":         self.losses,
            "family_weights": self.family_weights,
            "family_losses":  self.family_losses,
            "taus":           self.taus,
            "final_alpha":    self.final_alpha,
            "winner":         self.winner,
        }


def bilevel_train(
    supernet: MacroSuperNet,
    *,
    offsets_hz: torch.Tensor | None = None,
    n_steps: int = 200,
    lr_theta: float = 5.0e-3,
    lr_alpha: float = 5.0e-2,
    tau_start: float = 5.0,
    tau_end: float = 0.2,
    seed: int | None = None,
    log_every: int = 25,
    verbose: bool = False,
) -> TrainHistory:
    """Bilevel θ/α Adam training loop for any :class:`MacroSuperNet`.

    Each step samples Gumbel weights at the cosine-annealed temperature,
    computes the soft-mixed spec loss, then runs *one* optimiser step on
    θ followed by *one* on α (interleaved single-step bilevel).
    """
    if offsets_hz is None:
        offsets_hz = torch.logspace(1.0, 8.0, 256)

    theta_params: list[nn.Parameter] = []
    for p in supernet.parameters():
        if p is supernet.alpha_family:
            continue
        theta_params.append(p)
    opt_theta = torch.optim.Adam(theta_params, lr=lr_theta)
    opt_alpha = torch.optim.Adam([supernet.alpha_family], lr=lr_alpha)

    gen: torch.Generator | None = None
    if seed is not None:
        gen = torch.Generator(device=offsets_hz.device).manual_seed(int(seed))

    history = TrainHistory(
        losses=[], family_weights=[], family_losses=[],
        taus=[], final_alpha=[], winner="",
    )

    for step in range(int(n_steps)):
        tau = anneal_tau_cosine(
            step, epochs=int(n_steps), tau_start=tau_start, tau_end=tau_end,
        )
        # ---------- θ step
        opt_theta.zero_grad(set_to_none=True)
        loss, per_family, w = supernet.composite_loss(
            offsets_hz, tau=tau, generator=gen,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(theta_params, max_norm=10.0)
        opt_theta.step()

        # ---------- α step (fresh sample so its grad isn't stale)
        opt_alpha.zero_grad(set_to_none=True)
        loss_a, _, w_a = supernet.composite_loss(
            offsets_hz, tau=tau, generator=gen,
        )
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_([supernet.alpha_family], max_norm=5.0)
        opt_alpha.step()

        # ---------- bookkeeping
        history.losses.append(float(loss.detach()))
        history.family_weights.append([float(x) for x in w.detach()])
        history.family_losses.append(
            {k: float(v.detach()) for k, v in per_family.items()}
        )
        history.taus.append(float(tau))

        if verbose and (step % log_every == 0 or step == n_steps - 1):
            wf = ", ".join(
                f"{fam}={float(w[i]):.2f}" for i, fam in enumerate(supernet.families)
            )
            print(f"  step {step:4d}  τ={tau:.2f}  loss={float(loss):.4f}  α: {wf}")

    history.final_alpha = [float(x) for x in supernet.alpha_family.detach()]
    winner, _ = supernet.export_winner()
    history.winner = winner
    return history
