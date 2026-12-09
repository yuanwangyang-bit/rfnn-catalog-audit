"""TB3 primal-dual constraint optimiser (research plan S5.3).

Augmented-Lagrangian style controller for named soft constraints::

    L(theta) = f(theta) + sum_i lambda_i c_i(theta)
                        + (rho / 2) * sum_i c_i(theta)^2

where every ``c_i`` is a non-negative hinge (the TB2 named constraint
convention: 0 == satisfied).  The plan's five principles map to:

1. the primal step minimises the RF objective plus
   :meth:`PrimalDualController.augmented`;
2. ``lambda_i`` performs *projected ascent on persistent violation*:
   updated only every ``update_interval`` primal steps, driven by an
   EMA of the violation (not the instantaneous value), clipped to
   ``[0, lambda_max]``;
3. ``rho`` grows only when the violation residual *stalls* across
   consecutive dual windows while still infeasible, capped at
   ``rho_max``;
4. non-differentiable hard constraints (``hard_only`` in TB2, e.g.
   datasheet) must NOT be given to this controller -- they belong to
   space pruning / export filtering;
5. when no feasible point is being approached the controller reports
   ``suspected_infeasible`` through :meth:`diagnostics` instead of
   growing ``lambda`` without bound.

The controller is solver-agnostic: it only sees named value dicts, so
it works for the Stage-Hybrid bilevel trainer (via
:func:`named_supernet_constraints`) and for any black-box loop that
can produce per-constraint violations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


# ------------------------------------------------------------ state


@dataclass
class DualState:
    """Serialisable snapshot of the dual variables (plan S5.3)."""

    lambdas: dict[str, float]
    rho: float
    violation_ema: dict[str, float]
    update_interval: int
    lambda_max: float
    step_count: int = 0
    n_dual_updates: int = 0
    rho_max: float = 64.0
    # Stall bookkeeping: total EMA violation at the last few dual
    # updates (window results), used for the rho schedule.
    recent_residuals: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lambdas": dict(self.lambdas),
            "rho": float(self.rho),
            "violation_ema": dict(self.violation_ema),
            "update_interval": int(self.update_interval),
            "lambda_max": float(self.lambda_max),
            "step_count": int(self.step_count),
            "n_dual_updates": int(self.n_dual_updates),
            "rho_max": float(self.rho_max),
        }


# ------------------------------------------------------------ controller


class PrimalDualController:
    """Projected dual ascent + stall-gated rho schedule."""

    def __init__(
        self,
        names: list[str],
        *,
        rho: float = 1.0,
        rho_max: float = 64.0,
        rho_grow: float = 2.0,
        lambda_init: float = 0.0,
        lambda_max: float = 100.0,
        update_interval: int = 10,
        ema_beta: float = 0.9,
        feas_tol: float = 1.0e-3,
        stall_windows: int = 3,
        stall_rel_improve: float = 0.05,
    ) -> None:
        if not names:
            raise ValueError("need at least one constraint name")
        self.names = list(names)
        self.state = DualState(
            lambdas={n: float(lambda_init) for n in self.names},
            rho=float(rho),
            violation_ema={n: 0.0 for n in self.names},
            update_interval=int(update_interval),
            lambda_max=float(lambda_max),
            rho_max=float(rho_max),
        )
        self.rho_grow = float(rho_grow)
        self.ema_beta = float(ema_beta)
        self.feas_tol = float(feas_tol)
        self.stall_windows = int(stall_windows)
        self.stall_rel_improve = float(stall_rel_improve)
        # TB4 deliverable: full lambda / rho trajectory, one row per
        # dual update.
        self.history: list[dict[str, Any]] = []

    # ------------------------------------------------- primal side

    def augmented(self, raw: dict[str, Any]) -> torch.Tensor:
        """Differentiable augmented-Lagrangian penalty term.

        ``raw`` values may be tensors (gradients flow) or floats; only
        names registered with the controller contribute.
        """
        total: Any = None
        st = self.state
        for name in self.names:
            if name not in raw:
                continue
            c = raw[name]
            if not torch.is_tensor(c):
                c = torch.tensor(float(c))
            term = st.lambdas[name] * c + 0.5 * st.rho * c * c
            total = term if total is None else total + term
        if total is None:
            return torch.zeros(())
        return total

    # ------------------------------------------------- dual side

    def step(self, raw: dict[str, Any]) -> None:
        """Observe one primal step's violations; maybe dual-update.

        Call once per primal iteration with detached values.
        """
        st = self.state
        st.step_count += 1
        for name in self.names:
            v = raw.get(name, 0.0)
            v = float(v.detach()) if torch.is_tensor(v) else float(v)
            st.violation_ema[name] = (
                self.ema_beta * st.violation_ema[name]
                + (1.0 - self.ema_beta) * max(v, 0.0)
            )

        if st.step_count % st.update_interval != 0:
            return
        st.n_dual_updates += 1

        # (2) projected ascent on persistent violations only.
        for name in self.names:
            ema = st.violation_ema[name]
            if ema > self.feas_tol:
                st.lambdas[name] = min(
                    st.lambdas[name] + st.rho * ema, st.lambda_max,
                )

        # (3) rho grows only when the residual stalls while infeasible.
        residual = sum(st.violation_ema.values())
        st.recent_residuals.append(residual)
        if len(st.recent_residuals) > self.stall_windows:
            st.recent_residuals.pop(0)
        if (
            len(st.recent_residuals) == self.stall_windows
            and residual > self.feas_tol
        ):
            oldest = st.recent_residuals[0]
            improved = residual < oldest * (1.0 - self.stall_rel_improve)
            if not improved:
                st.rho = min(st.rho * self.rho_grow, st.rho_max)
                st.recent_residuals.clear()

        self.history.append({
            "step": st.step_count,
            "rho": st.rho,
            "residual": residual,
            **{f"lambda_{n}": st.lambdas[n] for n in self.names},
            **{f"ema_{n}": st.violation_ema[n] for n in self.names},
        })

    # ------------------------------------------------- diagnostics

    def diagnostics(self) -> dict[str, Any]:
        """Infeasibility diagnosis (plan principle 5)."""
        st = self.state
        saturated = {
            n: st.lambdas[n] >= st.lambda_max * (1.0 - 1e-9)
            for n in self.names
        }
        violated = {
            n: st.violation_ema[n] > self.feas_tol for n in self.names
        }
        suspected = [
            n for n in self.names
            if violated[n] and (
                saturated[n] or st.rho >= st.rho_max * (1.0 - 1e-9)
            )
        ]
        return {
            "state": st.to_dict(),
            "saturated": saturated,
            "violated": violated,
            "suspected_infeasible": suspected,
            "any_suspected_infeasible": bool(suspected),
        }


# ------------------------------------------------------------ supernet path


# CellOp class name -> named training constraint axis.  Ops whose
# physical_loss is identically zero (Identity / Mult / Div / PS /
# Mixer / Filter soft bounds) fall into no axis and are skipped.
_OP_AXIS = {
    "DDSOp": "dds_nyquist",
    "AmpOp": "drive",
    "PllLoopOp": "loop_feasibility",
    "OffsetPllLoopOp": "loop_feasibility",
    "LoopMotifOp": "loop_feasibility",
}

TRAINING_CONSTRAINT_NAMES = ["dds_nyquist", "drive", "loop_feasibility"]


def named_supernet_constraints(supernet: Any) -> dict[str, torch.Tensor]:
    """Differentiable named constraint vector for a Stage-Hybrid supernet.

    Groups every slot op's aggregated ``physical_loss`` by axis
    (:data:`_OP_AXIS`) so the dual variables can specialise per
    constraint family instead of sharing one ``mu_violation`` scalar.
    The grouping is by *op*, so nothing is double-counted: each op's
    (recursive) physical_loss lands in exactly one axis.
    """
    device, dtype = supernet._device_dtype()

    def zero() -> torch.Tensor:
        return torch.zeros((), device=device, dtype=dtype)

    out: dict[str, torch.Tensor] = {
        n: zero() for n in TRAINING_CONSTRAINT_NAMES
    }

    def add(axis: str, term: Any) -> None:
        if term is not None and torch.is_tensor(term):
            out[axis] = out[axis] + term.to(
                device=device, dtype=dtype,
            ).mean()

    for mod, axis in ((supernet.xo, None), (supernet.out_amp, "drive")):
        if axis is None:
            continue
        fn = getattr(mod, "physical_loss", None)
        if callable(fn):
            add(axis, fn())

    for stage in (supernet.stage_ref, supernet.stage_syn,
                  supernet.stage_out):
        for slot in stage.slots:
            for op in slot.ops:
                axis = _OP_AXIS.get(op.__class__.__name__)
                if axis is None:
                    continue
                add(axis, op.physical_loss())
    return out


__all__ = [
    "DualState",
    "PrimalDualController",
    "TRAINING_CONSTRAINT_NAMES",
    "named_supernet_constraints",
]
