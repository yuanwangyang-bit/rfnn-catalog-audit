"""Same-checkpoint hard export + evaluation for TA1 gap diagnostics.

Research plan §4.1: at a training checkpoint we export the discrete
architecture from the *current* soft supernet state via three routes --

- ``argmax``          : per-slot argmax over trained alpha logits;
- ``sample``          : categorical samples from the alpha distributions;
- ``carrier_inject``  : forced carrier-matching syn[0] ops
  (``export_carrier_injected_topk``);

-- score every exported graph with the unified hard pipeline
(``evaluate_and_score``), and optionally re-fit the continuous (theta)
parameters for a few steps with the discrete structure pinned, to split
the relaxation gap into a *structural* part and a *parameter adaptation*
part::

    delta_relax_raw        = hard_export_score        - soft_proxy_score
    delta_relax_structural = hard_after_theta_refit   - soft_proxy_score

All functions here are side-effect free with respect to the supernet:
parameters and RNG state are snapshotted and restored, so attaching the
diagnostics to a training run keeps it step-for-step identical to an
undiagnosed run.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import torch

from rfnn.search.candidate_generator import Candidate
from rfnn.search.eval_protocol import meets_spec, violates_engineer_rules
from rfnn.search.scoring import CandidateScore, evaluate_and_score
from rfnn.search.spec import DesignSpec

EXPORT_MODES = ("argmax", "sample", "carrier_inject")

#: Per-constraint penalty fields copied off a CandidateScore for the
#: itemised-violation column of the gap trajectory (plan §4.1).
CONSTRAINT_FIELDS = (
    "filter_band_pen", "dds_clock_pen", "dds_redundant_pen",
    "dds_nyquist_pen", "f_pfd_pen", "drive_pen", "spur_floor_pen",
    "datasheet_fails",
)


@dataclass
class HardExportScore:
    """One exported discrete graph scored by the unified hard pipeline."""

    mode: str
    composite_score: float = float("inf")
    f_carrier_actual_hz: float = 0.0
    jitter_seconds: float = float("inf")
    max_spur_dbc: float = float("inf")
    meets_spec: bool = False
    engineer_violation: bool = False
    engineer_reason: str = ""
    constraints: dict[str, float] = field(default_factory=dict)
    error: str = ""
    score: CandidateScore | None = None

    @property
    def ok(self) -> bool:
        return not self.error and self.score is not None


def score_exported_graph(
    graph: Any,
    spec: DesignSpec,
    *,
    mode: str,
    resolution: int = 128,
    name: str = "",
) -> HardExportScore:
    """Score one exported FlowGraph via ``evaluate_and_score``."""
    cand = Candidate(
        name=name or f"gap:{mode}",
        family="gap_diag",
        graph=graph,
        key_knobs={"export_mode": mode},
    )
    try:
        score = evaluate_and_score(cand, spec, resolution=resolution)
    except Exception as exc:  # noqa: BLE001
        return HardExportScore(mode=mode, error=f"{type(exc).__name__}: {exc}")
    viol, reason = violates_engineer_rules(score.graph_dict, spec)
    return HardExportScore(
        mode=mode,
        composite_score=float(score.composite_score),
        f_carrier_actual_hz=float(score.f_carrier_actual),
        jitter_seconds=float(score.jitter_seconds),
        max_spur_dbc=float(score.max_spur_dbc),
        meets_spec=meets_spec(score, spec),
        engineer_violation=bool(viol),
        engineer_reason=reason,
        constraints={
            f: float(getattr(score, f, 0.0)) for f in CONSTRAINT_FIELDS
        },
        score=score,
    )


def _all_slots(supernet: Any):
    """Slot iterator that works for StageHybrid and OpenDAG supernets."""
    if hasattr(supernet, "_all_slots"):
        yield from supernet._all_slots()
    elif hasattr(supernet, "slots"):
        yield from supernet.slots
    else:  # pragma: no cover - unknown supernet layout
        raise TypeError(
            f"unsupported supernet type {type(supernet).__name__}"
        )


def evaluate_checkpoint_exports(
    supernet: Any,
    spec: DesignSpec,
    *,
    n_samples: int = 3,
    sample_temperature: float = 1.0,
    k_inject: int = 2,
    resolution: int = 128,
    generator: torch.Generator | None = None,
) -> dict[str, list[HardExportScore]]:
    """Hard-score argmax / sampled / carrier-injected exports of one
    checkpoint.

    ``generator`` must be independent from the trainer's RNG stream.
    The whole call runs inside ``torch.random.fork_rng`` so any implicit
    use of the global RNG cannot perturb the ongoing training.
    """
    results: dict[str, list[HardExportScore]] = {m: [] for m in EXPORT_MODES}
    with torch.random.fork_rng(devices=[]):
        with torch.no_grad():
            # -- argmax
            try:
                g = supernet.export_flow_graph()
                results["argmax"].append(score_exported_graph(
                    g, spec, mode="argmax", resolution=resolution,
                ))
            except Exception as exc:  # noqa: BLE001
                results["argmax"].append(HardExportScore(
                    mode="argmax", error=f"{type(exc).__name__}: {exc}",
                ))

            # -- categorical samples
            sample_fn = getattr(supernet, "sample_and_export", None)
            if callable(sample_fn):
                for i in range(int(n_samples)):
                    try:
                        g = sample_fn(
                            generator, temperature=float(sample_temperature),
                        )
                        results["sample"].append(score_exported_graph(
                            g, spec, mode="sample", resolution=resolution,
                            name=f"gap:sample{i}",
                        ))
                    except Exception as exc:  # noqa: BLE001
                        results["sample"].append(HardExportScore(
                            mode="sample",
                            error=f"{type(exc).__name__}: {exc}",
                        ))

            # -- carrier injection
            inject_fn = getattr(supernet, "export_carrier_injected_topk", None)
            if callable(inject_fn):
                try:
                    graphs = inject_fn(k=int(k_inject))
                except Exception as exc:  # noqa: BLE001
                    graphs = []
                    results["carrier_inject"].append(HardExportScore(
                        mode="carrier_inject",
                        error=f"{type(exc).__name__}: {exc}",
                    ))
                for i, g in enumerate(graphs):
                    results["carrier_inject"].append(score_exported_graph(
                        g, spec, mode="carrier_inject",
                        resolution=resolution, name=f"gap:inject{i}",
                    ))
    return results


def best_of(exports: list[HardExportScore]) -> HardExportScore | None:
    """Lowest-composite successful export (None if all failed)."""
    ok = [e for e in exports if e.ok]
    if not ok:
        return None
    return min(ok, key=lambda e: e.composite_score)


# ---------------------------------------------------------------- theta refit


def _pin_alphas_to_argmax(supernet: Any, *, bias: float = 30.0) -> None:
    """Overwrite alpha logits with a sharp one-hot at the argmax indices.

    With a logit margin of ``bias`` the Gumbel noise (std ~1.3) cannot
    flip the choice, so soft forward passes behave as the pinned
    discrete architecture while theta stays trainable.
    """
    with torch.no_grad():
        for slot in _all_slots(supernet):
            op_i = slot.argmax_op_idx()
            slot.alpha_op.zero_()
            slot.alpha_op[op_i] = bias
            n = max(int(getattr(slot, "n_predecessors", 1)), 1)
            pred_i = slot.argmax_pred_idx()
            slot.alpha_pred.zero_()
            slot.alpha_pred[min(pred_i, n - 1)] = bias
            pred2_i = slot.argmax_pred2_idx()
            slot.alpha_pred2.zero_()
            slot.alpha_pred2[min(pred2_i, n - 1)] = bias


def theta_refit_and_score(
    supernet: Any,
    spec: DesignSpec,
    *,
    refit_steps: int = 15,
    lr: float = 5.0e-3,
    tau: float = 0.05,
    resolution: int = 128,
    seed: int = 0,
    offsets_hz: torch.Tensor | None = None,
) -> HardExportScore:
    """Short theta-only refit with the discrete structure pinned, then a
    hard re-score of the refitted argmax export.

    The supernet's full parameter state is snapshotted before and
    restored after, so this is safe to call from a training checkpoint
    callback.
    """
    from rfnn.search.open_dag_supernet import _spec_loss

    state_backup = copy.deepcopy(supernet.state_dict())
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            gen = torch.Generator().manual_seed(int(seed))

            _pin_alphas_to_argmax(supernet)

            alpha_ids = set()
            for slot in _all_slots(supernet):
                alpha_ids.update(
                    id(p) for p in
                    (slot.alpha_op, slot.alpha_pred, slot.alpha_pred2)
                )
            theta_params = [
                p for p in supernet.parameters() if id(p) not in alpha_ids
            ]

            if offsets_hz is None:
                offsets_hz = torch.logspace(1.0, 7.0, 128)

            if theta_params and int(refit_steps) > 0:
                opt = torch.optim.Adam(theta_params, lr=float(lr))
                for _ in range(int(refit_steps)):
                    opt.zero_grad(set_to_none=True)
                    out, _ = supernet(
                        offsets_hz, tau=float(tau), generator=gen,
                    )
                    loss = _spec_loss(
                        out, spec=spec, f_actual_hz=out.f_center.mean(),
                    )
                    phys_fn = getattr(supernet, "physical_loss", None)
                    lam = float(getattr(spec, "lambda_phys", 0.0) or 0.0)
                    if callable(phys_fn) and lam > 0:
                        loss = loss + lam * phys_fn()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                graph = supernet.export_flow_graph()
            return score_exported_graph(
                graph, spec, mode="theta_refit", resolution=resolution,
            )
    except Exception as exc:  # noqa: BLE001
        return HardExportScore(
            mode="theta_refit", error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        supernet.load_state_dict(state_backup)
