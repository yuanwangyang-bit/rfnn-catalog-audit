"""TA1 soft-to-hard relaxation-gap diagnostics (research plan §4.1).

Per training checkpoint we record:

- ``tau``, per-slot alpha probabilities and entropies;
- the soft proxy loss and soft expected carrier;
- hard scores of argmax / categorical-sample / carrier-injection exports
  (same checkpoint, unified ``evaluate_and_score`` pipeline);
- the hard score after a short structure-pinned theta refit;
- itemised constraint penalties and engineer violations;
- ``delta_relax_raw``        = hard_export_score      - soft_proxy_score
- ``delta_relax_structural`` = hard_after_theta_refit - soft_proxy_score

Soft proxy metrics and hard evaluation metrics are kept in strictly
separate columns (``soft_*`` vs ``hard_*``); the soft loss must never be
quoted as a performance result (plan §2.1).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from rfnn.search.export_evaluation import (
    HardExportScore,
    best_of,
    evaluate_checkpoint_exports,
    theta_refit_and_score,
)
from rfnn.search.spec import DesignSpec

# ------------------------------------------------------------ alpha stats


@dataclass
class SlotAlphaStat:
    """Softmax statistics of one slot's architecture logits."""

    slot: str                    # e.g. "ref_0", "syn_2"
    chosen_kind: str
    entropy: float               # nats, softmax(alpha_op)
    max_prob: float
    probs: list[float] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)


def _iter_named_slots(supernet: Any):
    """Yield ``(name, slot)`` for StageHybrid or OpenDAG supernets."""
    stages = []
    for attr in ("stage_ref", "stage_syn", "stage_out"):
        st = getattr(supernet, attr, None)
        if st is not None:
            stages.append(st)
    if stages:
        for stage in stages:
            for i, slot in enumerate(stage.slots):
                yield f"{stage.name}_{i}", slot
        return
    slots = getattr(supernet, "slots", None)
    if slots is not None:
        for i, slot in enumerate(slots):
            yield f"slot_{i}", slot
        return
    raise TypeError(f"unsupported supernet type {type(supernet).__name__}")


def collect_alpha_stats(supernet: Any) -> list[SlotAlphaStat]:
    stats: list[SlotAlphaStat] = []
    with torch.no_grad():
        for name, slot in _iter_named_slots(supernet):
            probs = torch.softmax(slot.alpha_op, dim=0)
            p = probs.clamp_min(1e-12)
            entropy = float(-(p * p.log()).sum())
            stats.append(SlotAlphaStat(
                slot=name,
                chosen_kind=slot.chosen_kind(),
                entropy=entropy,
                max_prob=float(probs.max()),
                probs=[float(x) for x in probs],
                kinds=list(getattr(slot, "op_kinds", [])),
            ))
    return stats


# ------------------------------------------------------------ gap record


@dataclass
class GapRecord:
    """One checkpoint row of the gap trajectory.

    ``soft_*`` columns are proxy metrics (Gumbel-soft forward); every
    ``hard_*`` column comes from the unified discrete evaluation
    pipeline.  Scores are composite (lower = better).
    """

    step: int
    tau: float
    # ---- soft proxy side
    soft_loss: float
    soft_carrier_hz: float
    # ---- alpha statistics
    alpha_entropy_mean: float
    alpha_entropy_max: float
    alpha_max_prob_min: float
    alpha_stats_json: str = ""
    # ---- hard side (argmax export = primary path)
    hard_argmax_score: float = float("nan")
    hard_argmax_carrier_hz: float = float("nan")
    hard_argmax_meets_spec: bool = False
    hard_argmax_engineer_violation: bool = False
    hard_argmax_constraints_json: str = ""
    # ---- hard side (alternative exports)
    hard_sample_best_score: float = float("nan")
    hard_sample_n_ok: int = 0
    hard_inject_best_score: float = float("nan")
    hard_inject_n_ok: int = 0
    hard_best_score: float = float("nan")
    hard_best_mode: str = ""
    # ---- theta refit
    hard_after_theta_refit_score: float = float("nan")
    # ---- deltas (plan §4.1 definitions)
    delta_relax_raw: float = float("nan")
    delta_relax_structural: float = float("nan")
    # ---- bookkeeping
    n_hard_evaluated: int = 0
    errors: str = ""


@dataclass
class GapTrajectory:
    """Collected gap records for one training run, CSV-serialisable."""

    case_id: str = ""
    seed: int | None = None
    method: str = "stage_hybrid"
    spec_hash: str = ""
    records: list[GapRecord] = field(default_factory=list)

    def add(self, record: GapRecord) -> None:
        self.records.append(record)

    @property
    def n_hard_evaluated(self) -> int:
        return sum(r.n_hard_evaluated for r in self.records)

    def to_rows(self) -> list[dict[str, Any]]:
        meta = {
            "case_id": self.case_id,
            "seed": self.seed,
            "method": self.method,
            "spec_hash": self.spec_hash,
        }
        return [{**meta, **asdict(r)} for r in self.records]

    def write_csv(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.to_rows()
        if not rows:
            path.write_text("", encoding="utf-8")
            return path
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def summary(self) -> dict[str, Any]:
        recs = self.records
        finite_raw = [
            r.delta_relax_raw for r in recs
            if math.isfinite(r.delta_relax_raw)
        ]
        finite_struct = [
            r.delta_relax_structural for r in recs
            if math.isfinite(r.delta_relax_structural)
        ]
        return {
            "case_id": self.case_id,
            "seed": self.seed,
            "method": self.method,
            "n_checkpoints": len(recs),
            "n_hard_evaluated": self.n_hard_evaluated,
            "final_delta_relax_raw": finite_raw[-1] if finite_raw else None,
            "final_delta_relax_structural": (
                finite_struct[-1] if finite_struct else None
            ),
            "mean_delta_relax_raw": (
                sum(finite_raw) / len(finite_raw) if finite_raw else None
            ),
            "final_alpha_entropy_mean": (
                recs[-1].alpha_entropy_mean if recs else None
            ),
            "any_hard_argmax_meets_spec": any(
                r.hard_argmax_meets_spec for r in recs
            ),
        }


# ------------------------------------------------------------ diagnostics


class GapDiagnostics:
    """Checkpoint callback computing one :class:`GapRecord` per call.

    Attach to ``train_stage_hybrid_supernet`` /
    ``train_open_dag_supernet`` via ``checkpoint_callback=diag`` (the
    instance is callable with the trainer's payload dict).

    The callback uses its own RNG (``seed``) and restores all supernet
    state, so training trajectories are unchanged by the diagnostics.
    """

    def __init__(
        self,
        spec: DesignSpec,
        *,
        case_id: str = "",
        seed: int | None = None,
        method: str = "stage_hybrid",
        spec_hash: str = "",
        n_samples: int = 3,
        sample_temperature: float = 1.0,
        k_inject: int = 2,
        resolution: int = 128,
        refit_steps: int = 15,
        refit_lr: float = 5.0e-3,
        include_full_probs: bool = False,
    ) -> None:
        self.spec = spec
        self.n_samples = int(n_samples)
        self.sample_temperature = float(sample_temperature)
        self.k_inject = int(k_inject)
        self.resolution = int(resolution)
        self.refit_steps = int(refit_steps)
        self.refit_lr = float(refit_lr)
        self.include_full_probs = bool(include_full_probs)
        self._rng_seed = 0 if seed is None else int(seed)
        self.trajectory = GapTrajectory(
            case_id=case_id, seed=seed, method=method, spec_hash=spec_hash,
        )

    # -- callback protocol -------------------------------------------------

    def __call__(self, payload: dict[str, Any]) -> None:
        step = int(payload["step"])
        supernet = payload["supernet"]
        record = self.compute_record(
            supernet,
            step=step,
            tau=float(payload["tau"]),
            soft_loss=float(payload["soft_loss"]),
            soft_carrier_hz=float(payload.get("soft_carrier_hz", float("nan"))),
        )
        self.trajectory.add(record)

    # -- core ---------------------------------------------------------------

    def compute_record(
        self,
        supernet: Any,
        *,
        step: int,
        tau: float,
        soft_loss: float,
        soft_carrier_hz: float,
    ) -> GapRecord:
        errors: list[str] = []

        stats = collect_alpha_stats(supernet)
        entropies = [s.entropy for s in stats] or [float("nan")]
        alpha_json = json.dumps([
            {
                "slot": s.slot,
                "chosen": s.chosen_kind,
                "entropy": round(s.entropy, 4),
                "max_prob": round(s.max_prob, 4),
                **(
                    {"probs": [round(p, 4) for p in s.probs],
                     "kinds": s.kinds}
                    if self.include_full_probs else {}
                ),
            }
            for s in stats
        ])

        gen = torch.Generator().manual_seed(self._rng_seed + 7919 * (step + 1))
        exports = evaluate_checkpoint_exports(
            supernet, self.spec,
            n_samples=self.n_samples,
            sample_temperature=self.sample_temperature,
            k_inject=self.k_inject,
            resolution=self.resolution,
            generator=gen,
        )
        for mode, lst in exports.items():
            for e in lst:
                if e.error:
                    errors.append(f"{mode}: {e.error}")

        argmax = best_of(exports["argmax"])
        sample_best = best_of(exports["sample"])
        inject_best = best_of(exports["carrier_inject"])
        all_ok = [
            e for lst in exports.values() for e in lst if e.ok
        ]
        overall = min(all_ok, key=lambda e: e.composite_score) if all_ok else None

        refit: HardExportScore | None = None
        if self.refit_steps > 0:
            refit = theta_refit_and_score(
                supernet, self.spec,
                refit_steps=self.refit_steps,
                lr=self.refit_lr,
                resolution=self.resolution,
                seed=self._rng_seed + step,
            )
            if refit.error:
                errors.append(f"theta_refit: {refit.error}")

        n_hard = sum(1 for lst in exports.values() for e in lst if e.ok)
        if refit is not None and refit.ok:
            n_hard += 1

        hard_argmax = argmax.composite_score if argmax else float("nan")
        hard_refit = (
            refit.composite_score if (refit and refit.ok) else float("nan")
        )
        return GapRecord(
            step=step,
            tau=tau,
            soft_loss=soft_loss,
            soft_carrier_hz=soft_carrier_hz,
            alpha_entropy_mean=float(sum(entropies) / len(entropies)),
            alpha_entropy_max=float(max(entropies)),
            alpha_max_prob_min=(
                min(s.max_prob for s in stats) if stats else float("nan")
            ),
            alpha_stats_json=alpha_json,
            hard_argmax_score=hard_argmax,
            hard_argmax_carrier_hz=(
                argmax.f_carrier_actual_hz if argmax else float("nan")
            ),
            hard_argmax_meets_spec=bool(argmax and argmax.meets_spec),
            hard_argmax_engineer_violation=bool(
                argmax and argmax.engineer_violation
            ),
            hard_argmax_constraints_json=(
                json.dumps(argmax.constraints) if argmax else ""
            ),
            hard_sample_best_score=(
                sample_best.composite_score if sample_best else float("nan")
            ),
            hard_sample_n_ok=sum(1 for e in exports["sample"] if e.ok),
            hard_inject_best_score=(
                inject_best.composite_score if inject_best else float("nan")
            ),
            hard_inject_n_ok=sum(
                1 for e in exports["carrier_inject"] if e.ok
            ),
            hard_best_score=(
                overall.composite_score if overall else float("nan")
            ),
            hard_best_mode=overall.mode if overall else "",
            hard_after_theta_refit_score=hard_refit,
            delta_relax_raw=hard_argmax - soft_loss,
            delta_relax_structural=hard_refit - soft_loss,
            n_hard_evaluated=n_hard,
            errors="; ".join(errors),
        )
