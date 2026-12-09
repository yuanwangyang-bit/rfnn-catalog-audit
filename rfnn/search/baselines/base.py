"""Unified search-method interface + budget accounting (TA2, plan §4.2).

Core pieces:

- :class:`SearchBudget`   -- primary axis is hard-evaluation count;
- :class:`HardEvaluator`  -- the *only* path to a score: counts every
  ``evaluate_and_score`` call, tracks first-feasible, collects failures
  and hard-stops when the budget is spent;
- :class:`SearchResult`   -- dual-budget report (plan §2.2 fields);
- :class:`SearchMethod`   -- ``run(spec, budget, seed) -> SearchResult``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from rfnn.io.flow_graph import FlowGraph
from rfnn.search.candidate_generator import Candidate
from rfnn.search.eval_protocol import is_feasible
from rfnn.search.pareto import ParetoArchive, ParetoEntry
from rfnn.search.scoring import CandidateScore, evaluate_and_score
from rfnn.search.spec import DesignSpec

#: Objectives (all minimised) used for the shared Pareto protocol.
PARETO_OBJECTIVES = ["jitter_seconds", "max_spur_dbc", "composite_score"]


@dataclass(frozen=True)
class SearchBudget:
    """Budget on the primary axis (hard evaluations of discrete candidates).

    ``wall_clock_s`` is an optional *secondary* cap; comparisons between
    methods must be aligned on ``n_hard_evals`` (plan §2.2).
    """

    n_hard_evals: int
    tier: str = "custom"
    wall_clock_s: float | None = None

    def __post_init__(self) -> None:
        if int(self.n_hard_evals) < 1:
            raise ValueError(
                f"n_hard_evals must be >= 1, got {self.n_hard_evals}"
            )


class BudgetExhausted(Exception):
    """Raised by :class:`HardEvaluator` when the hard-eval budget is spent."""


class HardEvaluator:
    """Budget-metered gateway to the unified hard evaluation pipeline."""

    def __init__(
        self,
        spec: DesignSpec,
        budget: SearchBudget,
        *,
        resolution: int = 128,
    ) -> None:
        self.spec = spec
        self.budget = budget
        self.resolution = int(resolution)
        self.n_hard_evaluated = 0
        self.n_failures = 0
        self.failures: list[dict[str, Any]] = []
        self.scored: list[CandidateScore] = []
        self.first_feasible_eval: int | None = None
        self.first_feasible_s: float | None = None
        self._t0 = time.perf_counter()

    # -- budget state ------------------------------------------------------

    @property
    def exhausted(self) -> bool:
        if self.n_hard_evaluated >= int(self.budget.n_hard_evals):
            return True
        if (
            self.budget.wall_clock_s is not None
            and time.perf_counter() - self._t0 >= float(self.budget.wall_clock_s)
        ):
            return True
        return False

    @property
    def remaining(self) -> int:
        return max(int(self.budget.n_hard_evals) - self.n_hard_evaluated, 0)

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._t0

    # -- evaluation ----------------------------------------------------------

    def evaluate(self, candidate: Candidate) -> CandidateScore | None:
        """Score one discrete candidate; None on evaluation failure.

        Raises :class:`BudgetExhausted` when called past the budget --
        methods should either check :attr:`exhausted` in their loop or
        catch the exception to finalise.
        """
        if self.exhausted:
            raise BudgetExhausted(
                f"hard-eval budget spent "
                f"({self.n_hard_evaluated}/{self.budget.n_hard_evals})"
            )
        self.n_hard_evaluated += 1
        try:
            score = evaluate_and_score(
                candidate, self.spec, resolution=self.resolution,
            )
        except Exception as exc:  # noqa: BLE001
            self.n_failures += 1
            self.failures.append({
                "candidate": candidate.name,
                "family": candidate.family,
                "error": f"{type(exc).__name__}: {exc}",
                "eval_index": self.n_hard_evaluated,
            })
            return None
        self.scored.append(score)
        if self.first_feasible_eval is None and is_feasible(score, self.spec):
            self.first_feasible_eval = self.n_hard_evaluated
            self.first_feasible_s = self.elapsed_s
        return score

    def evaluate_graph(
        self,
        graph: FlowGraph | dict[str, Any],
        *,
        name: str,
        family: str,
        key_knobs: dict[str, Any] | None = None,
    ) -> CandidateScore | None:
        if isinstance(graph, dict):
            graph = FlowGraph.from_dict(graph)
        return self.evaluate(Candidate(
            name=name, family=family, graph=graph,
            key_knobs=dict(key_knobs or {}),
        ))


# ---------------------------------------------------------------- result


@dataclass
class SearchResult:
    """Dual-budget search report (plan §4.2 required fields)."""

    method: str
    case_id: str
    seed: int
    candidates: list[CandidateScore] = field(default_factory=list)
    pareto: list[CandidateScore] = field(default_factory=list)
    elapsed_s: float = 0.0
    n_hard_evaluated: int = 0
    n_forward: int = 0
    n_backward: int = 0
    first_feasible_s: float | None = None
    first_feasible_eval: int | None = None
    failures: list[dict[str, Any]] = field(default_factory=list)
    method_config: dict[str, Any] = field(default_factory=dict)
    budget_tier: str = "custom"
    budget_n_hard_evals: int = 0

    # -- convenience ---------------------------------------------------------

    def top_k(self, k: int = 5) -> list[CandidateScore]:
        ranked = sorted(self.candidates, key=lambda s: s.composite_score)
        return ranked[: int(k)]

    def best(self) -> CandidateScore | None:
        if not self.candidates:
            return None
        return min(self.candidates, key=lambda s: s.composite_score)

    def best_feasible(self, spec: DesignSpec) -> CandidateScore | None:
        feas = [s for s in self.candidates if is_feasible(s, spec)]
        if not feas:
            return None
        return min(feas, key=lambda s: s.composite_score)

    def to_dict(self, *, include_graphs: bool = False) -> dict[str, Any]:
        def _cand(s: CandidateScore) -> dict[str, Any]:
            d = s.to_dict()
            if not include_graphs:
                d.pop("graph", None)
                d.pop("phase_noise", None)
            return d

        return {
            "method": self.method,
            "case_id": self.case_id,
            "seed": int(self.seed),
            "elapsed_s": float(self.elapsed_s),
            "n_hard_evaluated": int(self.n_hard_evaluated),
            "n_forward": int(self.n_forward),
            "n_backward": int(self.n_backward),
            "first_feasible_s": self.first_feasible_s,
            "first_feasible_eval": self.first_feasible_eval,
            "n_failures": len(self.failures),
            "failures": list(self.failures),
            "method_config": dict(self.method_config),
            "budget_tier": self.budget_tier,
            "budget_n_hard_evals": int(self.budget_n_hard_evals),
            "n_candidates": len(self.candidates),
            "n_pareto": len(self.pareto),
            "top": [_cand(s) for s in self.top_k(5)],
            "pareto": [_cand(s) for s in self.pareto],
        }


def build_pareto(scored: list[CandidateScore]) -> list[CandidateScore]:
    """Shared Pareto protocol over (jitter, spur, composite)."""
    archive = ParetoArchive(PARETO_OBJECTIVES)
    kept: dict[int, CandidateScore] = {}
    for idx, s in enumerate(scored):
        entry = ParetoEntry(
            metrics={
                "jitter_seconds": float(s.jitter_seconds),
                "max_spur_dbc": float(s.max_spur_dbc),
                "composite_score": float(s.composite_score),
            },
            payload={"idx": idx},
        )
        archive.update(entry)
    surviving = {e.payload["idx"] for e in archive.entries}
    for idx, s in enumerate(scored):
        if idx in surviving:
            kept[idx] = s
    return [kept[i] for i in sorted(kept)]


# ---------------------------------------------------------------- method


class SearchMethod:
    """Base class: ``run(spec, budget, seed) -> SearchResult``.

    Subclasses implement :meth:`_search` against a metered
    :class:`HardEvaluator`; budget exhaustion, timing, Pareto and result
    assembly are handled here so every method reports identically.
    """

    name: str = "base"

    def __init__(self, *, resolution: int = 128, case_id: str = "") -> None:
        self.resolution = int(resolution)
        self.case_id = case_id

    # -- to be implemented by subclasses -------------------------------------

    def _search(
        self,
        spec: DesignSpec,
        evaluator: HardEvaluator,
        seed: int,
    ) -> dict[str, Any]:
        """Run the method until the evaluator budget is exhausted.

        Returns a dict of extras: ``{"n_forward": int, "n_backward": int,
        "method_config": dict}`` (all optional).
        """
        raise NotImplementedError

    # -- public entry ---------------------------------------------------------

    def run(
        self,
        spec: DesignSpec,
        budget: SearchBudget,
        seed: int,
    ) -> SearchResult:
        evaluator = HardEvaluator(
            spec, budget, resolution=self.resolution,
        )
        extras: dict[str, Any] = {}
        try:
            extras = self._search(spec, evaluator, int(seed)) or {}
        except BudgetExhausted:
            pass
        scored = evaluator.scored
        return SearchResult(
            method=self.name,
            case_id=self.case_id,
            seed=int(seed),
            candidates=scored,
            pareto=build_pareto(scored),
            elapsed_s=evaluator.elapsed_s,
            n_hard_evaluated=evaluator.n_hard_evaluated,
            n_forward=int(extras.get("n_forward", 0)),
            n_backward=int(extras.get("n_backward", 0)),
            first_feasible_s=evaluator.first_feasible_s,
            first_feasible_eval=evaluator.first_feasible_eval,
            failures=evaluator.failures,
            method_config={
                "resolution": self.resolution,
                **dict(extras.get("method_config", {})),
            },
            budget_tier=budget.tier,
            budget_n_hard_evals=int(budget.n_hard_evals),
        )
