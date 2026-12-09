"""Stage-Hybrid (gradient) behind the unified SearchMethod interface.

Wraps ``run_architecture_search(mode="stage_hybrid")``.  The orchestrator
manages its own evaluation loop, so this adapter reports the *actual*
hard-evaluation consumption (``len(result.all_evaluated)``) rather than
enforcing the budget mid-run; the m15 runner uses that number to hand a
matched budget to the "budget-matched random" baseline (plan §2.2).

``budget.n_hard_evals`` is mapped onto the orchestrator's knobs either
coarsely (search_budget tier) or explicitly via ``n_restarts`` /
``n_samples_per_seed`` (budget calibration, plan §2.2); wall-clock stays
a secondary axis.  Note the orchestrator deduplicates candidates by
topology signature across restarts, so actual consumption saturates
below ``n_restarts * (1 + n_samples_per_seed + 4)``; the calibration
script measures the empirical consumption curve and picks the knobs
whose consumption best approaches the tier budget without exceeding it.
"""

from __future__ import annotations

import time
from typing import Any

from rfnn.search.architecture_search import run_architecture_search
from rfnn.search.baselines.base import (
    SearchBudget,
    SearchMethod,
    SearchResult,
    build_pareto,
)
from rfnn.search.eval_protocol import is_feasible
from rfnn.search.spec import DesignSpec


class StageHybridSearch(SearchMethod):
    name = "stage_hybrid"

    def __init__(
        self,
        *,
        resolution: int = 128,
        case_id: str = "",
        n_steps: int = 60,
        use_real_parts: bool = False,
        enable_deterministic_injections: bool = False,
        enable_evolution: bool = False,
        search_budget: str = "quick",
        n_restarts: int | None = None,
        n_samples_per_seed: int | None = None,
    ) -> None:
        super().__init__(resolution=resolution, case_id=case_id)
        self.n_steps = int(n_steps)
        self.use_real_parts = bool(use_real_parts)
        self.enable_deterministic_injections = bool(
            enable_deterministic_injections
        )
        self.enable_evolution = bool(enable_evolution)
        self.search_budget = str(search_budget)
        # Explicit budget-calibration knobs; None falls back to the tier.
        self.n_restarts = None if n_restarts is None else int(n_restarts)
        self.n_samples_per_seed = (
            None if n_samples_per_seed is None else int(n_samples_per_seed)
        )

    def run(
        self,
        spec: DesignSpec,
        budget: SearchBudget,
        seed: int,
    ) -> SearchResult:
        t0 = time.perf_counter()
        result = run_architecture_search(
            spec,
            mode="stage_hybrid",
            n_steps=self.n_steps,
            seed=int(seed),
            resolution=self.resolution,
            use_real_parts=self.use_real_parts,
            enable_deterministic_injections=(
                self.enable_deterministic_injections
            ),
            enable_evolution=self.enable_evolution,
            search_budget=self.search_budget,
            stage_hybrid_n_seeds=self.n_restarts,
            stage_hybrid_n_samples_per_seed=self.n_samples_per_seed,
        )
        elapsed = time.perf_counter() - t0

        scored = list(result.all_evaluated)
        first_feasible_eval: int | None = None
        for i, s in enumerate(scored, start=1):
            if is_feasible(s, spec):
                first_feasible_eval = i
                break

        logs: dict[str, Any] = result.mode_logs or {}
        histories = logs.get("histories") or []
        n_restarts = sum(
            1 for h in histories
            if isinstance(h, dict) and "final_loss" in h
        ) or 1
        # bilevel = 2 forward + 2 backward per step per restart
        # (theta step + alpha step); expected-carrier probes excluded.
        n_forward = 2 * self.n_steps * n_restarts
        n_backward = 2 * self.n_steps * n_restarts

        return SearchResult(
            method=self.name,
            case_id=self.case_id,
            seed=int(seed),
            candidates=scored,
            pareto=build_pareto(scored),
            elapsed_s=elapsed,
            n_hard_evaluated=len(scored),
            n_forward=n_forward,
            n_backward=n_backward,
            first_feasible_s=None,  # orchestrator has no per-eval clock
            first_feasible_eval=first_feasible_eval,
            failures=[
                {"error": str(r), "candidate": "", "family": "stage_hybrid"}
                for r in (logs.get("errors") or [])
            ],
            method_config={
                "resolution": self.resolution,
                "n_steps": self.n_steps,
                "use_real_parts": self.use_real_parts,
                "enable_deterministic_injections":
                    self.enable_deterministic_injections,
                "enable_evolution": self.enable_evolution,
                "search_budget": self.search_budget,
                "n_restarts_requested": self.n_restarts,
                "n_samples_per_seed_requested": self.n_samples_per_seed,
                "n_restarts": n_restarts,
                "budget_note": (
                    "orchestrator-managed; n_hard_evaluated reports actual "
                    "consumption, use it to match black-box budgets"
                ),
            },
            budget_tier=budget.tier,
            budget_n_hard_evals=int(budget.n_hard_evals),
        )
