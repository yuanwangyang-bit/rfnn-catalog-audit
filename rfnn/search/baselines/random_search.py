"""Uniform random search over the Stage-Hybrid-isomorphic space (TA2).

Serves both baseline roles from plan §4.2:

- "均匀随机" (uniform random): run with a fixed tier budget;
- "预算匹配随机" (budget-matched random): run with ``n_hard_evals`` set
  to the hard-evaluation count actually consumed by the compared method.

The distinction is purely in the :class:`SearchBudget` handed to
:meth:`run`; the sampling logic is identical.
"""

from __future__ import annotations

import random
from typing import Any

from rfnn.search.baselines.base import HardEvaluator, SearchMethod
from rfnn.search.baselines.encoding import StageHybridEncoding
from rfnn.search.spec import DesignSpec


class RandomSearch(SearchMethod):
    name = "random"

    def __init__(
        self,
        *,
        resolution: int = 128,
        case_id: str = "",
        use_real_parts: bool = False,
        dedup: bool = True,
    ) -> None:
        super().__init__(resolution=resolution, case_id=case_id)
        self.use_real_parts = bool(use_real_parts)
        self.dedup = bool(dedup)

    def _search(
        self,
        spec: DesignSpec,
        evaluator: HardEvaluator,
        seed: int,
    ) -> dict[str, Any]:
        enc = StageHybridEncoding(spec, use_real_parts=self.use_real_parts)
        rng = random.Random(seed)
        seen: set[str] = set()
        n_sampled = 0
        # Cap resampling effort when dedup keeps rejecting duplicates in
        # a small space.
        max_attempts = int(evaluator.budget.n_hard_evals) * 50
        attempts = 0
        while not evaluator.exhausted and attempts < max_attempts:
            attempts += 1
            genome = enc.random_genome(rng)
            sig = enc.genome_signature(genome)
            if self.dedup and sig in seen:
                continue
            seen.add(sig)
            n_sampled += 1
            try:
                graph = enc.decode(genome)
            except Exception as exc:  # noqa: BLE001
                evaluator.failures.append({
                    "candidate": f"random:{sig}",
                    "family": "random",
                    "error": f"decode: {type(exc).__name__}: {exc}",
                    "eval_index": evaluator.n_hard_evaluated,
                })
                continue
            evaluator.evaluate_graph(
                graph,
                name=f"random:{n_sampled}",
                family="random",
                key_knobs={"genome": sig},
            )
        return {
            "method_config": {
                "sampler": "uniform",
                "dedup": self.dedup,
                "use_real_parts": self.use_real_parts,
                "encoding": enc.describe(),
                "n_unique_sampled": n_sampled,
            },
        }
