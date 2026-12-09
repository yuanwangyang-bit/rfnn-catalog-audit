"""Self-contained NSGA-II over the Stage-Hybrid-isomorphic space (TA2).

Plan §4.2 requirements honoured here:

- the genome is one ``(op_idx, pred_idx, pred2_idx)`` triple per slot,
  decoded by the *same* supernet export path as Stage-Hybrid -- the
  search space is not artificially reduced;
- out-of-range genes are repaired by clamping (plan §13);
- every fitness evaluation goes through the budget-metered
  :class:`HardEvaluator` (one hard eval per *unique* genome; duplicate
  genomes are served from a cache and do not consume budget);
- selection uses Deb's constraint-domination: feasible dominates
  infeasible, infeasible ranked by aggregate violation.

Objectives (all minimised): ``jitter_seconds``, ``max_spur_dbc``,
``composite_score``.  Violation aggregate = carrier out-of-tolerance +
physics penalties + datasheet fails (from the shared scoring pipeline).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from rfnn.search.baselines.base import (
    BudgetExhausted,
    HardEvaluator,
    SearchMethod,
)
from rfnn.search.baselines.encoding import Genome, StageHybridEncoding
from rfnn.search.eval_protocol import meets_spec, violates_engineer_rules
from rfnn.search.scoring import CandidateScore
from rfnn.search.spec import DesignSpec

_BIG = 1.0e30


@dataclass
class _Individual:
    genome: Genome
    signature: str
    objectives: tuple[float, float, float] = (_BIG, _BIG, _BIG)
    violation: float = _BIG
    feasible: bool = False
    score: CandidateScore | None = None
    rank: int = 0
    crowding: float = 0.0
    evaluated: bool = False


def _objectives_of(score: CandidateScore) -> tuple[float, float, float]:
    j = float(score.jitter_seconds)
    s = float(score.max_spur_dbc)
    c = float(score.composite_score)
    if not math.isfinite(j):
        j = _BIG
    if not math.isfinite(s):
        s = _BIG
    if not math.isfinite(c):
        c = _BIG
    return (j, s, c)


def _violation_of(score: CandidateScore, spec: DesignSpec) -> float:
    """Aggregate constraint violation (0 == clean)."""
    v = 0.0
    if not spec.carrier_in_tolerance(float(score.f_carrier_actual)):
        v += 1.0 + float(score.carrier_mismatch)
    for f in ("filter_band_pen", "dds_clock_pen", "dds_redundant_pen",
              "dds_nyquist_pen", "f_pfd_pen", "drive_pen",
              "spur_floor_pen"):
        v += float(getattr(score, f, 0.0) or 0.0)
    v += float(int(getattr(score, "datasheet_fails", 0) or 0))
    graph_dict = getattr(score, "graph_dict", None)
    if graph_dict:
        viol, _ = violates_engineer_rules(graph_dict, spec)
        if viol:
            v += 1.0
    return v


def _constraint_dominates(a: _Individual, b: _Individual) -> bool:
    """Deb's constrained-domination predicate."""
    if a.feasible and not b.feasible:
        return True
    if not a.feasible and b.feasible:
        return False
    if not a.feasible and not b.feasible:
        return a.violation < b.violation
    better_eq = all(x <= y for x, y in zip(a.objectives, b.objectives))
    strictly = any(x < y for x, y in zip(a.objectives, b.objectives))
    return better_eq and strictly


def _non_dominated_sort(pop: list[_Individual]) -> list[list[_Individual]]:
    fronts: list[list[_Individual]] = [[]]
    dominated: dict[int, list[int]] = {i: [] for i in range(len(pop))}
    dom_count = [0] * len(pop)
    for i, a in enumerate(pop):
        for j, b in enumerate(pop):
            if i == j:
                continue
            if _constraint_dominates(a, b):
                dominated[i].append(j)
            elif _constraint_dominates(b, a):
                dom_count[i] += 1
        if dom_count[i] == 0:
            a.rank = 0
            fronts[0].append(a)
    idx_of = {id(ind): i for i, ind in enumerate(pop)}
    current = 0
    while fronts[current]:
        nxt: list[_Individual] = []
        for a in fronts[current]:
            for j in dominated[idx_of[id(a)]]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    pop[j].rank = current + 1
                    nxt.append(pop[j])
        current += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def _assign_crowding(front: list[_Individual]) -> None:
    n = len(front)
    for ind in front:
        ind.crowding = 0.0
    if n <= 2:
        for ind in front:
            ind.crowding = float("inf")
        return
    n_obj = len(front[0].objectives)
    for m in range(n_obj):
        front.sort(key=lambda ind: ind.objectives[m])
        lo = front[0].objectives[m]
        hi = front[-1].objectives[m]
        front[0].crowding = float("inf")
        front[-1].crowding = float("inf")
        span = hi - lo
        if span <= 0 or not math.isfinite(span):
            continue
        for k in range(1, n - 1):
            front[k].crowding += (
                front[k + 1].objectives[m] - front[k - 1].objectives[m]
            ) / span


def _tournament(rng: random.Random, pop: list[_Individual]) -> _Individual:
    a, b = rng.choice(pop), rng.choice(pop)
    if a.rank != b.rank:
        return a if a.rank < b.rank else b
    return a if a.crowding > b.crowding else b


class NSGA2(SearchMethod):
    name = "nsga2"

    def __init__(
        self,
        *,
        resolution: int = 128,
        case_id: str = "",
        use_real_parts: bool = False,
        pop_size: int = 20,
        p_crossover: float = 0.9,
        p_mutation: float | None = None,
    ) -> None:
        super().__init__(resolution=resolution, case_id=case_id)
        self.use_real_parts = bool(use_real_parts)
        self.pop_size = int(pop_size)
        self.p_crossover = float(p_crossover)
        self.p_mutation = p_mutation  # None -> 1/n_slots

    # ------------------------------------------------------------ operators

    def _crossover(
        self, rng: random.Random, a: Genome, b: Genome,
    ) -> Genome:
        if rng.random() > self.p_crossover:
            return a
        return tuple(
            ga if rng.random() < 0.5 else gb for ga, gb in zip(a, b)
        )

    def _mutate(
        self,
        rng: random.Random,
        genome: Genome,
        enc: StageHybridEncoding,
        p_mut: float,
    ) -> Genome:
        out = []
        for (op_i, p_i, p2_i), (n_ops, n_pred) in zip(genome, enc.dims):
            if rng.random() < p_mut:
                field_choice = rng.randrange(3)
                if field_choice == 0:
                    op_i = rng.randrange(n_ops)
                elif field_choice == 1:
                    p_i = rng.randrange(n_pred)
                else:
                    p2_i = rng.randrange(n_pred)
            out.append((op_i, p_i, p2_i))
        return tuple(out)

    # ------------------------------------------------------------ evaluation

    def _evaluate(
        self,
        ind: _Individual,
        enc: StageHybridEncoding,
        evaluator: HardEvaluator,
        spec: DesignSpec,
        cache: dict[str, _Individual],
    ) -> None:
        if ind.evaluated:
            return
        cached = cache.get(ind.signature)
        if cached is not None and cached.evaluated:
            ind.objectives = cached.objectives
            ind.violation = cached.violation
            ind.feasible = cached.feasible
            ind.score = cached.score
            ind.evaluated = True
            return
        try:
            graph = enc.decode(ind.genome)
        except Exception as exc:  # noqa: BLE001
            evaluator.failures.append({
                "candidate": f"nsga2:{ind.signature}",
                "family": "nsga2",
                "error": f"decode: {type(exc).__name__}: {exc}",
                "eval_index": evaluator.n_hard_evaluated,
            })
            ind.evaluated = True
            cache[ind.signature] = ind
            return
        score = evaluator.evaluate_graph(
            graph,
            name=f"nsga2:{ind.signature}",
            family="nsga2",
            key_knobs={"genome": ind.signature},
        )
        ind.evaluated = True
        if score is not None:
            ind.objectives = _objectives_of(score)
            ind.violation = _violation_of(score, spec)
            ind.feasible = meets_spec(score, spec) and ind.violation <= 0.0
            ind.score = score
        cache[ind.signature] = ind

    # ------------------------------------------------------------ main loop

    def _search(
        self,
        spec: DesignSpec,
        evaluator: HardEvaluator,
        seed: int,
    ) -> dict[str, Any]:
        enc = StageHybridEncoding(spec, use_real_parts=self.use_real_parts)
        rng = random.Random(seed)
        p_mut = (
            float(self.p_mutation)
            if self.p_mutation is not None
            else 1.0 / max(enc.n_slots, 1)
        )
        cache: dict[str, _Individual] = {}
        n_generations = 0

        def make(genome: Genome) -> _Individual:
            genome = enc.repair(genome)
            return _Individual(
                genome=genome, signature=enc.genome_signature(genome),
            )

        pop = [make(enc.random_genome(rng)) for _ in range(self.pop_size)]
        try:
            for ind in pop:
                self._evaluate(ind, enc, evaluator, spec, cache)
            while not evaluator.exhausted:
                fronts = _non_dominated_sort(pop)
                for front in fronts:
                    _assign_crowding(front)
                children: list[_Individual] = []
                sigs_this_gen = {ind.signature for ind in pop}
                attempts = 0
                while (
                    len(children) < self.pop_size
                    and attempts < self.pop_size * 20
                ):
                    attempts += 1
                    pa = _tournament(rng, pop)
                    pb = _tournament(rng, pop)
                    child_genome = self._mutate(
                        rng,
                        self._crossover(rng, pa.genome, pb.genome),
                        enc, p_mut,
                    )
                    child = make(child_genome)
                    if child.signature in sigs_this_gen:
                        continue
                    sigs_this_gen.add(child.signature)
                    children.append(child)
                for child in children:
                    self._evaluate(child, enc, evaluator, spec, cache)
                combined = pop + children
                fronts = _non_dominated_sort(combined)
                new_pop: list[_Individual] = []
                for front in fronts:
                    _assign_crowding(front)
                    if len(new_pop) + len(front) <= self.pop_size:
                        new_pop.extend(front)
                    else:
                        front.sort(key=lambda i: i.crowding, reverse=True)
                        new_pop.extend(
                            front[: self.pop_size - len(new_pop)]
                        )
                        break
                pop = new_pop
                n_generations += 1
        except BudgetExhausted:
            pass
        return {
            "method_config": {
                "pop_size": self.pop_size,
                "p_crossover": self.p_crossover,
                "p_mutation": p_mut,
                "n_generations": n_generations,
                "constraint_domination": "deb",
                "objectives": [
                    "jitter_seconds", "max_spur_dbc", "composite_score",
                ],
                "use_real_parts": self.use_real_parts,
                "encoding": enc.describe(),
            },
        }
