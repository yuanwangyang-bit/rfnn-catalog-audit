"""Stage-Hybrid-isomorphic discrete encoding for black-box baselines.

Plan §4.2: NSGA-II (and random search) must operate on the *same*
discrete space as Stage-Hybrid -- per slot a triple
``(op_idx, pred_idx, pred2_idx)`` over the slot's op pool and
predecessor set.  We reuse an (untrained) :class:`StageHybridSuperNet`
instance as the genome decoder: choices are pushed as forced indices and
the standard ``export_flow_graph`` path emits the discrete FlowGraph, so
black-box methods see exactly the op pools, wiring rules and export
semantics of the gradient method -- no artificial space reduction.
"""

from __future__ import annotations

import random
from typing import Any

import torch

from rfnn.io.flow_graph import FlowGraph
from rfnn.search.spec import DesignSpec
from rfnn.search.stage_hybrid import StageHybridSuperNet

#: Genome = one (op_idx, pred_idx, pred2_idx) triple per slot.
Genome = tuple[tuple[int, int, int], ...]

#: Fixed construction seed so the decoder (and thus the search space,
#: including default leaf parameters) is identical across methods and
#: search seeds.
_DECODER_SEED = 20260801


class StageHybridEncoding:
    """Genome codec over the Stage-Hybrid slot space."""

    def __init__(
        self,
        spec: DesignSpec,
        *,
        use_real_parts: bool = False,
    ) -> None:
        self.spec = spec
        self.use_real_parts = bool(use_real_parts)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(_DECODER_SEED)
            self.supernet = StageHybridSuperNet(
                spec, use_real_parts=self.use_real_parts,
            )
        self._slots = list(self.supernet._all_slots())
        #: per-slot (n_ops, n_predecessors)
        self.dims: list[tuple[int, int]] = [
            (len(slot.ops), max(1, int(slot.n_predecessors)))
            for slot in self._slots
        ]

    # -- properties -----------------------------------------------------------

    @property
    def n_slots(self) -> int:
        return len(self._slots)

    def space_size(self) -> float:
        size = 1.0
        for n_ops, n_pred in self.dims:
            size *= float(n_ops) * n_pred * n_pred
        return size

    def describe(self) -> dict[str, Any]:
        return {
            "n_slots": self.n_slots,
            "dims": [list(d) for d in self.dims],
            "space_size": self.space_size(),
            "use_real_parts": self.use_real_parts,
        }

    # -- genome ops ------------------------------------------------------------

    def random_genome(self, rng: random.Random) -> Genome:
        return tuple(
            (
                rng.randrange(n_ops),
                rng.randrange(n_pred),
                rng.randrange(n_pred),
            )
            for n_ops, n_pred in self.dims
        )

    def repair(self, genome: Genome) -> Genome:
        """Clamp out-of-range indices (plan §13: NSGA-II repair rule)."""
        fixed = []
        for (op_i, p_i, p2_i), (n_ops, n_pred) in zip(genome, self.dims):
            fixed.append((
                min(max(int(op_i), 0), n_ops - 1),
                min(max(int(p_i), 0), n_pred - 1),
                min(max(int(p2_i), 0), n_pred - 1),
            ))
        return tuple(fixed)

    def genome_signature(self, genome: Genome) -> str:
        return "|".join(f"{a},{b},{c}" for a, b, c in genome)

    def decode(self, genome: Genome) -> FlowGraph:
        """Export the discrete FlowGraph for a genome."""
        genome = self.repair(genome)
        try:
            for slot, (op_i, p_i, p2_i) in zip(self._slots, genome):
                slot.push_sampled_choice(op_i, p_i, p2_i)
            return self.supernet.export_flow_graph()
        finally:
            for slot in self._slots:
                slot.pop_sampled_choice()

    def argmax_genome(self) -> Genome:
        """Genome corresponding to the supernet's current argmax choices."""
        return tuple(
            (
                slot.argmax_op_idx(),
                slot.argmax_pred_idx(),
                slot.argmax_pred2_idx(),
            )
            for slot in self._slots
        )
