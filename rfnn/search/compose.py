"""Re-export compose algebra (implementation lives in architecture_search)."""

from rfnn.search.architecture_search import (  # noqa: F401
    OffsetPlan,
    collect_leaf_donors,
    compose_as_lo,
    compose_as_ref,
    compose_inloop_mult,
    composed_offset_graphs,
    plan_offset_closures,
    structural_mutants,
)

__all__ = [
    "OffsetPlan",
    "collect_leaf_donors",
    "compose_as_lo",
    "compose_as_ref",
    "compose_inloop_mult",
    "composed_offset_graphs",
    "plan_offset_closures",
    "structural_mutants",
]
