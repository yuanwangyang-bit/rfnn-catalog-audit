"""Differentiable architecture search.

* M5 super-net + Gumbel-Softmax for the closed-loop PLL family
  (:class:`PLLSuperNet`).
* M11 graph-level search over the M9.x node library + M10 macro
  templates (:func:`run_architecture_search` driven by
  :class:`DesignSpec`).
* M12 differentiable graph-level search:
  :class:`MacroSuperNet` (M12.1, family-level Gumbel) and
  :class:`DAGCellSuperNet` (M12.2, fixed cell scaffold).
* M13 open-DAG search with rich op pool:
  :class:`OpenDAGCellSuperNet` (M13.1+M13.2+M13.4+M13.5) -- Mixer / DDS /
  Mult / **PLL macro** available per-slot, second-input Gumbel selection,
  optional second-source slot and depth Gumbel; can discover novel
  topologies (mixer-DDS cascades, branched heterodyne, stacked PLL
  translation loops, ...). :class:`StageHybridSuperNet` (M13.3) layers
  three role-specific stages (reference / synthesis / output), each with
  its own Gumbel-selected op pool, to find clean cross-family hybrid
  designs ("DDS-cleaned XO -> PLL synthesis -> output filter") faster
  than the flat OpenDAG super-net.
"""

# M11 graph-level search ----------------------------------------------------
from rfnn.search.architecture_search import (
    ArchitectureSearchResult,
    run_architecture_search,
)
from rfnn.search.candidate_generator import (
    Candidate,
    generate_candidates,
)
from rfnn.search.gumbel import (
    alpha_to_probs,
    anneal_tau_cosine,
    gumbel_softmax,
    gumbel_softmax_st,
    sample_gumbel,
)
from rfnn.search.open_dag_supernet import (
    OpenDAGCellSuperNet,
    OpenDAGTrainHistory,
    train_open_dag_supernet,
)
from rfnn.search.pareto import ParetoArchive, ParetoEntry
from rfnn.search.scoring import (
    CandidateScore,
    evaluate_and_score,
    filter_pareto,
)
from rfnn.search.spec import DesignSpec
from rfnn.search.stage_hybrid import (
    StageHybridSuperNet,
    train_stage_hybrid_supernet,
)
from rfnn.search.supernet import PLLSuperNet

__all__ = [
    "ArchitectureSearchResult",
    "Candidate",
    "CandidateScore",
    "DesignSpec",
    "OpenDAGCellSuperNet",
    "OpenDAGTrainHistory",
    "PLLSuperNet",
    "ParetoArchive",
    "ParetoEntry",
    "StageHybridSuperNet",
    "alpha_to_probs",
    "anneal_tau_cosine",
    "evaluate_and_score",
    "filter_pareto",
    "generate_candidates",
    "gumbel_softmax",
    "gumbel_softmax_st",
    "run_architecture_search",
    "sample_gumbel",
    "train_open_dag_supernet",
    "train_stage_hybrid_supernet",
]
