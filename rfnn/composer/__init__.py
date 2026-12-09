"""Composer: take a FlowGraph (any DAG of RFNodes wired by named ports) and
turn it into a runnable, differentiable computation.

Two layers:

* :mod:`rfnn.composer.dag_executor` -- topological executor for any acyclic
  flow graph. Each node's ``forward(spec) -> spec`` is wired by walking
  edges in topological order; multi-input nodes (e.g. Mixer) are dispatched
  via per-type handlers.

* :mod:`rfnn.composer.templates` -- macro topology builders that emit
  ready-to-evaluate FlowGraphs for common architectures (DDS-driven chain,
  heterodyne up-converter, phased-array T/R element, reference-distribution
  tree).

The PLL closed-loop path remains :func:`rfnn.io.flow_graph.flow_graph_to_supernet`
(M5/M7) -- closed feedback cannot be lowered to a pure DAG without a
fixed-point solver, and the analytic super-net handles it exactly. The
:func:`rfnn.composer.evaluate_graph` dispatcher chooses the right path
based on whether the graph contains a cycle.
"""

from rfnn.composer.dag_executor import (
    DAGExecutionError,
    DAGExecutor,
    evaluate_dag,
    graph_is_pure_dag,
)
from rfnn.composer.graph_legalize import legalize_flow_graph

__all__ = [
    "DAGExecutionError",
    "DAGExecutor",
    "evaluate_dag",
    "graph_is_pure_dag",
    "legalize_flow_graph",
]

try:  # templates land in M10.2; keep import optional during M10.1 bring-up.
    from rfnn.composer.templates import (
        dds_chain_graph,
        heterodyne_upconverter_graph,
        offset_pll_translation_graph,
        phased_array_element_graph,
        reference_distribution_tree_graph,
    )
    __all__ += [
        "dds_chain_graph",
        "heterodyne_upconverter_graph",
        "offset_pll_translation_graph",
        "phased_array_element_graph",
        "reference_distribution_tree_graph",
    ]
except ImportError:
    pass
