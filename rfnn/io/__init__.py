"""I/O subpackage: flow-graph JSON, BOM extraction, Pareto export.

Introduced in milestone M6 to give every :class:`rfnn.core.node.RFNode`
a stable JSON contract. This is the foundation the M8 GRC-style flow
editor will be built on top of.

The schema (PortSpec / ParamSpec / NodeSpec) lives in :mod:`rfnn.core.schema`
because it is part of the node interface contract; importing it from there
keeps this subpackage free of any dependency on :mod:`rfnn.search` or
:mod:`rfnn.nodes`, avoiding circular imports between core and io.
"""

from rfnn.io.bom import BomItem, BomTable, build_bom, build_bom_from_node
from rfnn.io.flow_graph import (
    Edge,
    FlowGraph,
    NodeInstance,
    flow_graph_to_supernet,
    load_flow_graph,
    save_flow_graph,
    supernet_to_flow_graph,
)
from rfnn.io.pareto_export import pareto_to_csv, pareto_to_json

__all__ = [
    "BomItem",
    "BomTable",
    "Edge",
    "FlowGraph",
    "NodeInstance",
    "build_bom",
    "build_bom_from_node",
    "flow_graph_to_supernet",
    "load_flow_graph",
    "pareto_to_csv",
    "pareto_to_json",
    "save_flow_graph",
    "supernet_to_flow_graph",
]
