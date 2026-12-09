"""Visualization: phase noise curves, Pareto front, architecture graph.

Populated starting from milestone M2. See ``RF-NN_Architect_Development_Guide_v2.md`` §9.
M6 added :mod:`rfnn.viz.arch_graph` for static topology rendering.
"""

from rfnn.viz.arch_graph import render_arch_graph, to_networkx

__all__ = ["render_arch_graph", "to_networkx"]
