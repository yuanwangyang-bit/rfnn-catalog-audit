"""Static topology renderer.

Takes a :class:`~rfnn.io.flow_graph.FlowGraph` and lays it out with
``networkx``, then draws it via matplotlib (no Graphviz dependency, so
this works on a fresh ``pip install`` without a system package). Each
node is colour-coded by its category (loop_filter / vco / source / ...),
labelled with the type and a 1-line summary of its key parameter, and
edges are drawn directed.

This is the M6 "engineer-friendly visual" deliverable; it is *not* the
GRC-style interactive editor (M8 will deliver that on top of the same
JSON contract).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=False)        # headless-safe; honour user backend if set
import matplotlib.pyplot as plt
import networkx as nx

from rfnn.io.flow_graph import FlowGraph
from rfnn.manufacturing.e96 import format_value

# ----------------------------------------------------------- visual style

_CATEGORY_COLOUR: dict[str, str] = {
    "source":      "#9ecae1",       # blue: noise sources
    "loop_filter": "#fdae6b",       # orange: passive RC
    "vco":         "#a1d99b",       # green: active oscillator
    "divider":     "#bcbddc",       # purple: feedback
    "modulator":   "#fa9fb5",       # pink: SD
    "spurs":       "#fdd0a2",       # peach: spur source
    "mixer":       "#fcbba1",       # red: mixer
    "composer":    "#d9d9d9",       # grey: top-level
}

_CATEGORY_BY_TYPE: dict[str, str] = {
    "ReferenceOscillator": "source",
    "PfdChargePump":       "source",
    "LoopFilter2":         "loop_filter",
    "LoopFilter3":         "loop_filter",
    "LoopFilter4":         "loop_filter",
    "LeesonVCO":           "vco",
    "IntegerDivider":      "divider",
    "SigmaDeltaModulator": "modulator",
    "ReferenceSpurs":      "spurs",
    "Mixer":               "mixer",
    "ClosedLoopPLL":       "vco",
    "LoopMotif":           "mixer",
    "FrequencyMultiplier": "modulator",
    "RFAmplifier":         "source",
    "RFFilter":            "loop_filter",
}


# ----------------------------------------------------------- summary string


def _summary_line(type_name: str, params: dict[str, float]) -> str:
    """Return a one-line summary of the most informative parameter."""
    head: list[str] = []
    part = params.get("_part_number")
    if part:
        head.append(str(part))
    recipe = params.get("recipe")
    if recipe:
        head.append(str(recipe))
    body = _summary_body(type_name, params)
    if head and body:
        return " | ".join([*head, body])
    return " | ".join(head) if head else body


def _summary_body(type_name: str, params: dict[str, float]) -> str:
    if type_name in {"LoopFilter2", "LoopFilter3", "LoopFilter4"}:
        bits: list[str] = []
        for k in ("R", "C1", "C2", "R3", "C3", "R4", "C4"):
            if k in params:
                unit = "Ohm" if k.startswith("R") else "F"
                bits.append(f"{k}={format_value(params[k], unit)}")
        return ", ".join(bits)
    if type_name == "LeesonVCO":
        return (
            f"f_c={format_value(params.get('f_carrier_hz', 0.0), 'Hz')} "
            f"K_vco={format_value(params.get('k_vco_hz_per_v', 0.0), 'Hz/V')}"
        )
    if type_name == "PfdChargePump":
        return (
            f"f_pfd={format_value(params.get('f_pfd_hz', 0.0), 'Hz')} "
            f"K_phi={format_value(params.get('k_phi_a_per_rad', 0.0), 'A/rad')}"
        )
    if type_name == "SigmaDeltaModulator":
        return f"MASH-{int(params.get('order', 0))}"
    if type_name == "IntegerDivider":
        return f"N={params.get('n_div', 0):.4g}"
    if type_name == "ReferenceOscillator":
        return f"floor={params.get('floor_dbc_hz', 0.0):.0f} dBc/Hz"
    if type_name == "ReferenceSpurs":
        return f"k=1..{int(params.get('num_harmonics', 0))}"
    if type_name == "Mixer":
        return f"order=({int(params.get('m_max', 0))},{int(params.get('n_max', 0))})"
    if type_name == "FrequencyMultiplier":
        return f"x{params.get('multiplication_factor', 0):.4g}"
    if type_name == "ClosedLoopPLL":
        return f"N={params.get('n_div', 0):.4g}"
    return ""


# ----------------------------------------------------------- builder


def to_networkx(graph: FlowGraph) -> nx.DiGraph:
    """Convert a flow graph to a :class:`networkx.DiGraph` for analysis."""
    g = nx.DiGraph()
    for node in graph.nodes:
        category = _CATEGORY_BY_TYPE.get(node.type, "composer")
        g.add_node(
            node.id,
            type=node.type,
            category=category,
            params=node.params,
            position=node.position,
        )
    for e in graph.edges:
        if e.src_id in g.nodes and e.dst_id in g.nodes:
            g.add_edge(e.src_id, e.dst_id, src_port=e.src_port, dst_port=e.dst_port)
    return g


def render_arch_graph(
    graph: FlowGraph,
    path: str | Path,
    *,
    title: str | None = None,
    figsize: tuple[float, float] = (11.0, 6.0),
    dpi: int = 140,
) -> Path:
    """Render the flow graph to a PNG (or any matplotlib-supported format).

    Returns the absolute path to the written file.
    """
    g = to_networkx(graph)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # Use saved positions when present, otherwise spring-layout.
    pos: dict[str, tuple[float, float]]
    if all(g.nodes[n].get("position") is not None for n in g.nodes):
        pos = {n: tuple(g.nodes[n]["position"]) for n in g.nodes}
    else:
        pos = nx.spring_layout(g, seed=0)

    # Per-node colour from category.
    colours = [
        _CATEGORY_COLOUR.get(g.nodes[n]["category"], _CATEGORY_COLOUR["composer"])
        for n in g.nodes
    ]
    nx.draw_networkx_nodes(
        g, pos, ax=ax, node_size=2400, node_color=colours, edgecolors="black",
        linewidths=1.0,
    )
    nx.draw_networkx_edges(
        g, pos, ax=ax, arrows=True, arrowsize=18, edge_color="#555555",
        connectionstyle="arc3,rad=0.08", width=1.2,
    )
    # 2-line label: id + type + (small) parameter summary.
    labels = {
        n: f"{n}\n[{g.nodes[n]['type']}]"
        for n in g.nodes
    }
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=8,
                            font_family="monospace")

    # Part / recipe line, in display points so a flat chain does not
    # throw the caption outside the axes (data-y offsets do).
    for n, (x, y) in pos.items():
        s = _summary_line(g.nodes[n]["type"], g.nodes[n]["params"])
        if s:
            ax.annotate(
                s, xy=(x, y), xytext=(0, -36), textcoords="offset points",
                ha="center", va="top", fontsize=6.5,
                color="#333333", family="monospace",
            )

    if title is not None:
        ax.set_title(title)
    ax.set_axis_off()

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out.resolve()
