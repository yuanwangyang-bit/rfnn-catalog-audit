"""FlowGraph: a JSON-serialisable description of a PLL design.

The flow graph mirrors what a GRC-style visual editor would show on
canvas: a list of *node instances* (each with a stable ``id``, type,
position, and parameter values) and a list of *edges* connecting their
ports. The format is the contract between

* the optimisation backend (this Python package),
* the M6 BOM / Pareto exporters,
* and the future M8 visual editor.

Two helpers convert in both directions:

* :func:`supernet_to_flow_graph` — takes a trained
  :class:`~rfnn.search.supernet.PLLSuperNet`, picks the discrete
  ``(lf_order, mash_order)`` via ``argmax α`` (or an explicitly passed
  pair), and emits a flat graph with **only the chosen** components
  wired up. The αlogit vectors are kept as graph metadata so the editor
  can show the runner-up alternatives.
* :func:`flow_graph_to_supernet` — reverses the operation. The returned
  super-net has component parameters initialised from the JSON; α is
  one-hot on the saved discrete choice so :meth:`forward` reproduces
  the exported design exactly.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Type-only import to avoid a hard runtime dep in case the file is
# inspected from a GUI process without ``rfnn.search`` available.
TYPE_REGISTRY: dict[str, Any] = {}


def _register_node_types() -> None:
    """Lazily collect type_name -> RFNode subclass."""
    if TYPE_REGISTRY:
        return
    from rfnn.nodes import (
        DDS,
        ClosedLoopPLL,
        FrequencyMultiplier,
        IntegerDivider,
        LeesonVCO,
        LoopFilter2,
        LoopFilter3,
        LoopFilter4,
        LoopMotif,
        Mixer,
        OffsetLoopPLL,
        PfdChargePump,
        PhaseShifter,
        ReferenceDistribution,
        ReferenceOscillator,
        ReferenceSpurs,
        RFAmplifier,
        RFFilter,
        RFSwitch,
        SigmaDeltaModulator,
    )

    for cls in (
        ReferenceOscillator, PfdChargePump, LoopFilter2, LoopFilter3,
        LoopFilter4, LeesonVCO, IntegerDivider, SigmaDeltaModulator,
        ReferenceSpurs, Mixer,
        DDS, RFAmplifier, RFFilter,
        FrequencyMultiplier, ReferenceDistribution,
        PhaseShifter, RFSwitch, ClosedLoopPLL, OffsetLoopPLL, LoopMotif,
    ):
        TYPE_REGISTRY[cls.NODE_SPEC.type_name] = cls


# ---------------------------------------------------------------- dataclasses


@dataclass
class NodeInstance:
    """One node placed on the design canvas."""

    id: str
    type: str
    params: dict[str, float] = field(default_factory=dict)
    position: tuple[float, float] | None = None    # (x, y) in editor coords

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "type": self.type, "params": self.params}
        if self.position is not None:
            d["position"] = list(self.position)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NodeInstance:
        pos = data.get("position")
        return cls(
            id=str(data["id"]),
            type=str(data["type"]),
            params=dict(data.get("params", {})),
            position=tuple(pos) if pos is not None else None,
        )


@dataclass
class Edge:
    """A directed connection from ``src.port_out`` to ``dst.port_in``."""

    src_id: str
    src_port: str
    dst_id: str
    dst_port: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Edge:
        return cls(
            src_id=str(data["src_id"]),
            src_port=str(data["src_port"]),
            dst_id=str(data["dst_id"]),
            dst_port=str(data["dst_port"]),
        )


@dataclass
class FlowGraph:
    """Top-level design document."""

    nodes: list[NodeInstance] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    version: str = "0.1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "meta": self.meta,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowGraph:
        return cls(
            version=str(data.get("version", "0.1")),
            meta=dict(data.get("meta", {})),
            nodes=[NodeInstance.from_dict(n) for n in data.get("nodes", [])],
            edges=[Edge.from_dict(e) for e in data.get("edges", [])],
        )

    def get_node(self, node_id: str) -> NodeInstance:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(f"no node with id={node_id!r}")


# ---------------------------------------------------------------- file I/O


def save_flow_graph(graph: FlowGraph, path: str | Path) -> None:
    """Write a :class:`FlowGraph` to JSON (UTF-8, indented)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(graph.to_dict(), f, indent=2, ensure_ascii=False)


def load_flow_graph(path: str | Path) -> FlowGraph:
    """Read a JSON design document and return a :class:`FlowGraph`."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return FlowGraph.from_dict(data)


# ------------------------------------------------------------ canonical edges


def _pll_edges(divider_id: str, mash_id: str) -> list[Edge]:
    """Return the canonical Frac-N PLL connectivity.

    All edges go from a real OUT port to a real IN port; the GUI renderer
    enforces the same direction check, so this list also doubles as the
    "is the topology drawable" reference.
    """
    return [
        # PFD inputs: reference, divider feedback, MASH dither.
        Edge("ref",      "noise",  "pfd",      "ref_in"),
        Edge(divider_id, "fb_out", "pfd",      "fb_in"),
        Edge(mash_id,    "noise",  "pfd",      "mash_in"),
        # Forward path: PFD -> LF -> VCO; VCO carrier feeds the divider.
        Edge("pfd",      "i_cp",        "lf",       "i_cp"),
        Edge("lf",       "z_jw",        "vco",      "vctrl"),
        Edge("vco",      "carrier_out", divider_id, "vco_in"),
    ]


# ------------------------------------------------------------ supernet -> graph


def supernet_to_flow_graph(
    supernet: Any,
    *,
    arch: tuple[int, int] | None = None,
    spec_meta: dict[str, Any] | None = None,
) -> FlowGraph:
    """Lower a :class:`PLLSuperNet` to a discrete flow graph.

    Parameters
    ----------
    supernet:
        A trained ``PLLSuperNet``.
    arch:
        Optional ``(lf_order, mash_order)`` override. When ``None`` we
        use the ``argmax`` of the αlogit vectors.
    spec_meta:
        Optional extra metadata (operating-point info, comments, ...)
        copied into ``graph.meta["spec"]``.
    """
    arch_dict = supernet.export_arch()
    lf_order, mash_order = arch if arch is not None else (
        arch_dict["lf_order"], arch_dict["mash_order"]
    )

    if lf_order not in supernet.lf_choices:
        raise ValueError(
            f"lf_order={lf_order} not in super-net choices {supernet.lf_choices}"
        )
    if mash_order not in supernet.mash_choices:
        raise ValueError(
            f"mash_order={mash_order} not in super-net choices {supernet.mash_choices}"
        )
    lf_idx = supernet.lf_choices.index(lf_order)
    mash_idx = supernet.mash_choices.index(mash_order)

    nodes: list[NodeInstance] = []
    nodes.append(NodeInstance(id="ref", type=supernet.reference.NODE_SPEC.type_name,
                              params=supernet.reference.to_dict()["params"],
                              position=(0.0, 0.0)))
    nodes.append(NodeInstance(id="pfd", type=supernet.pfd_cp.NODE_SPEC.type_name,
                              params=supernet.pfd_cp.to_dict()["params"],
                              position=(1.0, 0.0)))
    chosen_lf = supernet.loop_filters[lf_idx]
    nodes.append(NodeInstance(id="lf", type=chosen_lf.NODE_SPEC.type_name,
                              params=chosen_lf.to_dict()["params"],
                              position=(2.0, 0.0)))
    nodes.append(NodeInstance(id="vco", type=supernet.vco.NODE_SPEC.type_name,
                              params=supernet.vco.to_dict()["params"],
                              position=(3.0, 0.0)))
    nodes.append(NodeInstance(id="div", type=supernet.divider.NODE_SPEC.type_name,
                              params=supernet.divider.to_dict()["params"],
                              position=(2.0, -1.0)))
    chosen_sd = supernet.sigma_deltas[mash_idx]
    nodes.append(NodeInstance(id="mash", type=chosen_sd.NODE_SPEC.type_name,
                              params=chosen_sd.to_dict()["params"],
                              position=(1.0, -1.0)))
    # Reference spurs are an optional spur source the user can tick on; we
    # always emit a default node so the editor renders the slot.
    from rfnn.nodes import ReferenceSpurs
    spur = ReferenceSpurs(
        f_pfd_hz=supernet.pfd_cp.get_param_value("f_pfd_hz"),
    )
    nodes.append(NodeInstance(id="spurs", type=spur.NODE_SPEC.type_name,
                              params=spur.to_dict()["params"],
                              position=(1.0, 1.0)))

    edges = _pll_edges(divider_id="div", mash_id="mash")

    meta: dict[str, Any] = {
        "arch": {"lf_order": lf_order, "mash_order": mash_order},
        "alpha_lf_probs": arch_dict["alpha_lf_probs"],
        "alpha_mash_probs": arch_dict["alpha_mash_probs"],
        "lf_choices": arch_dict["lf_choices"],
        "mash_choices": arch_dict["mash_choices"],
    }
    if spec_meta is not None:
        meta["spec"] = dict(spec_meta)

    return FlowGraph(nodes=nodes, edges=edges, meta=meta)


# ------------------------------------------------------------ graph -> supernet


def flow_graph_to_supernet(graph: FlowGraph) -> Any:
    """Reconstruct a :class:`PLLSuperNet` from a flow graph.

    The returned super-net has α one-hot on the design saved in
    ``graph.meta["arch"]`` so a forward pass reproduces the exported PN
    deterministically. Component values are loaded back via each node
    type's :meth:`from_dict`.
    """
    _register_node_types()
    import torch

    from rfnn.search.supernet import PLLSuperNet

    arch_meta = graph.meta.get("arch", {})
    lf_order = int(arch_meta.get("lf_order", 2))
    mash_order = int(arch_meta.get("mash_order", 1))
    lf_choices = tuple(int(x) for x in graph.meta.get("lf_choices", (2, 3, 4)))
    mash_choices = tuple(int(x) for x in graph.meta.get("mash_choices", (1, 2, 3)))

    pfd_inst = graph.get_node("pfd")
    vco_inst = graph.get_node("vco")
    div_inst = graph.get_node("div")
    f_pfd = float(pfd_inst.params.get("f_pfd_hz", 25.0e6))
    f_carrier = float(vco_inst.params.get("f_carrier_hz", 2.4e9))
    n_div = float(div_inst.params.get("n_div", round(f_carrier / f_pfd)))

    # Build per-LF init kwargs from the saved LF (only for the chosen order).
    lf_inst = graph.get_node("lf")
    lf_init_kwargs: dict[int, dict] = {}
    if lf_order in lf_choices:
        lf_init_kwargs[lf_order] = _params_to_init_kwargs(lf_inst.params, lf_order)

    net = PLLSuperNet(
        batch=1,
        f_carrier_hz=f_carrier,
        f_pfd_hz=f_pfd,
        n_int=int(round(n_div)),
        k_frac=0,
        m_frac=4096,
        lf_choices=lf_choices,
        mash_choices=mash_choices,
        lf_init_kwargs=lf_init_kwargs,
    )

    # Restore other shared nodes from JSON.
    _restore_node(net.reference, graph.get_node("ref").params)
    _restore_node(net.pfd_cp, pfd_inst.params)
    _restore_node(net.vco, vco_inst.params)
    _restore_node(net.divider, div_inst.params)

    # One-hot α on the chosen indices.
    with torch.no_grad():
        net.alpha_lf.data.zero_()
        net.alpha_lf.data[lf_choices.index(lf_order)] = 10.0
        net.alpha_mash.data.zero_()
        net.alpha_mash.data[mash_choices.index(mash_order)] = 10.0

    return net


def _params_to_init_kwargs(params: dict[str, float], lf_order: int) -> dict[str, float]:
    """Map LF param names (R, C1, C2, ...) to the ``*_init`` ctor kwargs."""
    out: dict[str, float] = {}
    mapping = {
        "R": "r_init", "C1": "c1_init", "C2": "c2_init",
        "R3": "r3_init", "C3": "c3_init",
        "R4": "r4_init", "C4": "c4_init",
    }
    for name, value in params.items():
        if name in mapping:
            out[mapping[name]] = float(value)
    return out


def _restore_node(node: Any, params: dict[str, float]) -> None:
    """Soft-restore a live node's parameters in-place by copying through from_dict."""
    rebuilt = type(node).from_dict({"type": type(node).NODE_SPEC.type_name,
                                    "params": params})
    # Copy raw_* parameters so PyTorch state-dict semantics stay consistent.
    rebuilt_state = {k: v for k, v in rebuilt.state_dict().items()}
    node.load_state_dict(rebuilt_state, strict=False)
