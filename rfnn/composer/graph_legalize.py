"""Graph legalization: repair sampled FlowGraphs into evaluable pure DAGs.

The stage-hybrid super-net samples chains op-by-op, so a draw can contain
*bare* PLL-internal nodes -- a ``PfdChargePump`` chip dropped mid-chain, a
naked ``LoopFilter2`` -- that the :mod:`rfnn.composer.dag_executor`
correctly refuses to evaluate (closed-loop feedback cannot be expressed
as a pure DAG node-by-node).  Before this pass those samples were thrown
away wholesale, which starved the search of exactly the complex
loop-bearing topologies the user wants it to discover.

Instead of discarding, we *legalize*:

* **Bare ``PfdChargePump``** -> wrapped into a :class:`LoopMotif` with
  recipe ``div:N``.  The sampler's intent for a phase detector chip in a
  chain is "lock a loop here".  We pick ``N`` so the loop output lands on
  the graph's target carrier when reachable (a multiplying PLL), else
  ``N = 1`` (a cleanup / jitter-attenuator loop at the incoming carrier).
  The chip's FOM / flicker / part metadata are carried onto the macro so
  BOM audit and the spur prior still see the real part.

* **Bare ``LoopFilter2/3/4``** -> bridged out (predecessors reconnected
  to successors).  A loop filter outside a loop has no spectrum-domain
  meaning; removing it preserves the rest of the chain.

``IntegerDivider`` needs no repair: since M14.16 the DAG executor
evaluates it natively as an open-loop static prescaler.

The pass is idempotent and returns ``(graph, repairs)`` where ``repairs``
is a human-readable list of what changed (empty when the graph was
already legal).
"""

from __future__ import annotations

from typing import Any

from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance

_BRIDGE_TYPES = {"LoopFilter2", "LoopFilter3", "LoopFilter4"}
_WRAP_TYPE = "PfdChargePump"


def _carrier_map(graph: FlowGraph) -> dict[str, float]:
    """Best-effort per-node output carrier via the scoring propagator."""
    try:
        from rfnn.search.scoring import _topo_carriers

        out_carrier, _, _ = _topo_carriers(graph.to_dict())
        return {k: float(v) for k, v in out_carrier.items()}
    except Exception:  # noqa: BLE001
        return {}


def _wrap_pfd_as_loop_motif(
    node: NodeInstance,
    f_in_hz: float,
    f_target_hz: float,
) -> NodeInstance:
    """Build the LoopMotif replacement for a bare PFD/CP chip node."""
    params: dict[str, Any] = dict(node.params or {})
    f_ref = f_in_hz if f_in_hz > 0 else 100.0e6
    n_div = 1
    if f_target_hz > 0 and f_ref > 0:
        n_ideal = int(round(f_target_hz / f_ref))
        if n_ideal >= 1 and abs(n_ideal * f_ref - f_target_hz) / f_target_hz < 0.02:
            n_div = n_ideal
    f_out = float(n_div) * f_ref

    new_params: dict[str, Any] = {
        "recipe": f"div:{n_div}",
        "vco_carrier_hz": f_out,
        "f_pfd_hz": f_ref,
        "carrier_hz": f_out,
        "_carrier_hz": f_out,
        "_loop_kind": "legalized_pfd_loop",
    }
    for key in ("fom_pfd_dbc_hz", "flicker_dbc_hz", "f_corner_hz"):
        if key in params:
            target = {
                "fom_pfd_dbc_hz": "pfd_fom_dbc_hz",
                "flicker_dbc_hz": "pfd_flicker_dbc_hz",
                "f_corner_hz": "pfd_corner_hz",
            }[key]
            try:
                new_params[target] = float(params[key])
            except (TypeError, ValueError):
                pass
    if "k_phi_a_per_rad" in params:
        try:
            new_params["k_phi_a_per_rad"] = float(params["k_phi_a_per_rad"])
        except (TypeError, ValueError):
            pass
    # Carry the real-part audit trail so BOM / provenance survive.
    for key, val in params.items():
        if key.startswith("_") and key not in new_params:
            new_params[key] = val

    return NodeInstance(
        id=node.id, type="LoopMotif", params=new_params,
        position=node.position,
    )


def legalize_flow_graph(graph: FlowGraph) -> tuple[FlowGraph, list[str]]:
    """Return ``(legal_graph, repairs)``; ``graph`` is never mutated."""
    types = {n.type for n in graph.nodes}
    if not (types & (_BRIDGE_TYPES | {_WRAP_TYPE})):
        return graph, []

    repairs: list[str] = []
    carriers = _carrier_map(graph)
    f_target = float(graph.meta.get("default_carrier_hz", 0.0) or 0.0)

    nodes: list[NodeInstance] = []
    edges: list[Edge] = list(graph.edges)
    drop_ids: set[str] = set()

    in_edges: dict[str, list[Edge]] = {}
    out_edges: dict[str, list[Edge]] = {}
    for e in edges:
        in_edges.setdefault(e.dst_id, []).append(e)
        out_edges.setdefault(e.src_id, []).append(e)

    for node in graph.nodes:
        if node.type == _WRAP_TYPE:
            preds = in_edges.get(node.id, [])
            f_in = 0.0
            for e in preds:
                c = carriers.get(e.src_id, 0.0)
                if c > 0:
                    f_in = c
                    break
            wrapped = _wrap_pfd_as_loop_motif(node, f_in, f_target)
            nodes.append(wrapped)
            repairs.append(
                f"wrapped bare PfdChargePump {node.id!r} into LoopMotif "
                f"({wrapped.params['recipe']}, f_pfd={f_in:.3g} Hz)"
            )
        elif node.type in _BRIDGE_TYPES:
            drop_ids.add(node.id)
            repairs.append(f"bridged out bare {node.type} {node.id!r}")
        else:
            nodes.append(node)

    # Rewrite edges.
    new_edges: list[Edge] = []
    wrapped_ids = {
        n.id for n in nodes
        if n.type == "LoopMotif"
        and str((n.params or {}).get("_loop_kind", "")) == "legalized_pfd_loop"
    }
    for e in edges:
        if e.src_id in drop_ids or e.dst_id in drop_ids:
            continue
        src_id, src_port, dst_id, dst_port = (
            e.src_id, e.src_port, e.dst_id, e.dst_port,
        )
        if dst_id in wrapped_ids:
            dst_port = "ref_in"
        if src_id in wrapped_ids:
            src_port = "out"
        new_edges.append(Edge(src_id, src_port, dst_id, dst_port))

    # Bridge dropped nodes: connect each predecessor to each successor.
    for nid in drop_ids:
        preds = [e for e in edges if e.dst_id == nid and e.src_id not in drop_ids]
        succs = [e for e in edges if e.src_id == nid and e.dst_id not in drop_ids]
        for pe in preds:
            for se in succs:
                src_port = "out" if pe.src_id in wrapped_ids else pe.src_port
                dst_port = "ref_in" if se.dst_id in wrapped_ids else se.dst_port
                bridged = Edge(pe.src_id, src_port, se.dst_id, dst_port)
                if not any(
                    b.src_id == bridged.src_id and b.dst_id == bridged.dst_id
                    and b.dst_port == bridged.dst_port
                    for b in new_edges
                ):
                    new_edges.append(bridged)

    # De-duplicate multiple edges landing on the same (dst, port): the
    # LoopMotif ref_in and chain in-ports are single-consumer.
    seen_slots: set[tuple[str, str]] = set()
    deduped: list[Edge] = []
    multi_ok = {"aux_in_1", "aux_in_2"}  # distinct roles may coexist
    for e in new_edges:
        slot = (e.dst_id, e.dst_port)
        if slot in seen_slots and e.dst_port not in multi_ok:
            continue
        seen_slots.add(slot)
        deduped.append(e)

    legal = FlowGraph(nodes=nodes, edges=deduped, meta=dict(graph.meta))
    if repairs:
        legal.meta["legalized"] = list(repairs)
    return legal, repairs
