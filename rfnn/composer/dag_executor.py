"""Generic differentiable DAG executor for FlowGraph (M10.1).

The executor walks an arbitrary acyclic flow graph in topological order and
evaluates each :class:`~rfnn.core.node.RFNode` instance using a per-type
dispatch table:

* **Pure sources** (``ReferenceOscillator``, ``ReferenceSpurs``,
  ``SigmaDeltaModulator``) -- have no meaningful upstream spectrum; we
  synthesise an empty :class:`~rfnn.core.spectrum.SpectrumObject` at the
  source's carrier frequency (resolved from a node-specific param or from
  ``graph.meta["default_carrier_hz"]``) and then call ``forward(spec)``
  to bake the source's noise + spurs into it.

* **Spectrum-in / spectrum-out chain nodes** (``RFAmplifier``,
  ``RFFilter``, ``FrequencyMultiplier``, ``PhaseShifter``, ``RFSwitch``,
  ``ReferenceDistribution``) -- consume the upstream :class:`SpectrumObject`
  on their single ``rf_in`` / ``clk_in`` port and emit one on
  ``rf_out`` / ``clk_out``.

* **DDS** -- hybrid: if an upstream node wires the ``clock`` port the DDS
  retimes that spectrum to ``f_out_hz`` (preserving clock PN, as per
  Vankka); otherwise it falls back to the legacy "source" behaviour of
  starting from a clean spec. This keeps flow graphs physically honest
  -- DDS no longer silently erases the reference-oscillator noise it
  sees in stage_hybrid searches (M14.4-pre).

* **Mixer** -- needs two spectrum inputs (``lo`` and ``rf``); we call
  :meth:`Mixer.propagate_noise` to combine them and write the result to
  ``if_out`` (the spur table is also written to ``spurs`` for downstream
  consumption).

* **PLL-internal nodes** (``PfdChargePump``, ``LoopFilter*``, ``LeesonVCO``,
  ``IntegerDivider``) -- raise a clear error: closed-loop PLL semantics
  cannot be expressed as a pure DAG, the caller should route those graphs
  through the existing :func:`rfnn.io.flow_graph.flow_graph_to_supernet`
  super-net evaluator. The :func:`rfnn.composer.evaluate_dag` helper at
  the bottom of this file performs that auto-dispatch.

The output of :meth:`DAGExecutor.execute` is the ``port_values`` map
``{node_id: {port_name: SpectrumObject}}``. The convenience helper
:meth:`DAGExecutor.sink_spectrum` picks the unique spectrum-bearing sink
(or the one declared in ``graph.meta["output_node_id"]``) so callers can
turn the result into a phase-noise plot directly.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from typing import Any

import torch

from rfnn.core.node import RFNode
from rfnn.core.spectrum import SpectrumObject
from rfnn.io.flow_graph import (
    TYPE_REGISTRY,
    FlowGraph,
    NodeInstance,
    _register_node_types,
)


class DAGExecutionError(RuntimeError):
    """Raised when a flow graph cannot be evaluated as a pure DAG."""


# ----------------------------------------------------------------- categories

_SOURCE_TYPES = {
    "ReferenceOscillator",
    "ReferenceSpurs",
    "SigmaDeltaModulator",
    # Standalone VCO / DRO-style LO source.  Closed-loop PLL internals still
    # use macro nodes (ClosedLoopPLL / LoopMotif); this source mode is for
    # open-loop low-noise LO candidates feeding a mixer/offset loop.
    "LeesonVCO",
}

_CHAIN_TYPES = {
    "RFAmplifier",
    "RFFilter",
    "FrequencyMultiplier",
    "PhaseShifter",
    "RFSwitch",
    "ReferenceDistribution",
    # M13.5: PLL packaged as a single macro node — one external reference
    # spectrum in, closed-loop output spectrum at N*f_ref out. The internal
    # PFD/LF/VCO/divider feedback is solved analytically inside the node's
    # forward(), so the surrounding graph stays a pure DAG.
    "ClosedLoopPLL",
}

# 2-input macro nodes: each needs a dedicated dispatcher that knows
# which port carries which spectrum. ``Mixer`` is special-cased
# directly; entries here are routed via ``_dispatch_two_input`` below.
_TWO_INPUT_TYPES = {
    # M14.6 offset-PLL / translation loop: ref_in + lo_in -> out at
    # f_out = f_lo + N*f_ref. Internally a closed-loop PLL with a
    # feedback-path mixer; that loop is solved analytically inside
    # OffsetLoopPLL.forward() so the surrounding graph stays acyclic.
    "OffsetLoopPLL",
}

# M14.7 LoopMotif macro: 1-3 inputs (``ref_in`` always; ``aux_in_1`` /
# ``aux_in_2`` only when the recipe asks for them).  Routed via the
# dedicated ``_dispatch_loop_motif`` helper which inspects the recipe
# string at dispatch time and demands the correct subset of edges.
_LOOP_MOTIF_TYPE = "LoopMotif"

_PLL_ONLY_TYPES = {
    "PfdChargePump",
    "LoopFilter2",
    "LoopFilter3",
    "LoopFilter4",
}

# M14.16: ``IntegerDivider`` is no longer PLL-only.  Outside a loop it is
# a perfectly physical open-loop static prescaler (HMC365-style): carrier
# divides by N, phase noise improves by 20 log10(N) down to the additive
# floor.  The node's own ``forward`` only adds the floor (inside a loop
# the N^2 weighting happens in the combiner), so the executor applies the
# open-loop transform in a dedicated dispatcher.
_DIVIDER_TYPE = "IntegerDivider"

# Per-type carrier-frequency parameter hints. ``None`` => fall back to the
# graph default. Source nodes that genuinely don't carry an RF tone
# (SigmaDelta, ReferenceSpurs) are still given a placeholder f_center so
# downstream code (which expects a SpectrumObject) doesn't choke.
_CARRIER_PARAMS: dict[str, str | None] = {
    "ReferenceOscillator":  "f_carrier_hz",
    "LeesonVCO":            "f_carrier_hz",
    "DDS":                  "f_out_hz",
    "SigmaDeltaModulator":  None,
    "ReferenceSpurs":       None,
}

# For each chain node, primary input / output port name. We try a list to
# tolerate small naming differences (rf_in vs clk_in).
_CHAIN_IO: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "RFAmplifier":           (("rf_in",),                  ("rf_out",)),
    "RFFilter":              (("rf_in",),                  ("rf_out",)),
    "FrequencyMultiplier":   (("rf_in",),                  ("rf_out",)),
    "PhaseShifter":          (("rf_in",),                  ("rf_out",)),
    "RFSwitch":              (("rf_in",),                  ("rf_out",)),
    "ReferenceDistribution": (("clk_in", "rf_in"),         ("clk_out", "rf_out")),
    "ClosedLoopPLL":         (("ref_in",),                 ("out",)),
}


# ----------------------------------------------------------------- helpers


def _default_carrier_hz(graph_meta: dict[str, Any]) -> float:
    return float(graph_meta.get("default_carrier_hz", 100.0e6))


def _source_carrier_hz(node: NodeInstance, graph_meta: dict[str, Any]) -> float:
    hint = _CARRIER_PARAMS.get(node.type)
    if hint is not None and hint in node.params:
        return float(node.params[hint])
    if "_carrier_hz" in node.params:
        return float(node.params["_carrier_hz"])
    return _default_carrier_hz(graph_meta)


def _instantiate(node: NodeInstance) -> RFNode:
    _register_node_types()
    cls = TYPE_REGISTRY.get(node.type)
    if cls is None:
        raise DAGExecutionError(f"unknown node type {node.type!r}")
    # ``from_dict`` strips unrecognised keys; private hints like
    # "_carrier_hz" therefore won't break instantiation.
    sanitized = {k: v for k, v in node.params.items() if not k.startswith("_")}
    return cls.from_dict({"type": node.type, "params": sanitized})


def _detect_cycle_or_topo(graph: FlowGraph) -> list[str]:
    """Return node IDs in a topological order; raise on cycle.

    Uses Kahn's algorithm: repeatedly pop a node with zero remaining in-
    degree, append to the order, and decrement the in-degree of its
    successors. If we run out of zero in-degree nodes before consuming
    all of them, a cycle exists.
    """
    in_deg: dict[str, int] = defaultdict(int)
    succ: dict[str, list[str]] = defaultdict(list)
    ids = [n.id for n in graph.nodes]
    for nid in ids:
        in_deg[nid] = 0
    for e in graph.edges:
        if e.src_id not in in_deg or e.dst_id not in in_deg:
            # Edge dangles; ignore it (matches GUI's silent skip behaviour).
            continue
        succ[e.src_id].append(e.dst_id)
        in_deg[e.dst_id] += 1

    queue: deque[str] = deque(nid for nid in ids if in_deg[nid] == 0)
    order: list[str] = []
    while queue:
        nid = queue.popleft()
        order.append(nid)
        for child in succ[nid]:
            in_deg[child] -= 1
            if in_deg[child] == 0:
                queue.append(child)

    if len(order) != len(ids):
        cyclic = [nid for nid in ids if in_deg[nid] > 0]
        raise DAGExecutionError(
            f"flow graph contains a cycle through nodes {cyclic!r}; "
            "use the PLL super-net evaluator for closed-loop topologies."
        )
    return order


# ----------------------------------------------------------------- executor


@dataclass
class _OffsetGrid:
    f_min: float
    f_max: float
    resolution: int

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> _OffsetGrid:
        og = meta.get("offsets", {}) if isinstance(meta.get("offsets"), dict) else {}
        return cls(
            f_min=float(og.get("f_min", 10.0)),
            f_max=float(og.get("f_max", 1.0e8)),
            resolution=int(og.get("resolution", 256)),
        )


class DAGExecutor:
    """Topologically evaluate a :class:`FlowGraph` as a differentiable DAG.

    Parameters
    ----------
    graph:
        FlowGraph instance. Must be acyclic; cycles raise
        :class:`DAGExecutionError`.
    offsets:
        Optional ``[F]`` tensor of frequency offsets in Hz (log-spaced is
        typical). If omitted, taken from ``graph.meta["offsets"]`` or
        defaults to a 256-point grid 10 Hz - 100 MHz.
    device, dtype:
        Tensor placement.
    """

    def __init__(
        self,
        graph: FlowGraph,
        offsets: torch.Tensor | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.graph = graph
        self.device = torch.device(device)
        self.dtype = dtype
        self._grid = _OffsetGrid.from_meta(graph.meta)
        if offsets is None:
            self._offsets = torch.logspace(
                torch.log10(torch.tensor(self._grid.f_min)).item(),
                torch.log10(torch.tensor(self._grid.f_max)).item(),
                steps=self._grid.resolution,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            self._offsets = offsets.to(device=self.device, dtype=self.dtype)
        self.values: dict[str, dict[str, SpectrumObject]] = {}

    # --------------------------------------------------------- public API

    @property
    def offsets(self) -> torch.Tensor:
        return self._offsets

    def execute(self) -> dict[str, dict[str, SpectrumObject]]:
        order = _detect_cycle_or_topo(self.graph)
        nodes_by_id = {n.id: n for n in self.graph.nodes}
        for nid in order:
            node = nodes_by_id[nid]
            inputs = self._gather_inputs(nid)
            self.values[nid] = self._dispatch(node, inputs)
        return self.values

    def sink_spectrum(self) -> tuple[str, SpectrumObject]:
        """Return ``(sink_node_id, SpectrumObject)`` of the graph output.

        Resolution rules:

        1. If ``graph.meta["output_node_id"]`` is set, use that node.
        2. Else find the unique node with no outgoing spectrum edges that
           still has at least one ``SpectrumObject`` value; raise if
           ambiguous.
        """
        if not self.values:
            raise DAGExecutionError("call execute() before sink_spectrum()")

        meta_pick = self.graph.meta.get("output_node_id")
        if isinstance(meta_pick, str):
            if meta_pick not in self.values:
                raise DAGExecutionError(
                    f"output_node_id={meta_pick!r} not found in evaluated graph"
                )
            return meta_pick, self._first_spectrum(meta_pick)

        # An edge only "consumes" its source node if its destination
        # actually exists in the graph; dangling edges (dst not present)
        # don't disqualify a node from being a sink. This matches the
        # GUI's tolerant rendering of legacy / partially-edited graphs.
        existing_ids = set(self.values)
        outgoing = {
            e.src_id for e in self.graph.edges if e.dst_id in existing_ids
        }
        sinks = [nid for nid in self.values if nid not in outgoing]
        if not sinks:
            raise DAGExecutionError("no sink node found (graph fully cyclical?)")
        if len(sinks) > 1:
            raise DAGExecutionError(
                f"ambiguous sink: {sinks!r}; set graph.meta['output_node_id']"
            )
        return sinks[0], self._first_spectrum(sinks[0])

    # --------------------------------------------------------- internals

    def _first_spectrum(self, node_id: str) -> SpectrumObject:
        out = self.values[node_id]
        for v in out.values():
            if isinstance(v, SpectrumObject):
                return v
        raise DAGExecutionError(f"node {node_id!r} produced no SpectrumObject output")

    def _gather_inputs(self, node_id: str) -> dict[str, SpectrumObject]:
        inputs: dict[str, SpectrumObject] = {}
        for e in self.graph.edges:
            if e.dst_id != node_id:
                continue
            src_outputs = self.values.get(e.src_id, {})
            if e.src_port not in src_outputs:
                # Source node didn't emit on this port; tolerate (the GUI
                # also tolerates dangling edges silently).
                continue
            inputs[e.dst_port] = src_outputs[e.src_port]
        return inputs

    def _empty_spec(self, f_center_hz: float) -> SpectrumObject:
        return SpectrumObject.empty(
            batch=1,
            f_center=f_center_hz,
            f_min=self._grid.f_min,
            f_max=self._grid.f_max,
            resolution=self._grid.resolution,
            device=self.device,
            dtype=self.dtype,
        )

    def _dispatch(
        self,
        node: NodeInstance,
        inputs: dict[str, SpectrumObject],
    ) -> dict[str, SpectrumObject]:
        ntype = node.type

        if ntype in _PLL_ONLY_TYPES:
            raise DAGExecutionError(
                f"node {node.id!r} of type {ntype!r} is PLL-internal; the DAG "
                "executor cannot handle closed-loop feedback. Route the graph "
                "through rfnn.io.flow_graph.flow_graph_to_supernet instead."
            )

        if ntype in _SOURCE_TYPES:
            return self._dispatch_source(node)

        if ntype == "DDS":
            return self._dispatch_dds(node, inputs)

        if ntype in _CHAIN_TYPES:
            return self._dispatch_chain(node, inputs)

        if ntype == "Mixer":
            return self._dispatch_mixer(node, inputs)

        if ntype == _DIVIDER_TYPE:
            return self._dispatch_divider(node, inputs)

        if ntype == "OffsetLoopPLL":
            return self._dispatch_offset_pll(node, inputs)

        if ntype == _LOOP_MOTIF_TYPE:
            return self._dispatch_loop_motif(node, inputs)

        raise DAGExecutionError(f"no dispatch handler for node type {ntype!r}")

    def _dispatch_source(self, node: NodeInstance) -> dict[str, SpectrumObject]:
        inst = _instantiate(node).to(device=self.device, dtype=self.dtype)
        spec = self._empty_spec(_source_carrier_hz(node, self.graph.meta))
        out = inst.forward(spec)
        # Publish the output spectrum on every declared OUT port so
        # downstream nodes can pick whichever they wired.
        return {p.name: out for p in inst.NODE_SPEC.ports if p.direction == "out"}

    def _dispatch_dds(
        self,
        node: NodeInstance,
        inputs: dict[str, SpectrumObject],
    ) -> dict[str, SpectrumObject]:
        """Dispatch a DDS node, consuming upstream clock PN when wired.

        Prior to M14.4-pre the DDS was classified as a pure source and
        ``_dispatch_source`` synthesised a clean empty spectrum regardless
        of what the flow graph wired to its ``clock`` port. That silently
        discarded the reference-oscillator noise and produced unrealistic
        near-zero jitter for DDS-heavy solutions, which the search would
        then happily exploit.

        Behaviour here:

        * If the ``clock`` port is wired we take the upstream spectrum,
          re-label its ``f_center`` as the DDS output tone (``f_out_hz``)
          and let :meth:`DDS.forward` add DAC + truncation noise on top.
          This matches the Vankka convention already documented in
          :class:`rfnn.nodes.dds.DDS.forward`.
        * If the ``clock`` port is *not* wired we fall back to the legacy
          "DDS as source" behaviour (empty spec at ``f_out_hz``). That
          preserves compatibility with older hand-authored graphs that
          relied on DDS self-sourcing.
        """
        inst = _instantiate(node).to(device=self.device, dtype=self.dtype)
        carrier_hz = _source_carrier_hz(node, self.graph.meta)

        clk = inputs.get("clock")
        if clk is None:
            # No upstream wiring -> use the static ``f_clk_hz`` parameter
            # exactly as authored.  This preserves compatibility with
            # legacy hand-built DDS-source graphs.
            spec_in = self._empty_spec(carrier_hz)
            out = inst.forward(spec_in)
        else:
            # Retune the upstream spectrum to the DDS output carrier so
            # downstream mixers / filters see the correct f_center. The
            # offsets / L_lin / spurs tensors are reused (and therefore
            # remain part of the autograd graph).
            fc = torch.full(
                (clk.batch,), float(carrier_hz),
                device=clk.device, dtype=clk.dtype,
            )
            spec_in = replace(clk, f_center=fc)
            # M14.13-fix Bug C: pin the DDS effective clock to the
            # ACTUAL upstream carrier (``clk.f_center``) so the
            # DAC-noise floor and Nyquist hinge use the real clock,
            # not whatever ``f_clk_hz`` happened to be saved in the
            # JSON.  This eliminates the "f_clk param says 1.04 GHz
            # but upstream wires 7.2 GHz" pathology by construction.
            with inst.with_clock(clk.f_center):
                out = inst.forward(spec_in)
        return {p.name: out for p in inst.NODE_SPEC.ports if p.direction == "out"}

    def _dispatch_chain(
        self,
        node: NodeInstance,
        inputs: dict[str, SpectrumObject],
    ) -> dict[str, SpectrumObject]:
        in_names, out_names = _CHAIN_IO[node.type]
        spec_in: SpectrumObject | None = None
        for name in in_names:
            if name in inputs:
                spec_in = inputs[name]
                break
        if spec_in is None:
            raise DAGExecutionError(
                f"chain node {node.id!r} ({node.type}) has no input wired "
                f"on any of {in_names}"
            )
        inst = _instantiate(node).to(device=self.device, dtype=self.dtype)
        out = inst.forward(spec_in)
        return {p.name: out for p in inst.NODE_SPEC.ports if p.direction == "out"}

    def _dispatch_divider(
        self,
        node: NodeInstance,
        inputs: dict[str, SpectrumObject],
    ) -> dict[str, SpectrumObject]:
        """Open-loop static prescaler: ``f_out = f_in / N``,
        ``L_out = L_in / N^2 + floor``.

        Tolerates either the NODE_SPEC port name (``vco_in``) or the
        generic chain wiring (``rf_in``) that CellOp exports use.
        """
        spec_in: SpectrumObject | None = None
        for name in ("vco_in", "rf_in"):
            if name in inputs:
                spec_in = inputs[name]
                break
        if spec_in is None and inputs:
            spec_in = next(iter(inputs.values()))
        if spec_in is None:
            raise DAGExecutionError(
                f"IntegerDivider {node.id!r} has no input edge; an open-loop "
                "divider needs an upstream spectrum"
            )
        n_div = max(float(node.params.get("n_div", 1.0)), 1.0)
        floor_dbc = float(node.params.get("floor_dbc_hz", -160.0))
        floor_lin = 10.0 ** (floor_dbc / 10.0)
        floor_t = spec_in.L_lin.new_full((spec_in.L_lin.shape[0], 1), floor_lin)
        l_out = spec_in.L_lin / (n_div ** 2) + floor_t
        spurs_out = (
            spec_in.spurs / (n_div ** 2) if spec_in.spurs is not None
            else spec_in.spurs
        )
        out = replace(
            spec_in, L_lin=l_out, spurs=spurs_out,
            f_center=spec_in.f_center / n_div,
        )
        # Publish on every plausible out-port name so downstream edges
        # wired as fb_out / noise / rf_out all resolve.
        return {"fb_out": out, "noise": out, "rf_out": out}

    def _dispatch_offset_pll(
        self,
        node: NodeInstance,
        inputs: dict[str, SpectrumObject],
    ) -> dict[str, SpectrumObject]:
        """Dispatch :class:`OffsetLoopPLL` (M14.6).

        Requires both ``ref_in`` and ``lo_in`` to be wired. The output
        spectrum is published on the declared ``out`` port. The
        feedback mixer + IF divider closed-loop physics is solved
        analytically inside ``OffsetLoopPLL.forward`` so the
        surrounding flow graph stays acyclic.
        """
        if "ref_in" not in inputs or "lo_in" not in inputs:
            raise DAGExecutionError(
                f"OffsetLoopPLL {node.id!r} requires both 'ref_in' and "
                "'lo_in' input edges"
            )
        inst = _instantiate(node).to(device=self.device, dtype=self.dtype)
        out = inst.forward(inputs["ref_in"], inputs["lo_in"])
        return {"out": out}

    def _dispatch_loop_motif(
        self,
        node: NodeInstance,
        inputs: dict[str, SpectrumObject],
    ) -> dict[str, SpectrumObject]:
        """Dispatch :class:`rfnn.nodes.loop_motif.LoopMotif` (M14.7).

        ``LoopMotif`` exposes up to three input ports; which subset is
        actually required is decided by the recipe string:

        * ``ref_in``   -- mandatory (PFD compare port)
        * ``aux_in_1`` -- required iff recipe contains ``mix:lo``
        * ``aux_in_2`` -- required iff recipe contains ``ddsdiv:R``

        We delegate the inspection to
        :func:`rfnn.nodes.loop_motif.recipe_needs_aux` so the DAG executor
        and the node implementation agree byte-for-byte.
        """
        from rfnn.nodes.loop_motif import recipe_needs_aux

        recipe = str(node.params.get("recipe", "div:96"))
        needs_lo, needs_dds = recipe_needs_aux(recipe)

        if "ref_in" not in inputs:
            raise DAGExecutionError(
                f"LoopMotif {node.id!r} requires the mandatory 'ref_in' edge"
            )
        if needs_lo and "aux_in_1" not in inputs:
            raise DAGExecutionError(
                f"LoopMotif {node.id!r} recipe {recipe!r} contains a 'mix:lo' "
                "stage but no 'aux_in_1' edge was wired"
            )
        if needs_dds and "aux_in_2" not in inputs:
            raise DAGExecutionError(
                f"LoopMotif {node.id!r} recipe {recipe!r} contains a 'ddsdiv' "
                "stage but no 'aux_in_2' edge was wired"
            )

        inst = _instantiate(node).to(device=self.device, dtype=self.dtype)
        out = inst.forward(
            inputs["ref_in"],
            aux_lo_spec=inputs.get("aux_in_1") if needs_lo else None,
            aux_dds_clk_spec=inputs.get("aux_in_2") if needs_dds else None,
        )
        return {"out": out}

    def _dispatch_mixer(
        self,
        node: NodeInstance,
        inputs: dict[str, SpectrumObject],
    ) -> dict[str, SpectrumObject]:
        if "lo" not in inputs or "rf" not in inputs:
            raise DAGExecutionError(
                f"Mixer {node.id!r} requires both 'lo' and 'rf' input edges"
            )
        inst = _instantiate(node).to(device=self.device, dtype=self.dtype)
        rf_level_dbm = float(node.params.get("rf_level_dbm",
                                             node.params.get("p_rf_dbm", -10.0)))
        if_spec = inst.propagate_noise(
            inputs["lo"], inputs["rf"], rf_level_dbm=rf_level_dbm
        )
        # Also write the (m,n) intermod spurs onto the output spectrum so
        # downstream consumers see a single fully-populated SpectrumObject.
        if_spec = inst.add_to(
            if_spec,
            f_lo_hz=inputs["lo"].f_center,
            f_rf_hz=inputs["rf"].f_center,
        )
        return {"if_out": if_spec, "spurs": if_spec}


# ----------------------------------------------------------------- top-level


def evaluate_dag(
    graph: FlowGraph,
    offsets: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[str, SpectrumObject, dict[str, dict[str, SpectrumObject]]]:
    """Convenience wrapper: run :class:`DAGExecutor` and return the sink.

    Returns ``(sink_node_id, sink_spectrum, all_port_values)``.
    """
    ex = DAGExecutor(graph, offsets=offsets, device=device, dtype=dtype)
    values = ex.execute()
    sink_id, spec = ex.sink_spectrum()
    return sink_id, spec, values


# ----------------------------------------------------------------- registry sanity

# Surface a list of "callable in DAG mode" types for the API dispatcher.
DAG_SUPPORTED_TYPES = (
    _SOURCE_TYPES | _CHAIN_TYPES | {"Mixer", "DDS", _DIVIDER_TYPE}
    | _TWO_INPUT_TYPES | {_LOOP_MOTIF_TYPE}
)


def graph_is_pure_dag(graph: FlowGraph) -> bool:
    """Return True iff the graph contains zero PLL-internal nodes and is acyclic."""
    if any(n.type in _PLL_ONLY_TYPES for n in graph.nodes):
        return False
    try:
        _detect_cycle_or_topo(graph)
    except DAGExecutionError:
        return False
    return True
