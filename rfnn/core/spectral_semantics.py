"""Interpretation layer: existing RF nodes / graphs as L0 algebra ops
(TD1, plan S7.3; RFC section 4 "blackbox" and section 10 migration).

``spectral_algebra`` defines the primitive morphisms; this module maps
the LIVE implementations onto them so the algebra formalises -- and is
regression-pinned to -- current behaviour instead of forking it:

* ``as_op(node)``    -- one node instance becomes a spectral op;
* ``blackbox(graph)`` -- a whole FlowGraph becomes a nullary op that
  evaluates to its sink spectrum (topological evaluation, RFC 1).

No numeric path changes: ``as_op`` dispatches to the very same
``forward`` / ``propagate_noise`` calls the DAG executor uses.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from rfnn.core.spectrum import SpectrumObject

SpectralOp = Callable[..., SpectrumObject]


def as_op(node: Any) -> SpectralOp:
    """Interpret an instantiated RF node as an L0 spectral operation.

    Chain nodes (amp, divider, multiplier, filter, DDS...) become
    unary ops ``S -> S``.  A ``Mixer`` becomes a binary op
    ``(S_rf, S_lo) -> S`` matching the DAG executor's dispatch
    (``propagate_noise`` + intermod spur write-back).  ``LoopMotif``
    becomes ``(S_ref, *aux) -> S`` via its own forward.
    """
    type_name = getattr(getattr(node, "NODE_SPEC", None), "type_name",
                        type(node).__name__)

    if type_name == "Mixer":
        def mixer_op(s_rf: SpectrumObject, s_lo: SpectrumObject,
                     *, rf_level_dbm: float = -10.0) -> SpectrumObject:
            out = node.propagate_noise(s_lo, s_rf,
                                       rf_level_dbm=rf_level_dbm)
            return node.add_to(out, f_lo_hz=s_lo.f_center,
                               f_rf_hz=s_rf.f_center)
        return mixer_op

    def unary_op(s: SpectrumObject, *aux: SpectrumObject,
                 **kwargs: Any) -> SpectrumObject:
        return node.forward(s, *aux, **kwargs)
    return unary_op


def blackbox(
    graph: Any,
    *,
    offsets: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Callable[[], SpectrumObject]:
    """Interpret a FlowGraph as a nullary op returning its sink value.

    Internal ports are hidden by composition (RFC 4.5): only the sink
    spectrum escapes; internal noise sources survive as additive
    terms inside it.
    """
    def run() -> SpectrumObject:
        from rfnn.composer.dag_executor import evaluate_dag
        _, spec, _ = evaluate_dag(graph, offsets=offsets,
                                  device=device, dtype=dtype)
        return spec
    return run


__all__ = ["SpectralOp", "as_op", "blackbox"]
