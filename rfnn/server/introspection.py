"""Walk the live RFNode subclasses and serialise their NODE_SPEC.

The frontend uses the result to populate the node palette (one card per
type, grouped by ``category``) and to auto-generate the property panel
(one form field per :class:`~rfnn.core.schema.ParamSpec`).

Doing this server-side (rather than letting the GUI hard-code a list of
nodes) means new RFNode subclasses become available in the editor the
moment they're imported - no JS changes required. This is the same
contract the M6 flow-graph format uses, so the editor and the on-disk
format stay in lock-step automatically.
"""

from __future__ import annotations

from typing import Any

from rfnn.core.node import RFNode
from rfnn.io.flow_graph import TYPE_REGISTRY, _register_node_types


def list_node_types() -> list[dict[str, Any]]:
    """Return ``[{type_name, category, description, ports, params, defaults}]``.

    The ``defaults`` field is the dict you would get from
    :meth:`RFNode.to_dict` on a freshly-instantiated node (where possible).
    The frontend uses it as the seed value for new nodes dropped on canvas.
    """
    _register_node_types()
    out: list[dict[str, Any]] = []
    for _type_name, cls in sorted(TYPE_REGISTRY.items()):
        spec = cls.NODE_SPEC
        out.append(
            {
                "type_name": spec.type_name,
                "category": spec.category,
                "description": spec.description,
                "ports": [p.to_dict() for p in spec.ports],
                "params": [p.to_dict() for p in spec.params],
                "defaults": _safe_default_params(cls, spec),
            }
        )
    return out


def _safe_default_params(cls: type[RFNode], spec: Any) -> dict[str, float]:
    """Best-effort: return ``{param_name: default_value}`` from the schema.

    We don't actually instantiate the node here because some constructors
    take operating-point arguments (``f_pfd_hz``, ``f_carrier_hz``, ...)
    that only make sense at design time. Falling back to the declared
    defaults from :class:`ParamSpec` matches what the GUI shows on a
    blank canvas, which is the right pedagogical default.
    """
    return {p.name: p.default for p in spec.params}


def get_node_type(type_name: str) -> dict[str, Any]:
    """Return one node-type schema by name (404 mapping is handled by app)."""
    for entry in list_node_types():
        if entry["type_name"] == type_name:
            return entry
    raise KeyError(type_name)
