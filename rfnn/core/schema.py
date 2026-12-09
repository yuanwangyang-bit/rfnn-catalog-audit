"""Node metadata: PortSpec, ParamSpec, NodeSpec.

These small dataclasses are the single source of truth for *what an
RFNode looks like from outside*. They drive:

* :meth:`rfnn.core.node.RFNode.to_dict` / :meth:`from_dict` (JSON I/O)
* the M6 flow-graph file format
* the M8 visual flow-editor (each Param renders as a form field, each
  Port draws an in/out connection point)

Design rules:

* **Pure data** — no PyTorch dependency, so the schema can be loaded by a
  GUI that doesn't have torch installed.
* **Engineering units only** (Hz, V, F, Ohm, A/rad, dimensionless).
  Scientists work in physics units; the optimiser's raw / sigmoid /
  log-bound space stays internal to the node.
* ``log_scale=True`` tells the GUI to render a log slider (component
  values, gains).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

# A "kind" tag describes what flows through a port — kept narrow so the
# GUI can colour-code edges and reject ill-typed connections.
PortKind = Literal[
    "spectrum",       # SpectrumObject (the main data bus)
    "noise_psd",      # additive noise PSD only (linear 1/Hz)
    "spurs",          # discrete spur table
    "impedance",      # transimpedance Z(jω) (loop-filter output)
    "control",        # scalar control voltage / digital code
]


@dataclass(frozen=True)
class PortSpec:
    """One input or output of a node."""

    name: str
    kind: PortKind
    direction: Literal["in", "out"]
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParamSpec:
    """One learnable / configurable parameter exposed by a node."""

    name: str
    unit: str
    range_lo: float
    range_hi: float
    default: float
    log_scale: bool = False
    integer: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self, value: float) -> None:
        """Raise :class:`ValueError` if ``value`` falls outside the declared range."""
        if not (self.range_lo <= value <= self.range_hi):
            raise ValueError(
                f"{self.name}={value} outside [{self.range_lo}, {self.range_hi}] {self.unit}"
            )


@dataclass(frozen=True)
class NodeSpec:
    """Complete metadata for a node *type* (class-level)."""

    type_name: str
    category: Literal[
        "source", "loop_filter", "vco", "divider", "modulator",
        "spurs", "mixer", "composer",
        # M9.1 additions: standalone RF chain building blocks.
        "amplifier", "filter",
        # M9.2/M9.3 placeholders so future nodes don't trigger schema-check
        # errors at import time.
        "multiplier", "phase_shifter", "switch", "distribution",
    ]
    description: str
    ports: list[PortSpec] = field(default_factory=list)
    params: list[ParamSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type_name": self.type_name,
            "category": self.category,
            "description": self.description,
            "ports": [p.to_dict() for p in self.ports],
            "params": [p.to_dict() for p in self.params],
        }

    def get_param(self, name: str) -> ParamSpec:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"unknown param {name!r} on {self.type_name}")
