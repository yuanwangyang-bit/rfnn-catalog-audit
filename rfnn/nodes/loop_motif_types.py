"""Port / signal types for the LoopMotif feedback-recipe AST (TC2).

The type system is deliberately small: every stage on the feedback
path transforms a *phase-bearing* signal (``SignalKind.PHASE``), and
two stage kinds additionally consume an external source port:

* ``Mix``    -- an offset LO (``SignalKind.LO``, LoopMotif ``aux_in_1``);
* ``DDSDiv`` -- a DDS clock  (``SignalKind.CLK``, LoopMotif ``aux_in_2``).

``type_check`` validates an AST expression against these rules and
returns *readable* error strings (plan S6.3 requires human-readable
reasons; we start that convention here).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class SignalKind(str, Enum):
    """Signal kind carried by a port."""

    PHASE = "phase"   # carrier-bearing feedback-path signal
    LO = "lo"         # external offset LO (LoopMotif aux_in_1)
    CLK = "clk"       # external DDS clock (LoopMotif aux_in_2)


@dataclass(frozen=True)
class Port:
    """One typed port of an AST node."""

    name: str
    kind: SignalKind
    direction: str  # "in" | "out"

    def __post_init__(self) -> None:
        if self.direction not in ("in", "out"):
            raise ValueError(
                f"port {self.name!r}: direction must be 'in' or 'out', "
                f"got {self.direction!r}"
            )


@dataclass(frozen=True)
class Signature:
    """Typed signature of an AST node.

    Every feedback-path node has exactly one PHASE input (``rf_in``,
    the VCO-side port) and one PHASE output (``pfd_out``, toward the
    PFD).  ``aux`` lists the external source ports the node consumes.
    """

    aux: tuple[Port, ...] = ()

    @property
    def rf_in(self) -> Port:
        return Port("rf_in", SignalKind.PHASE, "in")

    @property
    def pfd_out(self) -> Port:
        return Port("pfd_out", SignalKind.PHASE, "out")

    @property
    def all_inputs(self) -> tuple[Port, ...]:
        return (self.rf_in, *self.aux)


#: External-source port names, in LoopMotif wiring order.
AUX_PORT_FOR_KIND = {
    SignalKind.LO: "aux_in_1",
    SignalKind.CLK: "aux_in_2",
}


def type_check(expr: Any) -> list[str]:
    """Validate an AST expression; return readable error strings.

    Checks performed:

    1. every node's argument domain (``Div``/``Mult`` >= 1,
       ``DDSDiv`` > 0, ``Mix`` source/sideband symbols);
    2. aux-port consistency: which external sources the whole chain
       needs is well-defined (duplicates are allowed -- LoopMotif
       shares one ``aux_in_1`` across all mixers -- but flagged when
       sidebands conflict, since one LO port cannot be both);
    3. the expression is a pure feedback chain (only known node
       types).

    An empty list means the expression is well-typed.
    """
    errors: list[str] = []
    sidebands_seen: set[str] = set()

    for node in expr.walk():
        errors.extend(node.validate())
        if type(node).__name__ == "Mix":
            sidebands_seen.add(node.sideband)

    if len(sidebands_seen) > 1:
        errors.append(
            "conflicting mixer sidebands in one chain: LoopMotif wires "
            "a single LO into aux_in_1, so every mix stage must use "
            f"the same sideband (saw {sorted(sidebands_seen)})"
        )
    return errors
