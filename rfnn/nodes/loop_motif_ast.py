"""AST for LoopMotif feedback recipes (TC2, plan S6.2).

Node set (initial version)::

    Div(N), Mult(M), Mix(source, sideband), DDSDiv(R),
    Compose(a, b), Identity()

Every node provides the five interfaces required by the plan:

1. **port types**       -- ``signature()`` (see loop_motif_types);
2. **carrier transform**-- ``carrier_pfd_to_vco(f, aux)``, the exact
   per-stage transform ``LoopMotif.carrier_from_ref`` applies;
3. **phase gain**       -- ``phase_gain()``, small-signal gain from
   the node's VCO-side port to its PFD-side port (``1/N_eff`` for the
   whole chain);
4. **noise injection**  -- ``noise_injections(expr)``: descriptor list
   of every additive noise source with its downstream gain to the
   PFD, mirroring ``LoopMotif.forward``'s ``dl_gain`` wiring;
5. **compat export**    -- ``to_stages()`` / ``to_recipe()`` /
   ``to_loop_motif()`` down-convert to the string DSL and the live
   ``LoopMotif`` node.

The AST is immutable (frozen dataclasses) with structural equality;
canonicalisation / rewriting is TC4 and deliberately NOT implemented
here (grammar spec: no premature normalisation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from rfnn.nodes.loop_motif import StageSpec, format_recipe
from rfnn.nodes.loop_motif_types import Port, Signature, SignalKind


# ------------------------------------------------------------------ base


@dataclass(frozen=True)
class MotifExpr:
    """Base class for feedback-chain AST nodes."""

    # ---- traversal

    def walk(self) -> Iterator["MotifExpr"]:
        """Yield every node in the expression tree (pre-order)."""
        yield self

    # ---- interfaces (overridden by leaves)

    def signature(self) -> Signature:
        return Signature()

    def validate(self) -> list[str]:
        """Node-local argument-domain errors (readable strings)."""
        return []

    def phase_gain(self) -> float:
        """Small-signal phase gain, VCO-side -> PFD-side."""
        return 1.0

    def carrier_pfd_to_vco(
        self, f: float, aux: dict[str, float] | None = None,
    ) -> float:
        """Carrier transform walking PFD -> VCO (reverse of signal flow).

        ``aux`` supplies external carriers by source name
        (``{"lo": ..., "clk": ...}``); required iff the expression
        consumes the corresponding source.
        """
        return f

    def own_noise(self) -> tuple[str, ...]:
        """LoopMotif floor-parameter names of this node's additive noise."""
        return ()

    def to_stages(self) -> tuple[StageSpec, ...]:
        """Export to the string-DSL stage tuple (VCO -> PFD order)."""
        return ()

    # ---- conveniences (shared)

    def to_recipe(self) -> str:
        stages = self.to_stages()
        if not stages:
            raise ValueError(
                f"{self!r} contains no stages; an empty chain has no "
                "recipe-string representation (LoopMotif needs >= 1 stage)"
            )
        return format_recipe(stages)

    def to_loop_motif(self, batch: int = 1, **kwargs):
        """Build the live ``LoopMotif`` node for this expression."""
        from rfnn.nodes.loop_motif import LoopMotif
        return LoopMotif(recipe=self.to_recipe(), batch=batch, **kwargs)

    def n_eff(self) -> float:
        """Effective divide ratio ``1 / phase_gain`` of the chain."""
        g = self.phase_gain()
        if g <= 0:
            return 1.0
        return 1.0 / g

    def aux_sources(self) -> tuple[SignalKind, ...]:
        """External source kinds consumed anywhere in the expression."""
        out: list[SignalKind] = []
        for node in self.walk():
            for p in node.signature().aux:
                if p.kind not in out:
                    out.append(p.kind)
        return tuple(out)


# ------------------------------------------------------------------ leaves


@dataclass(frozen=True)
class Identity(MotifExpr):
    """No-op stage: gain 1, carrier unchanged, exports to no stages."""


@dataclass(frozen=True)
class Div(MotifExpr):
    """Integer divider ``div:N`` in the feedback path."""

    n: float

    def validate(self) -> list[str]:
        if float(self.n) < 1.0:
            return [f"Div: N must be >= 1, got {self.n}"]
        if float(self.n) != round(float(self.n)):
            return [f"Div: N must be an integer by convention, got {self.n}"]
        return []

    def phase_gain(self) -> float:
        return 1.0 / float(self.n)

    def carrier_pfd_to_vco(self, f, aux=None):
        return f * float(self.n)

    def own_noise(self):
        return ("div_floor_dbc_hz",)

    def to_stages(self):
        return (StageSpec("div", float(self.n)),)


@dataclass(frozen=True)
class Mult(MotifExpr):
    """Frequency multiplier ``mult:M`` in the feedback path."""

    m: float

    def validate(self) -> list[str]:
        if float(self.m) < 1.0:
            return [f"Mult: M must be >= 1, got {self.m}"]
        if float(self.m) != round(float(self.m)):
            return [f"Mult: M must be an integer by convention, got {self.m}"]
        return []

    def phase_gain(self) -> float:
        return float(self.m)

    def carrier_pfd_to_vco(self, f, aux=None):
        return f / float(self.m)

    def own_noise(self):
        return ("mult_floor_dbc_hz",)

    def to_stages(self):
        return (StageSpec("mult", float(self.m)),)


@dataclass(frozen=True)
class DDSDiv(MotifExpr):
    """DDS-as-fractional-divider ``ddsdiv:R``; consumes the DDS clock."""

    r: float

    def validate(self) -> list[str]:
        if float(self.r) <= 0:
            return [f"DDSDiv: R must be > 0, got {self.r}"]
        return []

    def signature(self) -> Signature:
        return Signature(aux=(Port("clk", SignalKind.CLK, "in"),))

    def phase_gain(self) -> float:
        return 1.0 / float(self.r)

    def carrier_pfd_to_vco(self, f, aux=None):
        return f * float(self.r)

    def own_noise(self):
        return ("dds_floor_dbc_hz",)

    def to_stages(self):
        return (StageSpec("ddsdiv", float(self.r)),)


@dataclass(frozen=True)
class Mix(MotifExpr):
    """Feedback mixer ``mix:<source><sideband>``; consumes an LO.

    The sum/difference symbol is preserved verbatim (grammar v1.1);
    it is never collapsed into an absolute value.
    """

    source: str = "lo"
    sideband: str = "+"

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.source != "lo":
            errs.append(
                f"Mix: only source 'lo' is defined in grammar v1.1, "
                f"got {self.source!r}"
            )
        if self.sideband not in ("+", "-"):
            errs.append(
                f"Mix: sideband must be '+' (sum) or '-' (difference), "
                f"got {self.sideband!r}"
            )
        return errs

    def signature(self) -> Signature:
        return Signature(aux=(Port(self.source, SignalKind.LO, "in"),))

    def phase_gain(self) -> float:
        return 1.0  # unity magnitude for both sidebands

    def carrier_pfd_to_vco(self, f, aux=None):
        if aux is None or "lo" not in aux:
            raise ValueError(
                "Mix.carrier_pfd_to_vco needs aux={'lo': f_lo}"
            )
        f_lo = float(aux["lo"])
        if self.sideband == "-":
            return f_lo - f     # low-side; kept signed, never abs()ed
        return f + f_lo         # high-side (sum)

    def own_noise(self):
        return ("mixer_floor_dbc_hz",)

    def to_stages(self):
        return (StageSpec("mix", self.source, self.sideband),)


# ------------------------------------------------------------------ compose


@dataclass(frozen=True)
class Compose(MotifExpr):
    """Sequential composition ``a`` then ``b`` in VCO -> PFD order.

    ``Compose(Mix(), Div(32))`` is the AST for ``mix:lo|div:32``.
    """

    a: MotifExpr
    b: MotifExpr

    def walk(self) -> Iterator[MotifExpr]:
        yield self
        yield from self.a.walk()
        yield from self.b.walk()

    def validate(self) -> list[str]:
        return []  # children are validated via walk()

    def phase_gain(self) -> float:
        return self.a.phase_gain() * self.b.phase_gain()

    def carrier_pfd_to_vco(self, f, aux=None):
        # Walking PFD -> VCO we cross b (nearer the PFD) first.
        return self.a.carrier_pfd_to_vco(
            self.b.carrier_pfd_to_vco(f, aux), aux,
        )

    def to_stages(self):
        return self.a.to_stages() + self.b.to_stages()


# ------------------------------------------------------------------ noise


@dataclass(frozen=True)
class NoiseInjection:
    """One additive noise source of a chain, with its wiring gains.

    * ``floor_param``    -- the LoopMotif floor-parameter this maps to;
    * ``stage_index``    -- position in the flattened stage sequence;
    * ``gain_to_pfd``    -- small-signal gain from the stage's OUTPUT
      port to the PFD (``dl_gain[i+1]`` in ``LoopMotif.forward``);
    * ``external``       -- source name for external injections
      (``"lo"`` / ``"clk"``), or ``""`` for the stage's own floor;
    * ``external_gain``  -- gain from the external port to the PFD
      (LO: ``gain_to_pfd``; DDS clock: ``gain_to_pfd / R``).
    """

    floor_param: str
    stage_index: int
    gain_to_pfd: float
    external: str = ""
    external_gain: float = 0.0


def noise_injections(expr: MotifExpr) -> list[NoiseInjection]:
    """Descriptor list of every noise source in ``expr``.

    Mirrors the ``dl_gain`` computation of ``LoopMotif.forward``: the
    stage at index ``i`` injects at its own output, which sees the
    product of the phase gains of stages ``i+1 .. n-1`` on the way to
    the PFD.
    """
    leaves = [n for n in expr.walk()
              if not isinstance(n, (Compose, Identity))]
    n = len(leaves)
    out: list[NoiseInjection] = []
    for i, node in enumerate(leaves):
        gain = 1.0
        for j in range(i + 1, n):
            gain *= leaves[j].phase_gain()
        for param in node.own_noise():
            inj = NoiseInjection(param, i, gain)
            if isinstance(node, Mix):
                inj = NoiseInjection(
                    param, i, gain,
                    external="lo", external_gain=gain,
                )
            elif isinstance(node, DDSDiv):
                inj = NoiseInjection(
                    param, i, gain,
                    external="clk",
                    external_gain=gain / float(node.r),
                )
            out.append(inj)
    return out


# ------------------------------------------------------------------ builders


def chain(*nodes: MotifExpr) -> MotifExpr:
    """Left-fold ``nodes`` into a Compose chain (VCO -> PFD order)."""
    if not nodes:
        return Identity()
    expr = nodes[0]
    for node in nodes[1:]:
        expr = Compose(expr, node)
    return expr


def from_stages(stages: tuple[StageSpec, ...]) -> MotifExpr:
    """Build an AST from parsed string-DSL stages."""
    nodes: list[MotifExpr] = []
    for s in stages:
        if s.kind == "div":
            nodes.append(Div(float(s.arg)))
        elif s.kind == "mult":
            nodes.append(Mult(float(s.arg)))
        elif s.kind == "ddsdiv":
            nodes.append(DDSDiv(float(s.arg)))
        elif s.kind == "mix":
            nodes.append(Mix(str(s.arg), s.sideband))
        else:  # unreachable while parse_recipe gate-keeps kinds
            raise ValueError(f"unknown stage kind {s.kind!r}")
    return chain(*nodes)
