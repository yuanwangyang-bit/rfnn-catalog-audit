"""Symbolic carrier equations and legality checks for LoopMotif
feedback chains (TC3, plan S6.3).

Every stage transform in the recipe DSL is *affine* in the carrier, so
the loop's output frequency is always a linear expression over the
source carriers::

    f_out = a * f_ref + b * f_lo        (b in {0, +k, -k})

``LinExpr`` is that tiny closed-form -- no CAS dependency needed.
On top of it this module provides:

* ``carrier_equation``   -- the symbolic frequency equation of a chain,
  with per-mixer sideband AND image-branch expressions preserved
  (never collapsed into a magnitude);
* ``check_closure``      -- target-frequency solvability + PFD /
  feedback-closure legality with readable error strings.  When the LO
  is left free the equation is solved for it;
* ``check_graph_loop_motifs`` -- graph-level wiring audit: dangling
  (wired-but-unused) LO / DDS-clock ports and missing required ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rfnn.nodes.loop_motif import StageSpec, parse_recipe
from rfnn.nodes.loop_motif_ast import MotifExpr

#: PFD comparison-frequency legality window (min mirrors the
#: physics-consistency certificate threshold).
F_PFD_MIN_HZ = 1.0e6
F_PFD_MAX_HZ = 500.0e6


# ------------------------------------------------------------------ LinExpr


@dataclass(frozen=True)
class LinExpr:
    """Affine expression ``sum(coeff * var) + const`` over carrier vars."""

    coeffs: tuple[tuple[str, float], ...] = ()
    const: float = 0.0

    @staticmethod
    def var(name: str) -> "LinExpr":
        return LinExpr(((name, 1.0),))

    def _as_dict(self) -> dict[str, float]:
        return dict(self.coeffs)

    def scale(self, k: float) -> "LinExpr":
        return LinExpr(
            tuple((v, c * k) for v, c in self.coeffs if c * k != 0.0),
            self.const * k,
        )

    def add(self, other: "LinExpr") -> "LinExpr":
        d = self._as_dict()
        for v, c in other.coeffs:
            d[v] = d.get(v, 0.0) + c
        return LinExpr(
            tuple(sorted((v, c) for v, c in d.items() if c != 0.0)),
            self.const + other.const,
        )

    def rsub(self, other: "LinExpr") -> "LinExpr":
        """Return ``other - self``."""
        return other.add(self.scale(-1.0))

    def coeff(self, var: str) -> float:
        return self._as_dict().get(var, 0.0)

    def evaluate(self, values: dict[str, float]) -> float:
        out = self.const
        for v, c in self.coeffs:
            if v not in values:
                raise KeyError(
                    f"cannot evaluate {self.render()}: no value for {v!r}"
                )
            out += c * float(values[v])
        return out

    def render(self) -> str:
        """Human-readable form, e.g. ``f_lo - 32*f_ref``."""
        parts: list[str] = []
        for v, c in self.coeffs:
            if c == 1.0:
                term = v
            elif c == -1.0:
                term = f"-{v}"
            else:
                term = f"{c:g}*{v}"
            if not parts:
                parts.append(term)
            elif term.startswith("-"):
                parts.append(f"- {term[1:]}")
            else:
                parts.append(f"+ {term}")
        if self.const != 0.0 or not parts:
            c = self.const
            if not parts:
                parts.append(f"{c:g}")
            elif c < 0:
                parts.append(f"- {-c:g}")
            else:
                parts.append(f"+ {c:g}")
        return " ".join(parts)


# ------------------------------------------------------------------ equation


@dataclass(frozen=True)
class MixImage:
    """Sideband / image record of one mixer stage (never abs()ed).

    ``chosen`` is the branch the recipe selects; ``image`` is the
    other closure of the same hardware (the rejected sideband).
    """

    stage_index: int
    sideband: str            # "+" (sum) or "-" (difference)
    chosen: LinExpr          # VCO-side carrier of the selected branch
    image: LinExpr           # VCO-side carrier of the image branch


@dataclass(frozen=True)
class CarrierAnalysis:
    """Symbolic result of walking a feedback chain PFD -> VCO."""

    expr: LinExpr                      # f_out over {f_ref, f_lo}
    images: tuple[MixImage, ...]       # one per mix stage
    uses_lo: bool
    uses_clk: bool

    @property
    def equation(self) -> str:
        return f"f_out = {self.expr.render()}"


def _stages_of(chain: MotifExpr | str | tuple) -> tuple[StageSpec, ...]:
    if isinstance(chain, str):
        return parse_recipe(chain)
    if isinstance(chain, MotifExpr):
        return chain.to_stages()
    return tuple(chain)


def carrier_equation(chain: MotifExpr | str) -> CarrierAnalysis:
    """Symbolic frequency equation of a feedback chain.

    Accepts an AST expression or a recipe string.  The walk mirrors
    ``LoopMotif.carrier_from_ref`` exactly, but over ``LinExpr`` so
    the result stays symbolic in ``f_ref`` / ``f_lo``.
    """
    stages = _stages_of(chain)
    f = LinExpr.var("f_ref")
    f_lo = LinExpr.var("f_lo")
    images: list[MixImage] = []
    uses_lo = uses_clk = False
    for i, s in enumerate(reversed(stages)):
        idx = len(stages) - 1 - i
        if s.kind == "div":
            f = f.scale(float(s.arg))
        elif s.kind == "mult":
            f = f.scale(1.0 / float(s.arg))
        elif s.kind == "ddsdiv":
            f = f.scale(float(s.arg))
            uses_clk = True
        elif s.kind == "mix":
            uses_lo = True
            sum_branch = f.add(f_lo)          # f + f_lo
            diff_branch = f.rsub(f_lo)        # f_lo - f
            if s.sideband == "-":
                chosen, image = diff_branch, sum_branch
            else:
                chosen, image = sum_branch, diff_branch
            images.append(MixImage(idx, s.sideband, chosen, image))
            f = chosen
    return CarrierAnalysis(
        expr=f, images=tuple(images),
        uses_lo=uses_lo, uses_clk=uses_clk,
    )


# ------------------------------------------------------------------ closure


@dataclass
class ClosureReport:
    """Solvability + legality verdict for one loop closure.

    ``ok`` is true iff there are no errors.  All messages are
    complete, human-readable sentences (plan S6.3).
    """

    equation: str = ""
    ok: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    assignments: dict[str, float] = field(default_factory=dict)
    f_out_hz: float | None = None
    f_pfd_hz: float | None = None
    n_eff: float | None = None
    images: tuple[MixImage, ...] = ()


def check_closure(
    chain: MotifExpr | str,
    *,
    f_ref_hz: float,
    f_target_hz: float | None = None,
    f_lo_hz: float | None = None,
    rel_tol: float = 1.0e-6,
    f_pfd_min_hz: float = F_PFD_MIN_HZ,
    f_pfd_max_hz: float = F_PFD_MAX_HZ,
) -> ClosureReport:
    """Check whether a feedback chain legally closes on a target.

    * generates the symbolic frequency equation;
    * solves for a free LO when the recipe uses ``mix`` and ``f_lo_hz``
      is not given (requires ``f_target_hz``);
    * verifies PFD legality (``f_pfd = f_ref`` inside the window) and
      feedback closure (positive VCO carrier -- a low-side mixer can
      produce a non-positive one, which is reported, never rectified);
    * preserves the sideband / image branches in the report.
    """
    rep = ClosureReport()
    try:
        ana = carrier_equation(chain)
    except ValueError as exc:
        rep.errors.append(f"recipe does not parse: {exc}")
        return rep
    rep.equation = ana.equation
    rep.images = ana.images

    stages = _stages_of(chain)
    n_eff = 1.0
    for s in stages:
        if s.kind in ("div", "ddsdiv"):
            n_eff *= float(s.arg)
        elif s.kind == "mult":
            n_eff /= float(s.arg)
    rep.n_eff = n_eff

    if f_ref_hz <= 0:
        rep.errors.append(
            f"reference carrier must be positive, got {f_ref_hz:g} Hz"
        )
        return rep
    values: dict[str, float] = {"f_ref": float(f_ref_hz)}

    # --- LO handling: supplied, solved, or unused -----------------------
    if ana.uses_lo:
        if f_lo_hz is not None:
            values["f_lo"] = float(f_lo_hz)
        elif f_target_hz is not None:
            b = ana.expr.coeff("f_lo")
            if b == 0.0:
                rep.errors.append(
                    "internal: recipe uses mix but the LO coefficient "
                    "vanished from the carrier equation"
                )
                return rep
            partial = LinExpr(
                tuple((v, c) for v, c in ana.expr.coeffs if v != "f_lo"),
                ana.expr.const,
            ).evaluate(values)
            f_lo_solved = (float(f_target_hz) - partial) / b
            if f_lo_solved <= 0:
                rep.errors.append(
                    f"the equation {ana.equation} has no physical LO "
                    f"solution for f_target = {f_target_hz:g} Hz at "
                    f"f_ref = {f_ref_hz:g} Hz: it requires f_lo = "
                    f"{f_lo_solved:g} Hz (must be positive)"
                )
                return rep
            values["f_lo"] = f_lo_solved
            rep.assignments["f_lo"] = f_lo_solved
        else:
            rep.errors.append(
                "underdetermined closure: the recipe uses mix:lo but "
                "neither f_lo_hz nor f_target_hz was given, so the "
                f"equation {ana.equation} cannot be evaluated"
            )
            return rep
    elif f_lo_hz is not None:
        rep.warnings.append(
            "an LO carrier was supplied but the recipe contains no mix "
            "stage; the LO is dangling and does not enter the carrier "
            "equation"
        )

    # --- evaluate + legality --------------------------------------------
    f_out = ana.expr.evaluate(values)
    rep.f_out_hz = f_out
    rep.f_pfd_hz = float(f_ref_hz)

    if f_out <= 0:
        low_side = any(im.sideband == "-" for im in ana.images)
        detail = (
            " (the low-side mix:lo- branch selected f_lo - f, and the "
            "chain value exceeds the LO)" if low_side else ""
        )
        rep.errors.append(
            f"invalid feedback closure: {ana.equation} evaluates to "
            f"{f_out:g} Hz, which is not a positive VCO carrier{detail}"
        )
    if not (f_pfd_min_hz <= f_ref_hz <= f_pfd_max_hz):
        rep.errors.append(
            f"PFD comparison frequency {f_ref_hz:g} Hz is outside the "
            f"legal window [{f_pfd_min_hz:g}, {f_pfd_max_hz:g}] Hz"
        )
    if f_target_hz is not None and f_out > 0:
        err = abs(f_out - float(f_target_hz)) / max(abs(f_target_hz), 1.0)
        if err > rel_tol:
            rep.errors.append(
                f"target frequency unreachable: {ana.equation} gives "
                f"f_out = {f_out:g} Hz but the target is "
                f"{f_target_hz:g} Hz (relative error {err:.3g} > "
                f"tolerance {rel_tol:g}); with this recipe the free "
                "parameters admit no better solution"
            )
    # image proximity: if the rejected sideband lands on the chosen
    # carrier the mixer cannot separate them.
    for im in ana.images:
        try:
            f_img = im.image.evaluate(values)
        except KeyError:
            continue
        if f_out > 0 and f_img > 0 and abs(f_img - f_out) < 1e-9 * f_out:
            rep.warnings.append(
                f"mix stage {im.stage_index}: the image branch "
                f"({im.image.render()}) coincides with the selected "
                f"branch ({im.chosen.render()}); the sidebands are "
                "degenerate at this operating point"
            )

    rep.ok = not rep.errors
    return rep


# ------------------------------------------------------------------ graph


def check_graph_loop_motifs(graph_dict: dict[str, Any]) -> ClosureReport:
    """Wiring audit of every LoopMotif in a serialized FlowGraph.

    Detects, with readable messages:

    * **missing** required sources (recipe has ``mix:lo`` but
      ``aux_in_1`` unwired; ``ddsdiv`` but ``aux_in_2`` unwired) -->
      errors;
    * **dangling** sources (``aux_in_1`` / ``aux_in_2`` wired although
      the recipe never consumes them) --> warnings.
    """
    rep = ClosureReport()
    nodes = graph_dict.get("nodes") or []
    edges = graph_dict.get("edges") or []
    wired: dict[str, set[str]] = {}
    for e in edges:
        wired.setdefault(e["dst_id"], set()).add(e.get("dst_port", ""))

    for node in nodes:
        if node.get("type") != "LoopMotif":
            continue
        nid = node["id"]
        recipe = str((node.get("params") or {}).get("recipe", "div:96"))
        try:
            ana = carrier_equation(recipe)
        except ValueError as exc:
            rep.errors.append(
                f"LoopMotif {nid!r}: recipe {recipe!r} does not parse: "
                f"{exc}"
            )
            continue
        ports = wired.get(nid, set())
        if ana.uses_lo and "aux_in_1" not in ports:
            rep.errors.append(
                f"LoopMotif {nid!r}: recipe {recipe!r} contains a mix "
                "stage but no LO is wired into aux_in_1, so the loop "
                "cannot close"
            )
        if not ana.uses_lo and "aux_in_1" in ports:
            rep.warnings.append(
                f"LoopMotif {nid!r}: aux_in_1 is wired but recipe "
                f"{recipe!r} contains no mix stage -- the LO is "
                "dangling and will be ignored at evaluation time"
            )
        if ana.uses_clk and "aux_in_2" not in ports:
            rep.errors.append(
                f"LoopMotif {nid!r}: recipe {recipe!r} contains a "
                "ddsdiv stage but no DDS clock is wired into aux_in_2"
            )
        if not ana.uses_clk and "aux_in_2" in ports:
            rep.warnings.append(
                f"LoopMotif {nid!r}: aux_in_2 is wired but recipe "
                f"{recipe!r} contains no ddsdiv stage -- the clock is "
                "dangling and will be ignored at evaluation time"
            )
    rep.ok = not rep.errors
    return rep
