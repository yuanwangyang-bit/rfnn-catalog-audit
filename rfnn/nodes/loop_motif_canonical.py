"""Canonicalisation and LAYERED equivalence for LoopMotif chains and
FlowGraphs (TC4, plan S6.4).

Equivalence hierarchy (plan): 1 AST syntax, 2 port-graph isomorphism,
3 carrier relation, 4 small-signal loop, 5 noise, 6 spurs.  This
module implements levels 1-3 ONLY, and every public API states the
level it certifies.  **A shared final carrier is NEVER treated as full
electrical equivalence**: ``equivalence_level`` can return at most 3,
and the rewrite rules used at level 3 (scale-run folding) are noise-
INequivalent by design -- the counterexample tests in
``tests/test_loop_motif_canonical.py`` prove it numerically.

Levels for recipe chains
------------------------

* **Level 1 (syntax)**: rewrites that change only the representation:
  ``Identity`` removal, ``Compose`` flattening, canonical
  serialisation (``canonical_recipe``).  Two chains are L1-equivalent
  iff they flatten to the same stage tuple.
* **Level 3 (carrier relation)**: additionally folds every maximal
  run of scale stages (``div`` / ``mult``) into its reduced rational
  ratio, with ``mix`` / ``ddsdiv`` as barriers (they consume external
  ports; folding across them would change the loop's interface).
  L3-equivalent chains share the symbolic carrier equation AND
  ``N_eff`` -- but generally NOT the noise wiring.

Level 2 (port-graph isomorphism) applies to whole FlowGraphs:
``graph_signature`` is invariant under node-id renaming and node /
edge declaration order (Weisfeiler-Lehman refinement over typed,
port-labelled edges).
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from typing import Any

from rfnn.nodes.loop_motif import StageSpec, format_recipe, parse_recipe
from rfnn.nodes.loop_motif_ast import MotifExpr

#: Rewrite rules applied per level.  ``verified_level`` is the highest
#: hierarchy level at which the rule is a PROVEN equivalence; applying
#: it while claiming a higher level is forbidden.
REWRITE_RULES = {
    "drop_identity":  {"verified_level": 1,
                       "note": "Identity has gain 1 and injects nothing"},
    "flatten_compose": {"verified_level": 1,
                        "note": "associativity of sequential composition "
                                "is representation-only"},
    "fold_scale_run": {"verified_level": 3,
                       "note": "merging consecutive div/mult preserves the "
                               "carrier equation and N_eff but CHANGES the "
                               "noise wiring (each stage injects its own "
                               "floor with a different downstream gain); "
                               "never valid at level 5"},
}


def _stages_of(chain: MotifExpr | str | tuple) -> tuple[StageSpec, ...]:
    if isinstance(chain, str):
        return parse_recipe(chain)
    if isinstance(chain, MotifExpr):
        return chain.to_stages()
    return tuple(chain)


# ------------------------------------------------------------------ level 1


def canonical_stages_l1(chain: MotifExpr | str | tuple) -> tuple[StageSpec, ...]:
    """Level-1 canonical stage tuple (syntax only).

    ``MotifExpr.to_stages`` already flattens ``Compose`` and drops
    ``Identity`` (it exports no stages), so level 1 reduces to the
    flattened tuple itself.
    """
    return _stages_of(chain)


def canonical_recipe(chain: MotifExpr | str | tuple) -> str:
    """Level-1 canonical serialisation (the grammar's oldest spelling)."""
    return format_recipe(canonical_stages_l1(chain))


# ------------------------------------------------------------------ level 3


def canonical_stages_l3(chain: MotifExpr | str | tuple) -> tuple[StageSpec, ...]:
    """Level-3 canonical stage tuple (carrier relation + N_eff).

    Every maximal run of ``div`` / ``mult`` stages is folded into its
    reduced ratio ``p/q`` (constant folding + conditional
    commutation/association inside the run), rendered as
    ``[mult:q][div:p]`` in that fixed order; a net ratio of 1 removes
    the run.  ``mix`` and ``ddsdiv`` are barriers: they consume
    external ports, so no folding happens across them and they are
    never merged themselves.

    Runs containing a non-integral arg (illegal per the type system,
    but representable) are kept verbatim rather than folded wrongly.
    """
    stages = _stages_of(chain)
    out: list[StageSpec] = []
    run: list[StageSpec] = []

    def flush() -> None:
        if not run:
            return
        ratio = Fraction(1)
        for s in run:
            a = float(s.arg)
            if a != round(a):  # non-integral: bail out, keep verbatim
                out.extend(run)
                run.clear()
                return
            if s.kind == "div":
                ratio *= int(round(a))
            else:
                ratio /= int(round(a))
        p, q = ratio.numerator, ratio.denominator
        if q > 1:
            out.append(StageSpec("mult", float(q)))
        if p > 1:
            out.append(StageSpec("div", float(p)))
        run.clear()

    for s in stages:
        if s.kind in ("div", "mult"):
            run.append(s)
        else:
            flush()
            out.append(s)
    flush()
    return tuple(out)


def carrier_key(chain: MotifExpr | str | tuple) -> str:
    """Level-3 equivalence key: canonical L3 recipe (empty chain -> '')."""
    stages = canonical_stages_l3(chain)
    return format_recipe(stages) if stages else ""


def equivalence_level(a: MotifExpr | str, b: MotifExpr | str) -> int:
    """Highest VERIFIED equivalence level between two chains (0 = none).

    Returns 1 (same syntax after level-1 canonicalisation) or 3 (same
    carrier relation, N_eff and external-port interface).  Never
    returns more than 3: levels 4-6 (loop dynamics, noise, spurs) are
    NOT checked here, and level-3 equivalence explicitly does NOT
    imply electrical equivalence.
    """
    sa, sb = canonical_stages_l1(a), canonical_stages_l1(b)
    if sa == sb:
        return 1
    if canonical_stages_l3(sa) == canonical_stages_l3(sb):
        return 3
    return 0


def dedup_by_level(
    chains: list[MotifExpr | str], level: int,
) -> tuple[list[int], dict[int, int]]:
    """Deduplicate chains at a given equivalence level (1 or 3).

    Returns ``(representatives, dup_of)``: indices of the kept
    representatives (first occurrence wins) and a map from each
    duplicate index to its representative's index.
    """
    if level not in (1, 3):
        raise ValueError(
            f"dedup is only defined for verified levels 1 and 3, "
            f"got {level} (levels 4-6 are not implemented; see plan S6.4)"
        )
    key_fn = canonical_recipe if level == 1 else carrier_key
    seen: dict[str, int] = {}
    reps: list[int] = []
    dup_of: dict[int, int] = {}
    for i, c in enumerate(chains):
        k = key_fn(c)
        if k in seen:
            dup_of[i] = seen[k]
        else:
            seen[k] = i
            reps.append(i)
    return reps, dup_of


# ------------------------------------------------------------------ level 2


#: Params that define a node's *identity* for isomorphism purposes.
#: GUI metadata (underscore-prefixed) and learnable fine params are
#: excluded; recipe strings are canonicalised at level 1.
_L2_PARAM_KEYS = {
    "LoopMotif":            ("recipe",),
    "ClosedLoopPLL":        ("n_div",),
    "OffsetLoopPLL":        ("n_div",),
    "DDS":                  ("f_out_hz", "f_clk_hz"),
    "ReferenceOscillator":  ("f_carrier_hz",),
    "LeesonVCO":            ("f_carrier_hz",),
    "IntegerDivider":       ("n_div",),
    "FrequencyMultiplier":  ("multiplication_factor",),
    "RFFilter":             ("filter_type", "f_3db_hz"),
}


def _node_label(node: dict[str, Any]) -> str:
    ntype = str(node.get("type", ""))
    params = node.get("params") or {}
    keyvals: list[str] = []
    for k in _L2_PARAM_KEYS.get(ntype, ()):
        v = params.get(k)
        if k == "recipe" and isinstance(v, str):
            try:
                v = canonical_recipe(v)
            except ValueError:
                v = str(v)
        elif isinstance(v, (int, float)) and math.isfinite(float(v)):
            v = f"{float(v):.6g}"
        keyvals.append(f"{k}={v}")
    return ntype + "(" + ",".join(keyvals) + ")"


def graph_signature(graph_dict: dict[str, Any], n_rounds: int = 3) -> str:
    """Level-2 canonical signature of a FlowGraph.

    Invariant under node-id renaming and node/edge declaration order:
    starts from structural node labels (type + identity params) and
    runs ``n_rounds`` of Weisfeiler-Lehman refinement over the
    port-labelled edges, then hashes the sorted multiset of final
    labels plus the sorted edge list expressed in label space.

    Two graphs with different signatures are guaranteed
    non-isomorphic; equal signatures mean isomorphic for all practical
    graph sizes here (WL-1 distinguishes everything but pathological
    regular graphs).
    """
    nodes = graph_dict.get("nodes") or []
    edges = graph_dict.get("edges") or []
    label: dict[str, str] = {n["id"]: _node_label(n) for n in nodes}

    def digest(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    for _ in range(n_rounds):
        nxt: dict[str, str] = {}
        for nid in label:
            ins = sorted(
                f"<{e.get('src_port', '')}->{e.get('dst_port', '')}:"
                f"{label.get(e['src_id'], '?')}"
                for e in edges if e["dst_id"] == nid
            )
            outs = sorted(
                f">{e.get('src_port', '')}->{e.get('dst_port', '')}:"
                f"{label.get(e['dst_id'], '?')}"
                for e in edges if e["src_id"] == nid
            )
            nxt[nid] = digest(label[nid] + "|" + ";".join(ins + outs))
        label = nxt

    edge_tokens = sorted(
        f"{label[e['src_id']]}:{e.get('src_port', '')}->"
        f"{label[e['dst_id']]}:{e.get('dst_port', '')}"
        for e in edges
        if e["src_id"] in label and e["dst_id"] in label
    )
    payload = json.dumps(
        {"nodes": sorted(label.values()), "edges": edge_tokens},
        sort_keys=True,
    )
    return digest(payload)


def dedup_graphs(
    graphs: list[dict[str, Any]],
) -> tuple[list[int], dict[int, int]]:
    """Level-2 dedup of FlowGraph dicts by isomorphism signature."""
    seen: dict[str, int] = {}
    reps: list[int] = []
    dup_of: dict[int, int] = {}
    for i, g in enumerate(graphs):
        k = graph_signature(g)
        if k in seen:
            dup_of[i] = seen[k]
        else:
            seen[k] = i
            reps.append(i)
    return reps, dup_of
