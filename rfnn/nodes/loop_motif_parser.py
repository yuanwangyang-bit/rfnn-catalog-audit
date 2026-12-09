"""Recipe-string <-> AST bridge for LoopMotif feedback chains (TC2).

``parse_expr`` is the AST-level entry point.  It reuses the single
authoritative string parser (``rfnn.nodes.loop_motif.parse_recipe``,
grammar v1.1) so there is exactly one place that defines the concrete
syntax, then lifts the stage tuple into the typed AST.

Round-trip guarantees::

    parse_expr(r).to_recipe() == format_recipe(parse_recipe(r))

i.e. byte-stable for every legacy spelling (see the grammar spec,
docs/LOOP_MOTIF_GRAMMAR.md, section 1 rule 3).
"""

from __future__ import annotations

from rfnn.nodes.loop_motif import parse_recipe
from rfnn.nodes.loop_motif_ast import MotifExpr, from_stages
from rfnn.nodes.loop_motif_types import type_check


def parse_expr(recipe: str, *, check: bool = True) -> MotifExpr:
    """Parse a recipe string into a typed AST expression.

    Raises ``ValueError`` on syntax errors (from ``parse_recipe``) and,
    when ``check`` is true (default), on type errors -- with every
    readable reason joined into the message.
    """
    expr = from_stages(parse_recipe(recipe))
    if check:
        errors = type_check(expr)
        if errors:
            raise ValueError(
                f"recipe {recipe!r} is well-formed but ill-typed: "
                + "; ".join(errors)
            )
    return expr


def parse_loop_motif_node(params: dict, *, check: bool = True) -> MotifExpr:
    """Parse the recipe out of a serialized LoopMotif node's params."""
    return parse_expr(str(params.get("recipe", "div:96")), check=check)
