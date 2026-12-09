"""Macro-enumeration baseline behind the unified interface (TA2).

Fixed ``XO -> PLL macro -> amp`` grids (closed-loop integer-N and
offset/heterodyne LoopMotif variants) over an N ladder near
``f_target / f_xo``.  Logic lifted from
``scripts/benchmark_m14_macro_enum.py`` and re-scored through the
budget-metered :class:`HardEvaluator` so the dual-budget report is
directly comparable with the other methods.
"""

from __future__ import annotations

from typing import Any

from rfnn.io.flow_graph import FlowGraph
from rfnn.search.baselines.base import HardEvaluator, SearchMethod
from rfnn.search.spec import DesignSpec


def _xo_node(f_xo: float) -> dict[str, Any]:
    return {
        "id": "xo",
        "type": "ReferenceOscillator",
        "params": {
            "f_carrier_hz": float(f_xo),
            "_carrier_hz": float(f_xo),
            "floor_dbc_hz": -170.0,
            "flicker_dbc_hz": -130.0,
            "f_corner_hz": 100.0,
        },
        "position": [0.0, 0.0],
    }


def _amp_node(x: float) -> dict[str, Any]:
    return {
        "id": "amp_out",
        "type": "RFAmplifier",
        "params": {
            "gain_db": 10.0,
            "nf_db": 3.5,
            "iip3_dbm": 25.0,
            "p1db_dbm": 12.0,
            "p_sig_in_dbm": -10.0,
        },
        "position": [x, 0.0],
    }


def xo_pll_graph(
    *,
    f_xo: float,
    n_div: int,
    f_target: float,
    kind: str = "closed",
    f_lo: float | None = None,
) -> dict[str, Any]:
    """Closed-loop or offset-loop macro graph (same as the M14 script)."""
    if kind == "closed":
        pll = {
            "id": "pll",
            "type": "ClosedLoopPLL",
            "params": {
                "n_div": float(n_div),
                "vco_carrier_hz": float(f_xo * n_div),
                "_carrier_hz": float(f_xo * n_div),
            },
            "position": [2.0, 0.0],
        }
        return {
            "version": "0.1",
            "meta": {
                "source": "macro_enum_baseline",
                "template": "closed_loop_enum",
                "default_carrier_hz": float(f_xo * n_div),
                "output_node_id": "amp_out",
                "f_xo_hz": float(f_xo),
            },
            "nodes": [_xo_node(f_xo), pll, _amp_node(4.0)],
            "edges": [
                {"src_id": "xo", "src_port": "noise",
                 "dst_id": "pll", "dst_port": "ref_in"},
                {"src_id": "pll", "src_port": "out",
                 "dst_id": "amp_out", "dst_port": "rf_in"},
            ],
        }

    # Offset: LO at f_lo, IF via div so f_out ~= f_lo + N*f_xo
    f_lo = float(f_lo if f_lo is not None else f_target - n_div * f_xo)
    offset = {
        "id": "offset",
        "type": "LoopMotif",
        "params": {
            "recipe": f"mix:lo|div:{int(n_div)}",
            "feedback_recipe": f"mix:lo|div:{int(n_div)}",
            "vco_carrier_hz": float(f_target),
            "_carrier_hz": float(f_target),
            "f_pfd_hz": float(f_xo),
        },
        "position": [4.0, 0.0],
    }
    lo = {
        "id": "lo_pll",
        "type": "ClosedLoopPLL",
        "params": {
            "n_div": float(max(1, int(round(f_lo / f_xo)))),
            "vco_carrier_hz": float(f_lo),
            "_carrier_hz": float(f_lo),
        },
        "position": [2.0, -1.0],
    }
    return {
        "version": "0.1",
        "meta": {
            "source": "macro_enum_baseline",
            "template": "offset_loop_enum",
            "default_carrier_hz": float(f_target),
            "output_node_id": "amp_out",
            "f_xo_hz": float(f_xo),
            "f_lo_hz": float(f_lo),
        },
        "nodes": [_xo_node(f_xo), lo, offset, _amp_node(6.0)],
        "edges": [
            {"src_id": "xo", "src_port": "noise",
             "dst_id": "lo_pll", "dst_port": "ref_in"},
            {"src_id": "xo", "src_port": "noise",
             "dst_id": "offset", "dst_port": "ref_in"},
            {"src_id": "lo_pll", "src_port": "out",
             "dst_id": "offset", "dst_port": "aux_in_1"},
            {"src_id": "offset", "src_port": "out",
             "dst_id": "amp_out", "dst_port": "rf_in"},
        ],
    }


def n_ladder(f_target: float, f_xo: float) -> list[int]:
    n0 = max(1, int(round(f_target / f_xo)))
    cand = {n0, max(1, n0 - 1), n0 + 1, max(1, n0 - 2), n0 + 2}
    for n in (16, 24, 32, 64, 96, 128, 150, 192, 200, 256):
        if 0.5 * n0 <= n <= 2.0 * n0:
            cand.add(n)
    return sorted(cand)


class MacroEnum(SearchMethod):
    name = "macro_enum"

    def _search(
        self,
        spec: DesignSpec,
        evaluator: HardEvaluator,
        seed: int,
    ) -> dict[str, Any]:
        # Deterministic enumeration: seed only matters for tie-breaking
        # elsewhere; kept for interface parity.
        f_xo = float(spec.f_xo_hz or 100e6)
        f_tgt = float(spec.f_carrier_hz)
        ladder = n_ladder(f_tgt, f_xo)
        n_enumerated = 0
        for n in ladder:
            for kind in ("closed", "offset"):
                if evaluator.exhausted:
                    break
                n_enumerated += 1
                g = xo_pll_graph(
                    f_xo=f_xo, n_div=n, f_target=f_tgt, kind=kind,
                )
                evaluator.evaluate_graph(
                    FlowGraph.from_dict(g),
                    name=f"macro_enum:{kind}:N={n}",
                    family="macro_enum",
                    key_knobs={"macro": kind, "n_div": n},
                )
        return {
            "method_config": {
                "n_ladder": ladder,
                "kinds": ["closed", "offset"],
                "n_enumerated": n_enumerated,
                "exhaustive": not evaluator.exhausted,
            },
        }
