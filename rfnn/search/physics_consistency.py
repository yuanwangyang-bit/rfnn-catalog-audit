"""Physics-consistency certificates shared by training and scoring.

M14 (FRDS-PC): keep the same hinge definitions for graph-level scoring
and document the leaf-level training path (RFNode.physical_loss /
mu_violation / DesignSpec.lambda_phys).
"""
from __future__ import annotations

import math
import re
from typing import Any

_SPUR_FLOOR_DBC = -250.0
_FPFD_MIN_HZ = 1.0e6


def resolve_lambda_phys(spec: Any, *, default: float = 0.5) -> float:
    if spec is None:
        return float(default)
    val = getattr(spec, "lambda_phys", None)
    if val is None:
        return float(default)
    return max(0.0, float(val))


def resolve_mu_datasheet(spec: Any, *, default: float = 1.0) -> float:
    if spec is None:
        return float(default)
    weights = getattr(spec, "weights", None) or {}
    if "datasheet" in weights:
        return max(0.0, float(weights["datasheet"]))
    val = getattr(spec, "mu_datasheet", None)
    if val is None:
        return float(default)
    return max(0.0, float(val))


def _parse_div_n(recipe: str) -> int | None:
    if not recipe:
        return None
    m = re.search(r"(?:^|\|)div:(\d+)\b", str(recipe))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def graph_physics_certificates(
    graph_dict: dict[str, Any],
    *,
    topo_carriers_fn=None,
) -> dict[str, float]:
    if topo_carriers_fn is None:
        from rfnn.search.scoring import _topo_carriers as topo_carriers_fn

    out_carrier, _primary, clock_in = topo_carriers_fn(graph_dict)
    nodes_list = graph_dict.get("nodes") or []
    edges_list = graph_dict.get("edges") or []
    in_edges: dict[str, list[dict[str, Any]]] = {n["id"]: [] for n in nodes_list}
    for e in edges_list:
        if e["dst_id"] in in_edges:
            in_edges[e["dst_id"]].append(e)

    filter_pen = 0.0
    clock_pen = 0.0
    redund_pen = 0.0
    nyq_pen = 0.0
    fpfd_pen = 0.0
    drive_pen = 0.0

    for node in nodes_list:
        ntype = node.get("type", "")
        params = node.get("params") or {}
        nid = node["id"]
        primary_in_val: float | None = None
        for e in in_edges[nid]:
            src = out_carrier.get(e["src_id"])
            if src is None or src <= 0:
                continue
            if ntype == "DDS" and e.get("dst_port") == "clock":
                continue
            if primary_in_val is None:
                primary_in_val = src

        if ntype == "RFFilter":
            is_bpf = float(params.get("filter_type", 0.0)) >= 0.5
            f3 = float(params.get("f_3db_hz", 0.0))
            if not is_bpf and f3 > 0 and primary_in_val and primary_in_val > 0:
                ratio = max(primary_in_val / f3, f3 / primary_in_val)
                if ratio > 1.5:
                    filter_pen += min(math.log10(ratio), 1.5)

        if ntype == "DDS":
            f_clk = float(params.get("f_clk_hz", 0.0))
            f_out = float(params.get("f_out_hz", 0.0))
            clk_actual = clock_in.get(nid)
            if clk_actual and clk_actual > 0 and f_clk > 0:
                ratio = max(clk_actual / f_clk, f_clk / clk_actual)
                if ratio > 1.5:
                    clock_pen += min(math.log10(ratio), 1.5)
            if clk_actual and clk_actual > 0 and f_out > 0:
                if abs(f_out - clk_actual) / clk_actual < 0.05:
                    redund_pen += 0.5
            if f_clk > 0 and f_out > 0:
                nyq = 0.5 * f_clk
                if f_out > 0.95 * nyq:
                    nyq_pen += min(math.log10(max(f_out / nyq, 1.0001)), 1.5)

        if ntype in ("LoopMotif", "ClosedLoopPLL", "OffsetLoopPLL"):
            f_pfd = float(params.get("f_pfd_hz", 0.0) or 0.0)
            if f_pfd <= 0:
                recipe = str(
                    params.get("feedback_recipe")
                    or params.get("recipe")
                    or ""
                )
                n_div = _parse_div_n(recipe)
                if n_div is None:
                    n_div = int(float(params.get("n_div", 0.0) or 0.0))
                f_vco = float(
                    params.get("vco_carrier_hz")
                    or params.get("carrier_hz")
                    or out_carrier.get(nid)
                    or 0.0
                )
                if n_div > 0 and f_vco > 0:
                    f_pfd = f_vco / float(n_div)
            if 0 < f_pfd < _FPFD_MIN_HZ:
                ratio = _FPFD_MIN_HZ / f_pfd
                fpfd_pen += min(math.log10(ratio), 1.5)

        if ntype == "RFAmplifier":
            p_in = float(params.get("p_sig_in_dbm", -100.0))
            p1db = float(params.get("p1db_dbm", 100.0))
            margin = p1db - 3.0
            if p_in > margin:
                excess = p_in - margin
                drive_pen += min((excess ** 2) / 100.0, 1.5)

    return {
        "filter_band": filter_pen,
        "dds_clock": clock_pen,
        "dds_redundant": redund_pen,
        "dds_nyquist": nyq_pen,
        "f_pfd": fpfd_pen,
        "drive": drive_pen,
        "spur_floor": 0.0,
    }


def named_graph_constraints(
    graph_dict: dict[str, Any],
    *,
    max_spur_dbc: float = math.nan,
    datasheet_fails: int = 0,
    topo_carriers_fn=None,
) -> dict[str, float]:
    """TB2 (plan S5.2): full named constraint vector for one graph.

    Combines the topology certificates with the evaluation-dependent
    axes (``spur_floor`` needs the evaluated worst spur, ``datasheet``
    needs the compliance audit) under the canonical constraint names
    used by :mod:`rfnn.search.constraint_vector`.
    """
    certs = graph_physics_certificates(
        graph_dict, topo_carriers_fn=topo_carriers_fn,
    )
    return {
        "filter_band": certs["filter_band"],
        "dds_clock": certs["dds_clock"],
        "dds_redundant": certs["dds_redundant"],
        "dds_nyquist": certs["dds_nyquist"],
        "f_pfd": certs["f_pfd"],
        "drive": certs["drive"],
        "spur_floor": spur_floor_penalty(float(max_spur_dbc)),
        "datasheet": float(int(datasheet_fails)),
    }


def spur_floor_penalty(max_spur_dbc: float) -> float:
    if not math.isfinite(max_spur_dbc):
        return 0.0
    if max_spur_dbc >= _SPUR_FLOOR_DBC:
        return 0.0
    return min((_SPUR_FLOOR_DBC - max_spur_dbc) / 50.0, 1.5)


def physics_weight_scale(spec: Any) -> float:
    return 1.0 if resolve_lambda_phys(spec, default=0.5) > 0 else 0.0