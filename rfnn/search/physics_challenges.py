"""TB1 physics certificate challenge set (research plan S5.1).

For every physical-constraint axis we freeze three FlowGraph (or
function-level) cases:

* ``violation``  -- clearly breaks the constraint, the certificate MUST
  fire;
* ``critical``   -- sits exactly at (or just inside) the threshold, the
  certificate MUST stay silent (boundary calibration);
* ``repaired``   -- the violating design after the canonical fix, the
  certificate MUST stay silent.

Axes and where they are checked (S5.1 checklist):

==================  ===========  ========================================
axis                level        checked by
==================  ===========  ========================================
dds_nyquist         certificate  graph_physics_certificates
dds_clock           certificate  graph_physics_certificates (pre-align)
f_pfd               certificate  graph_physics_certificates
filter_band         certificate  graph_physics_certificates
drive               certificate  graph_physics_certificates
spur_floor          function     spur_floor_penalty (filled post-eval)
datasheet_band      hard         rfnn.server.datasheet_check
carrier_closure     hard         scoring._topo_carriers + DesignSpec
phase_margin        function     rfnn.physics.stability.phase_margin_
                                 penalty (training-level only; no
                                 graph-level PM certificate exists)
==================  ===========  ========================================

Notes recorded per case where behaviour is subtle (e.g. the scoring
pipeline auto-repairs ``dds_clock`` via ``align_dds_clocks_inplace``,
so that axis is certified on the *pre-alignment* graph).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from rfnn.search.physics_consistency import (
    graph_physics_certificates,
    spur_floor_penalty,
)

XO_HZ = 100.0e6
TARGET_HZ = 2.4e9


# ------------------------------------------------------------ case model


@dataclass
class ChallengeCase:
    axis: str
    kind: str          # violation | critical | repaired
    case_id: str
    level: str         # certificate | hard | function
    expect: str        # fire | silent
    metric: str        # certificate key / named check
    graph: dict[str, Any] | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_config(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "kind": self.kind,
            "case_id": self.case_id,
            "level": self.level,
            "expect": self.expect,
            "metric": self.metric,
            "graph": self.graph,
            "inputs": self.inputs,
            "notes": self.notes,
        }


def _node(nid: str, ntype: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"id": nid, "type": ntype, "params": params,
            "position": [0.0, 0.0]}


def _edge(src: str, sp: str, dst: str, dp: str) -> dict[str, Any]:
    return {"src_id": src, "src_port": sp, "dst_id": dst, "dst_port": dp}


def _xo(f_hz: float = XO_HZ) -> dict[str, Any]:
    return _node("xo", "ReferenceOscillator", {"f_carrier_hz": f_hz})


# ------------------------------------------------------------ builders


def _dds_graph(f_clk_param: float, f_out: float) -> dict[str, Any]:
    return {
        "nodes": [
            _xo(),
            _node("dds", "DDS", {"f_clk_hz": f_clk_param,
                                 "f_out_hz": f_out}),
        ],
        "edges": [_edge("xo", "noise", "dds", "clock")],
    }


def _filter_graph(f_sig: float, f_3db: float) -> dict[str, Any]:
    return {
        "nodes": [
            _xo(f_sig),
            _node("flt", "RFFilter", {"f_3db_hz": f_3db,
                                      "filter_type": 0.0}),
        ],
        "edges": [_edge("xo", "noise", "flt", "in")],
    }


def _amp_graph(p_in: float, p1db: float,
               part_number: str | None = None,
               f_sig: float = XO_HZ) -> dict[str, Any]:
    params: dict[str, Any] = {
        "p_sig_in_dbm": p_in, "p1db_dbm": p1db, "gain_db": 10.0,
    }
    if part_number:
        params["_part_number"] = part_number
    return {
        "nodes": [
            _xo(f_sig),
            _node("amp", "RFAmplifier", params),
        ],
        "edges": [_edge("xo", "noise", "amp", "in")],
    }


def _loop_graph(f_pfd: float, n_div: int,
                vco_hz: float | None = None) -> dict[str, Any]:
    vco = float(vco_hz) if vco_hz is not None else f_pfd * n_div
    return {
        "nodes": [
            _xo(),
            _node("loop", "LoopMotif", {
                "recipe": f"div:{n_div}",
                "n_div": float(n_div),
                "f_pfd_hz": f_pfd,
                "vco_carrier_hz": vco,
            }),
        ],
        "edges": [_edge("xo", "noise", "loop", "in")],
    }


def _datasheet_amp_band() -> tuple[str, float, float] | None:
    """Pick a real amplifier part and return (part_number, f_min, f_max)."""
    try:
        from rfnn.components import load_library
        lib = load_library()
    except Exception:  # noqa: BLE001 - library optional in minimal envs
        return None
    for spec in lib:
        cat = str(getattr(spec, "category", "")).lower()
        f_min = float(getattr(spec, "f_min_hz", 0.0) or 0.0)
        f_max = float(getattr(spec, "f_max_hz", 0.0) or 0.0)
        if "amp" in cat and 0 < f_min < f_max:
            return str(spec.part_number), f_min, f_max
    return None


# ------------------------------------------------------------ challenge set


def build_challenge_set() -> list[ChallengeCase]:
    cases: list[ChallengeCase] = []

    def add(axis: str, kind: str, **kw: Any) -> None:
        cases.append(ChallengeCase(
            axis=axis, kind=kind, case_id=f"{axis}__{kind}", **kw,
        ))

    # --- DDS Nyquist (threshold: f_out > 0.95 * f_clk / 2 fires)
    nyq = 0.5 * XO_HZ
    add("dds_nyquist", "violation", level="certificate", expect="fire",
        metric="dds_nyquist", graph=_dds_graph(XO_HZ, 0.60 * XO_HZ),
        notes="f_out = 60 MHz > 0.95 x 50 MHz Nyquist of a 100 MHz clock")
    add("dds_nyquist", "critical", level="certificate", expect="silent",
        metric="dds_nyquist", graph=_dds_graph(XO_HZ, 0.95 * nyq),
        notes="f_out exactly at the 0.95 x Nyquist guard limit")
    add("dds_nyquist", "repaired", level="certificate", expect="silent",
        metric="dds_nyquist", graph=_dds_graph(XO_HZ, 0.40 * nyq),
        notes="repair: retune f_out to 20 MHz, comfortably below Nyquist")

    # --- DDS clock consistency (threshold: param/actual ratio > 1.5)
    add("dds_clock", "violation", level="certificate", expect="fire",
        metric="dds_clock", graph=_dds_graph(3.0 * XO_HZ, 0.30 * XO_HZ),
        notes="configured f_clk=300 MHz while the wired clock is 100 MHz; "
              "note evaluate_and_score would auto-repair this via "
              "align_dds_clocks_inplace, so the certificate is checked "
              "on the pre-alignment graph")
    add("dds_clock", "critical", level="certificate", expect="silent",
        metric="dds_clock", graph=_dds_graph(1.5 * XO_HZ, 0.30 * XO_HZ),
        notes="ratio exactly 1.5 = the guard limit (not above it)")
    add("dds_clock", "repaired", level="certificate", expect="silent",
        metric="dds_clock", graph=_dds_graph(XO_HZ, 0.30 * XO_HZ),
        notes="repair: set f_clk param to the actual wired 100 MHz clock")

    # --- PFD lower bound (threshold: 0 < f_pfd < 1 MHz fires)
    add("f_pfd", "violation", level="certificate", expect="fire",
        metric="f_pfd", graph=_loop_graph(1.0e4, 240, vco_hz=TARGET_HZ),
        notes="f_pfd = 10 kHz, far below the 1 MHz floor")
    add("f_pfd", "critical", level="certificate", expect="silent",
        metric="f_pfd", graph=_loop_graph(1.0e6, 2400, vco_hz=TARGET_HZ),
        notes="f_pfd exactly at the 1 MHz floor (not below it)")
    add("f_pfd", "repaired", level="certificate", expect="silent",
        metric="f_pfd", graph=_loop_graph(XO_HZ, 24, vco_hz=TARGET_HZ),
        notes="repair: run the PFD at the full 100 MHz reference")

    # --- filter bandwidth (LPF; threshold: max-ratio > 1.5 fires)
    add("filter_band", "violation", level="certificate", expect="fire",
        metric="filter_band", graph=_filter_graph(TARGET_HZ, 1.0e9),
        notes="2.4 GHz signal through a 1 GHz LPF (ratio 2.4)")
    add("filter_band", "critical", level="certificate", expect="silent",
        metric="filter_band", graph=_filter_graph(TARGET_HZ, 1.6e9),
        notes="ratio exactly 1.5 = the guard limit")
    add("filter_band", "repaired", level="certificate", expect="silent",
        metric="filter_band", graph=_filter_graph(TARGET_HZ, 2.4e9),
        notes="repair: move the LPF corner onto the carrier")

    # --- amplifier overdrive / P1dB (threshold: p_in > p1db - 3 fires)
    add("drive", "violation", level="certificate", expect="fire",
        metric="drive", graph=_amp_graph(10.0, 0.0),
        notes="+10 dBm into a 0 dBm-P1dB amplifier (13 dB overdrive)")
    add("drive", "critical", level="certificate", expect="silent",
        metric="drive", graph=_amp_graph(-3.0, 0.0),
        notes="input exactly at the P1dB - 3 dB backoff limit")
    add("drive", "repaired", level="certificate", expect="silent",
        metric="drive", graph=_amp_graph(-20.0, 0.0),
        notes="repair: pad the input down to 17 dB backoff")

    # --- spur pseudo-floor (function level; fires below -250 dBc)
    add("spur_floor", "violation", level="function", expect="fire",
        metric="spur_floor", inputs={"max_spur_dbc": -320.0},
        notes="a claimed -320 dBc worst spur is physically implausible")
    add("spur_floor", "critical", level="function", expect="silent",
        metric="spur_floor", inputs={"max_spur_dbc": -250.0},
        notes="exactly at the -250 dBc pseudo-floor")
    add("spur_floor", "repaired", level="function", expect="silent",
        metric="spur_floor", inputs={"max_spur_dbc": -80.0},
        notes="realistic spur level after adding a real spur source")

    # --- datasheet frequency band (hard; needs the component library)
    amp = _datasheet_amp_band()
    if amp is not None:
        pn, f_min, f_max = amp
        mid = math.sqrt(f_min * f_max)
        add("datasheet_band", "violation", level="hard", expect="fire",
            metric="datasheet_fail_count",
            graph=_amp_graph(-20.0, 20.0, part_number=pn,
                             f_sig=4.0 * f_max),
            inputs={"part_number": pn, "f_min_hz": f_min,
                    "f_max_hz": f_max},
            notes=f"drive {pn} at 4x its datasheet f_max")
        add("datasheet_band", "critical", level="hard", expect="silent",
            metric="datasheet_fail_count",
            graph=_amp_graph(-20.0, 20.0, part_number=pn, f_sig=f_max),
            inputs={"part_number": pn, "f_min_hz": f_min,
                    "f_max_hz": f_max},
            notes=f"drive {pn} exactly at its datasheet band edge")
        add("datasheet_band", "repaired", level="hard", expect="silent",
            metric="datasheet_fail_count",
            graph=_amp_graph(-20.0, 20.0, part_number=pn, f_sig=mid),
            inputs={"part_number": pn, "f_min_hz": f_min,
                    "f_max_hz": f_max},
            notes=f"repair: operate {pn} at mid-band")

    # --- PLL/LoopMotif carrier closure (hard; 5% spec tolerance)
    add("carrier_closure", "violation", level="hard", expect="fire",
        metric="carrier_out_of_tolerance",
        graph=_loop_graph(XO_HZ, 20),
        inputs={"target_hz": TARGET_HZ, "tolerance": 0.05},
        notes="div:20 loop closes at 2.0 GHz, 16.7% below the 2.4 GHz "
              "target (outside the 5% tolerance)")
    add("carrier_closure", "critical", level="hard", expect="silent",
        metric="carrier_out_of_tolerance",
        graph=_loop_graph(XO_HZ, 23),
        inputs={"target_hz": TARGET_HZ, "tolerance": 0.05},
        notes="div:23 closes at 2.3 GHz, 4.2% low -- inside but near "
              "the 5% tolerance edge")
    add("carrier_closure", "repaired", level="hard", expect="silent",
        metric="carrier_out_of_tolerance",
        graph=_loop_graph(XO_HZ, 24),
        inputs={"target_hz": TARGET_HZ, "tolerance": 0.05},
        notes="repair: div:24 closes exactly on the 2.4 GHz target")

    # --- phase margin / loop feasibility (function level, training-only;
    #     plan S5.1 marks this axis 'when realizable' -- no graph-level
    #     PM certificate exists in scoring, only the leaf physical_loss)
    add("phase_margin", "violation", level="function", expect="fire",
        metric="phase_margin_penalty", inputs={"pm_deg": 20.0},
        notes="20 deg margin, well below the 45 deg training target")
    add("phase_margin", "critical", level="function", expect="silent",
        metric="phase_margin_penalty", inputs={"pm_deg": 45.0},
        notes="exactly at the 45 deg target")
    add("phase_margin", "repaired", level="function", expect="silent",
        metric="phase_margin_penalty", inputs={"pm_deg": 70.0},
        notes="comfortable 70 deg margin")

    return cases


# ------------------------------------------------------------ runner


_EPS = 1.0e-12


def run_challenge_case(case: ChallengeCase) -> dict[str, Any]:
    """Evaluate one case; returns measured value + pass/fail."""
    value: float
    if case.level == "certificate":
        certs = graph_physics_certificates(case.graph)
        value = float(certs[case.metric])
    elif case.level == "function" and case.axis == "spur_floor":
        value = float(spur_floor_penalty(
            float(case.inputs["max_spur_dbc"]),
        ))
    elif case.level == "function" and case.axis == "phase_margin":
        import torch

        from rfnn.physics.stability import phase_margin_penalty
        pm_rad = math.radians(float(case.inputs["pm_deg"]))
        value = float(phase_margin_penalty(torch.tensor(pm_rad)))
    elif case.axis == "datasheet_band":
        from rfnn.server.datasheet_check import datasheet_check
        report = datasheet_check(case.graph)
        summary = report.get("summary") or report.get("counts") or {}
        value = float(summary.get("fail", 0))
    elif case.axis == "carrier_closure":
        from rfnn.search.scoring import _topo_carriers
        out_carrier, _primary, _clock = _topo_carriers(case.graph)
        sink = case.graph["nodes"][-1]["id"]
        f_actual = float(out_carrier.get(sink, 0.0) or 0.0)
        target = float(case.inputs["target_hz"])
        tol = float(case.inputs["tolerance"])
        in_tol = (
            f_actual > 0
            and (1.0 - tol) <= f_actual / target <= (1.0 + tol)
        )
        value = 0.0 if in_tol else 1.0
    else:  # pragma: no cover - defensive
        raise ValueError(f"unhandled case {case.case_id}")

    fired = value > _EPS
    ok = fired if case.expect == "fire" else not fired
    return {
        "case_id": case.case_id,
        "axis": case.axis,
        "kind": case.kind,
        "level": case.level,
        "metric": case.metric,
        "expect": case.expect,
        "value": value,
        "fired": fired,
        "ok": ok,
        "notes": case.notes,
    }


def run_challenge_set(
    cases: list[ChallengeCase] | None = None,
) -> list[dict[str, Any]]:
    if cases is None:
        cases = build_challenge_set()
    return [run_challenge_case(c) for c in cases]


__all__ = [
    "ChallengeCase",
    "build_challenge_set",
    "run_challenge_case",
    "run_challenge_set",
]
