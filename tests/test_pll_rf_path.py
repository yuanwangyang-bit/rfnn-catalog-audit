"""On-chip RFout path (doubler / channel divider) + PFDIN offset mix."""
from __future__ import annotations

import pytest

from rfnn.components import load_library
from rfnn.components.factory import (
    ComponentOutOfBandError,
    from_datasheet,
    resolve_pll_rf_path,
)
from rfnn.nodes.closed_loop_pll import ClosedLoopPLL
from rfnn.search.architecture_search import (
    _stage_hybrid_closed_loop_mixer_injected_graphs,
)
from rfnn.search.spec import DesignSpec
from rfnn.server.evaluate import evaluate_flow_graph


@pytest.fixture(scope="module")
def lib():
    return load_library()


def test_resolve_lmx2820_doubler_path(lib) -> None:
    spec = lib.get("pll_chip", "LMX2820")
    f_vco, m, d = resolve_pll_rf_path(spec, 15.0e9)
    assert m == 2 and d == 1
    assert f_vco == pytest.approx(7.5e9)


def test_resolve_lmx2820_fundamental(lib) -> None:
    spec = lib.get("pll_chip", "LMX2820")
    f_vco, m, d = resolve_pll_rf_path(spec, 10.0e9)
    assert m == 1 and d == 1
    assert f_vco == pytest.approx(10.0e9)


def test_resolve_lmx2594_2p4_uses_divide_by_4(lib) -> None:
    spec = lib.get("pll_chip", "LMX2594")
    f_vco, m, d = resolve_pll_rf_path(spec, 2.4e9)
    assert m == 1 and d == 4
    assert f_vco == pytest.approx(9.6e9)


def test_resolve_adf4382_2p4_uses_divide_by_8(lib) -> None:
    spec = lib.get("pll_chip", "ADF4382")
    f_vco, m, d = resolve_pll_rf_path(spec, 2.4e9)
    assert m == 1 and d == 8
    assert f_vco == pytest.approx(19.2e9)


def test_resolve_adf4351_channel_div(lib) -> None:
    spec = lib.get("pll_chip", "ADF4351")
    f_vco, m, d = resolve_pll_rf_path(spec, 100.0e6)
    assert m == 1 and d >= 22  # VCO ≥ 2.2 GHz
    assert 2.2e9 <= f_vco <= 4.4e9
    assert abs(f_vco / d - 100.0e6) < 1.0


def test_resolve_rejects_beyond_mult(lib) -> None:
    spec = lib.get("pll_chip", "LMX2820")
    with pytest.raises(ComponentOutOfBandError):
        resolve_pll_rf_path(spec, 30.0e9)  # > 2 × 11.3 GHz


def test_closedlooppll_applies_output_mult_to_carrier(lib) -> None:
    cn = from_datasheet(
        ("pll_chip", "LMX2820"), target_hz=15.0e9,
        library=lib, f_ref_hz=100.0e6,
    )
    assert isinstance(cn.node, ClosedLoopPLL)
    assert int(round(cn.node.output_mult)) == 2
    graph = {
        "version": "0.1",
        "meta": {
            "default_carrier_hz": 15e9,
            "output_node_id": "pll",
            "offsets": {"f_min": 1e3, "f_max": 1e6, "resolution": 64},
        },
        "nodes": [
            {"id": "xo", "type": "ReferenceOscillator",
             "params": {"f_carrier_hz": 100e6, "_carrier_hz": 100e6,
                        "floor_dbc_hz": -160.0, "flicker_dbc_hz": -140.0,
                        "f_corner_hz": 1e3}},
            {"id": "pll", "type": "ClosedLoopPLL",
             "params": cn.node.to_dict()["params"]},
        ],
        "edges": [
            {"src_id": "xo", "src_port": "noise",
             "dst_id": "pll", "dst_port": "ref_in"},
        ],
    }
    # Stamp part metadata so export params alone still evaluate.
    graph["nodes"][1]["params"]["_part_number"] = "LMX2820"
    m = evaluate_flow_graph(graph, resolution=64)["metrics"]
    assert float(m["f_carrier_hz"]) == pytest.approx(15.0e9, rel=1e-6)


def test_pfdin_offset_mix_is_emitted_for_15ghz() -> None:
    spec = DesignSpec(
        f_carrier_hz=15e9, f_xo_hz=100e6,
        jitter_seconds_target=1e-12,
        jitter_band_hz=(12e3, 20e6),
    )
    graphs = _stage_hybrid_closed_loop_mixer_injected_graphs(spec, k=40)
    pfdin = [
        (g, kn) for g, kn in graphs
        if kn.get("lo_kind") == "pfdin"
        or kn.get("heterodyne") == "closed_loop_mixer_pfdin"
    ]
    assert pfdin, "expected at least one LMX2820 PFDIN offset-mix candidate"
    g, kn = pfdin[0]
    assert kn.get("pfdin_part") == "LMX2820"
    assert int(kn.get("output_mult", 1)) == 2
    # Graph must carry the on-chip doubler after the offset loop.
    types = {n.type for n in g.nodes}
    assert "LoopMotif" in types
    assert "FrequencyMultiplier" in types
    # Evaluable end-to-end.
    m = evaluate_flow_graph(g.to_dict(), resolution=128)["metrics"]
    assert abs(float(m["f_carrier_hz"]) - 15e9) / 15e9 < 0.02
