"""40 GHz needs a PLL at f/2. 10 GHz must stay a one-chip pool."""

from rfnn.components import load_library
from rfnn.search.real_cell_ops import build_real_op_pool, _pll_output_hz


def _pll_parts(pool, f_hz, tol=0.05):
    found = []
    for op in pool:
        f_out = _pll_output_hz(op)
        if f_out is None:
            continue
        if abs(f_out - f_hz) / f_hz <= tol:
            found.append(op.constrained.spec.part_number)
    return found


def test_10ghz_pool_has_no_intermediate_pll():
    lib = load_library()
    pool = build_real_op_pool(10.0e9, lib, pll_ref_hz=100e6)
    direct = _pll_parts(pool, 10.0e9)
    assert direct, "10 GHz should still admit an integrated PLL"
    for op in pool:
        f_out = _pll_output_hz(op)
        if f_out is None:
            continue
        assert abs(f_out - 10.0e9) / 10.0e9 <= 0.05


def test_40ghz_pool_is_pll_plus_doubler():
    lib = load_library()
    pool = build_real_op_pool(40.0e9, lib, pll_ref_hz=100e6)
    assert _pll_parts(pool, 40.0e9) == []
    drivers = _pll_parts(pool, 20.0e9)
    assert "LMX2595" in drivers or "LMX2820" in drivers or "ADF4371" in drivers
    mults = [
        op.constrained.spec.part_number
        for op in pool
        if getattr(op, "kind", "") == "real_mult"
    ]
    assert "HMC579" in mults
    assert "HMC1105" in mults
    for banned in (
        "HMC1093", "HMC1110", "HMC1114", "HMC466",
        "HMC583", "HMC584", "HMC916",
        "SIMU125", "SIMU125SP3B", "SIMU126SP3B",
    ):
        assert banned not in mults
