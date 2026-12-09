"""M14.2: real-component CellOp wrappers + pool builder tests.

Validates that:
* each ``RealXxxOp`` constructs without error and forward-passes,
* exported NodeInstance carries the audit-trail metadata
  (``_part_number`` / ``_price_usd`` / ``_power_mw``) the scorer needs,
* :func:`build_real_op_pool` filters parts by band and yields exactly
  the expected set for the bundled seed library.
"""

from __future__ import annotations

import pytest
import torch

from rfnn.components import load_library
from rfnn.core.spectrum import SpectrumObject
from rfnn.search.real_cell_ops import (
    RealAmpOp,
    RealDDSOp,
    RealDividerOp,
    RealFilterOp,
    RealMixerOp,
    RealMultiplierOp,
    RealPhaseDetectorOp,
    RealPllChipOp,
    build_real_op_pool,
    pll_n_divs_for_target,
)


@pytest.fixture(scope="module")
def lib():
    return load_library()


# ---------------------------------------------------- single-op forward + export


def test_real_amp_op_forward_and_export(lib) -> None:
    spec = lib.get("amplifier", "HMC8410")
    op = RealAmpOp(spec, target_hz=2.0e9)
    sin = SpectrumObject.empty(batch=1, f_center=2.0e9, resolution=64)
    out = op([sin])
    assert torch.isfinite(out.L_lin).all()

    node = op.export_node("amp1", (0.0, 0.0))
    assert node is not None
    assert node.type == "RFAmplifier"
    assert node.params["_part_number"] == "HMC8410"
    assert node.params["_price_usd"] == pytest.approx(12.0)


def test_real_filter_op_forward_and_export(lib) -> None:
    spec = lib.get("filter", "LFCN-5000+")
    op = RealFilterOp(spec, target_hz=2.0e9)
    sin = SpectrumObject.empty(batch=1, f_center=2.0e9, resolution=64)
    out = op([sin])
    assert torch.isfinite(out.L_lin).all()
    node = op.export_node("flt1", (0.0, 0.0))
    assert node is not None and node.params["_part_number"] == "LFCN-5000+"


def test_real_mixer_op_forward_and_export(lib) -> None:
    spec = lib.get("mixer", "LTC5552")
    op = RealMixerOp(spec, target_hz=15.0e9)
    lo = SpectrumObject.empty(batch=1, f_center=12.0e9, resolution=64)
    rf = SpectrumObject.empty(batch=1, f_center=15.0e9, resolution=64)
    out = op([lo, rf])
    assert torch.isfinite(out.L_lin).all()
    # Carrier transform: |12 - 15| = 3 GHz (which is in IF range).
    f_lo = torch.tensor([12.0e9])
    f_rf = torch.tensor([15.0e9])
    f_out = op.transform_carrier([f_lo, f_rf])
    assert float(f_out[0]) == pytest.approx(3.0e9)

    node = op.export_node("mxr1", (0.0, 0.0))
    assert node is not None and node.params["_part_number"] == "LTC5552"


def test_real_dds_op_forward_and_carrier(lib) -> None:
    spec = lib.get("dds", "AD9914")
    op = RealDDSOp(spec, target_hz=400.0e6)
    sin = SpectrumObject.empty(batch=1, f_center=3.5e9, resolution=64)
    out = op([sin])
    # DDS transforms its input clock to f_out = 400 MHz.
    f_clk = torch.tensor([3.5e9])
    f_out = op.transform_carrier([f_clk])
    assert float(f_out[0]) == pytest.approx(400.0e6)
    assert torch.isfinite(out.L_lin).all()


def test_real_pll_chip_op_carrier(lib) -> None:
    spec = lib.get("pll_chip", "LMX2820")
    # VCO core @ 7.5 GHz (N=75 × 100 MHz) + on-chip ×2 → 15 GHz RFout
    op = RealPllChipOp(spec, target_hz=15.0e9, f_ref_hz=100.0e6)
    assert op.N == 75
    assert op.output_mult == 2
    f_ref = torch.tensor([100.0e6])
    assert float(op.transform_carrier([f_ref])[0]) == pytest.approx(15.0e9)


def test_real_multiplier_op_forward_and_carrier(lib) -> None:
    spec = lib.get("multiplier", "HMC576")
    op = RealMultiplierOp(spec, target_hz=15.0e9)
    sin = SpectrumObject.empty(batch=1, f_center=7.5e9, resolution=64)
    out = op([sin])
    assert torch.isfinite(out.L_lin).all()
    f_in = torch.tensor([7.5e9])
    assert float(op.transform_carrier([f_in])[0]) == pytest.approx(15.0e9)
    node = op.export_node("mult1", (0.0, 0.0))
    assert node is not None
    assert node.params["_part_number"] == "HMC576"


def test_real_phase_detector_op_forward_and_export(lib) -> None:
    spec = lib.get("phase_detector", "HMC984")
    op = RealPhaseDetectorOp(spec, target_hz=100.0e6)
    sin = SpectrumObject.empty(batch=1, f_center=100.0e6, resolution=64)
    out = op([sin])
    assert torch.isfinite(out.L_lin).all()
    f_in = torch.tensor([100.0e6])
    assert float(op.transform_carrier([f_in])[0]) == pytest.approx(100.0e6)
    node = op.export_node("pfd1", (0.0, 0.0))
    assert node is not None and node.params["_part_number"] == "HMC984"


def test_real_divider_op_forward_and_carrier(lib) -> None:
    spec = lib.get("divider", "HMC1032")
    op = RealDividerOp(spec, target_hz=7.5e9, divide_ratio=2)
    sin = SpectrumObject.empty(batch=1, f_center=15.0e9, resolution=64)
    out = op([sin])
    assert torch.isfinite(out.L_lin).all()
    assert float(out.f_center[0]) == pytest.approx(7.5e9)
    f_in = torch.tensor([15.0e9])
    assert float(op.transform_carrier([f_in])[0]) == pytest.approx(7.5e9)
    node = op.export_node("div1", (0.0, 0.0))
    assert node is not None and node.params["_part_number"] == "HMC1032"


# ---------------------------------------------------- pool builder


def test_real_pool_excludes_oob_parts(lib) -> None:
    pool = build_real_op_pool(target_hz=15.0e9, library=lib)
    kinds = [type(op).__name__ for op in pool]
    parts = [getattr(op, "constrained").part_number for op in pool]
    # 15 GHz target -> HMC8410 (10MHz-10GHz) is OOB, AD9914 (DDS, 1.4GHz)
    # is OOB, LFCN-5000+ (LPF 5 GHz) is OOB.
    assert "HMC8410"  not in parts
    assert "AD9914"   not in parts
    assert "LFCN-5000+" not in parts
    # 15 GHz target -> LMX2820 (45M-22.6G) and LTC5552 (3-20G) cover it.
    assert "LMX2820" in parts
    assert "LTC5552" in parts
    assert "RealMixerOp" in kinds
    # HMC576 x2: 7.5 GHz input in 5-10 GHz band.
    assert "HMC576" in parts
    assert "RealMultiplierOp" in kinds
    # HMC984 PFD covers default 200 MHz ref.
    assert "HMC440" in parts
    assert "RealPhaseDetectorOp" in kinds
    # HMC1114 needs >=18 GHz input for x2 -> excluded at 15 GHz out.
    assert "HMC1114" not in parts


def test_real_pool_includes_divider_at_7p5ghz(lib) -> None:
    pool = build_real_op_pool(target_hz=7.5e9, library=lib)
    parts = [getattr(op, "constrained").part_number for op in pool
             if isinstance(op, RealDividerOp)]
    # HMC1032 /2: 15 GHz in -> 7.5 GHz out (within 22 GHz f_in_max).
    assert "HMC1032" in parts


def test_real_pool_drops_mislabeled_non_oscillators(lib) -> None:
    """HMC985 is an attenuator, HMC986 a switch, HMC987 a fanout
    buffer, and LMX1204/1205/1214 are clock buffers. None of them may
    enter a synthesizer pool, and a PFD+divider with no VCO must not
    be offered as one chip."""
    pool = build_real_op_pool(
        target_hz=2.4e9, library=lib,
        pll_ref_hz=100.0e6,
        pll_n_divs=pll_n_divs_for_target(2.4e9, 100.0e6),
    )
    names = {type(op).__name__ for op in pool}
    parts = {getattr(op, "constrained").part_number for op in pool}
    assert "RealWidebandSynthOp" not in names
    for banned in (
        "HMC985", "HMC986", "HMC987", "LMX1204", "LMX1205", "LMX1214",
        "GC100RC", "LMX8410L",
    ):
        assert banned not in parts
    plls = [op for op in pool if type(op).__name__ == "RealPllChipOp"]
    assert plls
    assert all(op.constrained.spec.has_internal_vco for op in plls)


def test_real_pool_pll_only_keeps_in_tolerance_n(lib) -> None:
    pool = build_real_op_pool(target_hz=15.0e9, library=lib)
    plls = [op for op in pool if type(op).__name__ == "RealPllChipOp"]
    assert plls, "expected at least one LMX2820 RealPllChipOp at 15 GHz"
    # All emitted PLLs must hit within 5 % tolerance of 15 GHz.
    # RFout = N · f_ref · M / D (M = on-chip doubler when above VCO max).
    for p in plls:
        f_out = p.N * p.f_ref_hz * p.output_mult / p.channel_div
        assert abs(f_out - 15.0e9) / 15.0e9 < 0.05


def test_real_pool_at_2ghz_picks_low_band_parts(lib) -> None:
    pool = build_real_op_pool(target_hz=2.0e9, library=lib)
    parts = [getattr(op, "constrained").part_number for op in pool]
    assert "HMC8410"  in parts                       # amp covers 2 GHz
    assert "LFCN-5000+" in parts                       # LPF 5 GHz covers 2 GHz
    # LTC5552 RF starts at 3 GHz -> excluded.
    assert "LTC5552" not in parts
