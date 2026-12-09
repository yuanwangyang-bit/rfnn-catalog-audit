"""M14.2: from_datasheet factory tests.

Validates that the data-layer ComponentSpec records can be turned into
runtime RFNodes that:

* respect the published frequency envelope (out-of-band requests raise
  :class:`ComponentOutOfBandError`),
* expose the standard node interface (forward + .to_dict, integrated
  with the rest of the pipeline),
* preserve datasheet metadata (part_number / price / power) on the
  returned ConstrainedNode wrapper for downstream BOM scoring.
"""

from __future__ import annotations

import pytest
import torch

from rfnn.components import (
    ComponentOutOfBandError,
    ConstrainedNode,
    from_datasheet,
    load_library,
)
from rfnn.core.spectrum import SpectrumObject
from rfnn.nodes.amplifier import RFAmplifier
from rfnn.nodes.closed_loop_pll import ClosedLoopPLL
from rfnn.nodes.dds import DDS
from rfnn.nodes.mixer import Mixer
from rfnn.nodes.multiplier import FrequencyMultiplier
from rfnn.nodes.pfd_cp import PfdChargePump
from rfnn.nodes.rf_filter import RFFilter
from rfnn.nodes.vco import LeesonVCO


@pytest.fixture(scope="module")
def lib():
    return load_library()


# ------------------------------------------------------------- happy paths


def test_vco_in_band_builds_leesonvco(lib) -> None:
    cn = from_datasheet(("vco", "HMC1166"), target_hz=12.25e9, library=lib)
    assert isinstance(cn, ConstrainedNode)
    assert isinstance(cn.node, LeesonVCO)
    assert cn.part_number == "HMC1166"
    assert cn.price_usd == pytest.approx(85.0)
    assert cn.power_mw == pytest.approx(731.5, abs=1e-3)
    assert cn.fit_quality in ("approximate", "exact", "default")
    # The carrier in the node should match what we asked for.
    assert float(cn.node.f_carrier[0]) == pytest.approx(12.25e9)


def test_pll_chip_in_band_builds_closedlooppll(lib) -> None:
    cn = from_datasheet(("pll_chip", "LMX2820"), target_hz=15.0e9,
                        library=lib, f_ref_hz=200.0e6)
    assert isinstance(cn.node, ClosedLoopPLL)
    # RFout=15 GHz is above VCO max (11.3 GHz) → on-chip ×2;
    # VCO core locks near 7.5 GHz so N ≈ 7.5e9/200e6 = 37.5 → 37 or 38.
    assert int(round(cn.node.output_mult)) == 2
    n = int(cn.node.divider.N[0])
    assert n in (37, 38)
    f_vco = float(cn.node.get_param_value("vco_carrier_hz"))
    assert 5.65e9 <= f_vco <= 11.3e9
    assert cn.part_number == "LMX2820"


def test_pll_chip_doubler_path_exact_with_100mhz_ref(lib) -> None:
    """100 MHz ref × N=75 × 2 = 15 GHz exactly (canonical LMX2820 plan)."""
    cn = from_datasheet(("pll_chip", "LMX2820"), target_hz=15.0e9,
                        library=lib, f_ref_hz=100.0e6)
    assert int(round(cn.node.output_mult)) == 2
    assert int(cn.node.divider.N[0]) == 75
    f_out = (float(cn.node.divider.N[0]) * 100.0e6
             * float(cn.node.output_mult) / float(cn.node.channel_div))
    assert f_out == pytest.approx(15.0e9, rel=1e-9)


def test_dds_in_band_builds_dds(lib) -> None:
    cn = from_datasheet(("dds", "AD9914"), target_hz=400.0e6, library=lib)
    assert isinstance(cn.node, DDS)
    assert cn.part_number == "AD9914"


def test_mixer_in_band_builds_mixer(lib) -> None:
    cn = from_datasheet(("mixer", "LTC5552"), target_hz=15.0e9, library=lib)
    assert isinstance(cn.node, Mixer)
    assert cn.power_mw == pytest.approx(478.5, abs=1e-3)


def test_amplifier_in_band_interpolates_curve(lib) -> None:
    cn = from_datasheet(("amplifier", "HMC8410"), target_hz=3.0e9, library=lib)
    assert isinstance(cn.node, RFAmplifier)
    # 3 GHz datasheet point: gain=15.5, NF=1.6, IIP3=30, P1dB=18.5.
    assert float(cn.node.gain_db[0]) == pytest.approx(15.5, abs=0.1)
    assert float(cn.node.nf_db[0])   == pytest.approx(1.6,  abs=0.05)


def test_amplifier_interpolates_between_documented_points(lib) -> None:
    # Between 1 GHz (gain=16.0, NF=1.4) and 3 GHz (gain=15.5, NF=1.6):
    cn = from_datasheet(("amplifier", "HMC8410"), target_hz=2.0e9, library=lib)
    g = float(cn.node.gain_db[0])
    assert 15.5 < g < 16.0


def test_divider_in_band_builds_integer_divider(lib) -> None:
    cn = from_datasheet(
        ("divider", "HMC1032"), target_hz=14.0e9,
        library=lib, divide_ratio=2,
    )
    assert cn.node.get_param_value("n_div") == pytest.approx(2.0)
    assert cn.node.get_param_value("floor_dbc_hz") == pytest.approx(-150.0, abs=0.5)


def test_divider_out_of_band_raises(lib) -> None:
    with pytest.raises(ComponentOutOfBandError):
        from_datasheet(
            ("divider", "HMC1032"), target_hz=25.0e9,
            library=lib, divide_ratio=2,
        )


def test_external_vco_pll_uses_vco_envelope(lib) -> None:
    cn = from_datasheet(
        ("pll_chip", "ADF4106"), target_hz=3.0e9,
        library=lib, f_ref_hz=100.0e6,
    )
    assert cn.part_number == "ADF4106"
    assert isinstance(cn.node, ClosedLoopPLL)


def test_filter_lpf_builds_rffilter(lib) -> None:
    cn = from_datasheet(("filter", "LFCN-5000+"), target_hz=2.0e9, library=lib)
    assert isinstance(cn.node, RFFilter)
    assert cn.node.filter_type == 0          # LPF
    # f_3dB matches the passband upper edge.
    assert float(cn.node.f_3db_hz[0]) == pytest.approx(5.0e9, rel=0.01)


def test_multiplier_in_band_builds_frequency_multiplier(lib) -> None:
    # HMC576 x2: input 5-10 GHz; 15 GHz output => 7.5 GHz input OK.
    cn = from_datasheet(("multiplier", "HMC576"), target_hz=15.0e9, library=lib)
    assert isinstance(cn.node, FrequencyMultiplier)
    assert cn.node.multiplication_factor == 2
    assert float(cn.node.additive_floor_dbc_hz[0]) == pytest.approx(-158.0, abs=0.5)


def test_phase_detector_in_band_builds_pfd_cp(lib) -> None:
    cn = from_datasheet(("phase_detector", "HMC984"), target_hz=100.0e6, library=lib)
    assert isinstance(cn.node, PfdChargePump)
    assert float(cn.node.f_pfd[0]) == pytest.approx(100.0e6)
    assert float(cn.node.get_param_value("fom_pfd_dbc_hz")) == pytest.approx(-225.0, abs=0.5)


def test_multiplier_out_of_band_raises_on_input(lib) -> None:
    # 15 GHz output => 7.5 GHz input; HMC1114 input band starts at 18 GHz.
    with pytest.raises(ComponentOutOfBandError) as exc:
        from_datasheet(("multiplier", "HMC1114"), target_hz=15.0e9, library=lib)
    assert exc.value.port == "RF_IN"


def test_phase_detector_out_of_band_raises(lib) -> None:
    with pytest.raises(ComponentOutOfBandError):
        from_datasheet(("phase_detector", "HMC984"), target_hz=200.0e6, library=lib)


# ------------------------------------------------------------- out-of-band


def test_vco_out_of_band_raises(lib) -> None:
    # HMC1166 covers 11.5-13 GHz; 15 GHz is out of band.
    with pytest.raises(ComponentOutOfBandError) as exc:
        from_datasheet(("vco", "HMC1166"), target_hz=15.0e9, library=lib)
    assert exc.value.part_number == "HMC1166"
    assert exc.value.requested_hz == pytest.approx(15.0e9)


def test_dds_out_of_band_raises_above_practical_nyquist(lib) -> None:
    # AD9914 practical max ~1.4 GHz; 2 GHz is past Nyquist safety factor.
    with pytest.raises(ComponentOutOfBandError):
        from_datasheet(("dds", "AD9914"), target_hz=2.0e9, library=lib)


def test_mixer_out_of_band_raises(lib) -> None:
    # LTC5552 RF band is 3-20 GHz.
    with pytest.raises(ComponentOutOfBandError):
        from_datasheet(("mixer", "LTC5552"), target_hz=1.0e9, library=lib)


def test_amplifier_out_of_band_raises(lib) -> None:
    # HMC8410 covers 10 MHz - 10 GHz.
    with pytest.raises(ComponentOutOfBandError):
        from_datasheet(("amplifier", "HMC8410"), target_hz=15.0e9, library=lib)


# ------------------------------------------------------------- forward sanity


def test_built_vco_forward_runs(lib) -> None:
    """The built node must be a real torch.nn.Module that forward-passes."""
    cn = from_datasheet(("vco", "HMC1166"), target_hz=12.0e9, library=lib)
    spec_in = SpectrumObject.empty(batch=1, f_center=12.0e9, resolution=64)
    pn = cn.node(spec_in)
    assert torch.isfinite(pn.L_lin).all()
    # Should have *added* noise (output PSD strictly above input).
    assert pn.L_lin.sum() > spec_in.L_lin.sum()


def test_built_amp_forward_runs(lib) -> None:
    cn = from_datasheet(("amplifier", "HMC8410"), target_hz=2.0e9, library=lib)
    spec_in = SpectrumObject.empty(batch=1, f_center=2.0e9, resolution=64)
    out = cn.node(spec_in)
    assert torch.isfinite(out.L_lin).all()


def test_built_multiplier_forward_scales_carrier(lib) -> None:
    cn = from_datasheet(("multiplier", "HMC576"), target_hz=10.0e9, library=lib)
    spec_in = SpectrumObject.empty(batch=1, f_center=5.0e9, resolution=64)
    out = cn.node(spec_in)
    assert torch.isfinite(out.L_lin).all()
    assert float(out.f_center[0]) == pytest.approx(10.0e9)


def test_built_pfd_adds_noise(lib) -> None:
    cn = from_datasheet(("phase_detector", "HMC984"), target_hz=100.0e6, library=lib)
    spec_in = SpectrumObject.empty(batch=1, f_center=100.0e6, resolution=64)
    out = cn.node(spec_in)
    assert torch.isfinite(out.L_lin).all()
    assert out.L_lin.sum() > spec_in.L_lin.sum()


# ------------------------------------------------------------- ergonomics


def test_resolve_by_bare_part_number(lib) -> None:
    cn = from_datasheet("LMX2820", target_hz=10.0e9, library=lib)
    assert cn.category == "pll_chip"


def test_resolve_by_spec_object(lib) -> None:
    spec = lib.get("filter", "LFCN-5000+")
    cn = from_datasheet(spec, target_hz=1.0e9)
    assert cn.part_number == "LFCN-5000+"


def test_pll_picks_n_within_legal_range(lib) -> None:
    cn = from_datasheet(("pll_chip", "LMX2820"), target_hz=1.0e9,
                        library=lib, f_ref_hz=100.0e6)
    n = int(cn.node.divider.N[0])
    spec = lib.get("pll_chip", "LMX2820")
    assert spec.n_div_min <= n <= spec.n_div_max


def test_constrained_node_carries_provenance_metadata(lib) -> None:
    cn = from_datasheet(("vco", "HMC1166"), target_hz=12.0e9, library=lib)
    assert cn.spec.provenance.datasheet_url.startswith("http")
    assert cn.manufacturer == "Analog Devices"
