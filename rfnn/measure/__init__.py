"""Phase-noise measurement back end (low-cost dual-reference cross-spectrum).

See ``docs/low_cost_phase_noise/`` for the measurement scheme.  This package
is deliberately numpy/scipy-based so it can run on a lab PC next to the
digitizer; only :mod:`rfnn.measure.joint_ml` depends on torch.
"""

from rfnn.measure.cross_spectrum import CrossSpectrumAccumulator, log_band_average
from rfnn.measure.phase_extract import extract_phase, iq_downconvert, synth_phase
from rfnn.measure.pll_pn_model import PRESETS, PLLNoiseParams, pll_L_lin

__all__ = [
    "PRESETS",
    "CrossSpectrumAccumulator",
    "PLLNoiseParams",
    "extract_phase",
    "iq_downconvert",
    "log_band_average",
    "pll_L_lin",
    "synth_phase",
]
