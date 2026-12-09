"""Compact parametric PLL phase-noise model used by the measurement back end.

Single-sideband phase noise at the synthesizer output, linear 1/Hz:

    L(f) = |H(f)|^2   * [ L_ib * (1 + f_flk / f) + L_c3 * (1 kHz / f)^3 ]
         + |1-H(f)|^2 * L_vco * (1 MHz / f)^2
         + L_floor

* ``L_ib``   in-band white plateau (PFD/CP FOM referred to the output)
* ``f_flk``  in-band 1/f corner (PFD flicker + reference flicker)
* ``L_c3``   close-in 1/f^3 reference contribution, specified at 1 kHz
* ``L_vco``  free-running VCO 1/f^2 level, specified at 1 MHz
* ``H``      type-II loop; 2nd order by default, optional extra pole

This is the same source/shaping structure as
:func:`rfnn.physics.noise_combine.combine_pll_noise`, collapsed to a handful
of parameters so that it can be fitted to measured cross-spectra.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


def db_to_lin(x_db):
    return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)


def lin_to_db(x):
    return 10.0 * np.log10(np.asarray(x, dtype=float))


@dataclass(frozen=True)
class PLLNoiseParams:
    L_ib_dbc: float
    f_flk_hz: float
    L_c3_dbc_1k: float
    L_vco_dbc_1m: float
    f_n_hz: float
    zeta: float
    L_floor_dbc: float = -300.0
    f_pole_hz: float | None = None

    def shifted(self, d_db: float) -> PLLNoiseParams:
        """Raise the reference-side (in-band) noise by ``d_db``."""
        return replace(
            self,
            L_ib_dbc=self.L_ib_dbc + d_db,
            L_c3_dbc_1k=self.L_c3_dbc_1k + d_db,
        )


def loop_mag2(
    f: np.ndarray, f_n_hz: float, zeta: float, f_pole_hz: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(|H|^2, |1-H|^2)`` of a type-II charge-pump loop."""
    s = 2j * math.pi * np.asarray(f, dtype=float)
    wn = 2.0 * math.pi * f_n_hz
    G = wn**2 * (1.0 + 2.0 * zeta * s / wn) / s**2
    if f_pole_hz is not None:
        G = G / (1.0 + s / (2.0 * math.pi * f_pole_hz))
    H = G / (1.0 + G)
    E = 1.0 / (1.0 + G)
    return np.abs(H) ** 2, np.abs(E) ** 2


def pll_L_lin(f: np.ndarray, p: PLLNoiseParams) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    h2, e2 = loop_mag2(f, p.f_n_hz, p.zeta, p.f_pole_hz)
    in_band = db_to_lin(p.L_ib_dbc) * (1.0 + p.f_flk_hz / f) + db_to_lin(p.L_c3_dbc_1k) * (
        1e3 / f
    ) ** 3
    vco = db_to_lin(p.L_vco_dbc_1m) * (1e6 / f) ** 2
    return h2 * in_band + e2 * vco + db_to_lin(p.L_floor_dbc)


def channel_noise_lin(f: np.ndarray, N_w_dbc: float, f_corner_hz: float) -> np.ndarray:
    """Per-channel measurement noise (mixer + IF amp + ADC): white + 1/f."""
    f = np.asarray(f, dtype=float)
    return db_to_lin(N_w_dbc) * (1.0 + f_corner_hz / f)


# 6 GHz operating points.  ``dut_target_6g`` is a synthesizer that sits at
# about -120 dBc/Hz @ 1 kHz; the reference presets bracket the two options
# discussed in docs/low_cost_phase_noise/01_SYSTEM_ARCHITECTURE.md section 3.
PRESETS: dict[str, PLLNoiseParams] = {
    "dut_target_6g": PLLNoiseParams(
        L_ib_dbc=-121.0, f_flk_hz=300.0, L_c3_dbc_1k=-140.0,
        L_vco_dbc_1m=-142.0, f_n_hz=150e3, zeta=0.8, L_floor_dbc=-158.0,
    ),
    "ref_adf4382_ocxo_a": PLLNoiseParams(
        L_ib_dbc=-122.0, f_flk_hz=1500.0, L_c3_dbc_1k=-122.0,
        L_vco_dbc_1m=-138.0, f_n_hz=100e3, zeta=0.7,
    ),
    "ref_adf4382_ocxo_b": PLLNoiseParams(
        L_ib_dbc=-121.0, f_flk_hz=1200.0, L_c3_dbc_1k=-124.0,
        L_vco_dbc_1m=-139.0, f_n_hz=120e3, zeta=0.75,
    ),
    "ref_lmx2820_xo": PLLNoiseParams(
        L_ib_dbc=-108.0, f_flk_hz=2000.0, L_c3_dbc_1k=-108.0,
        L_vco_dbc_1m=-135.0, f_n_hz=80e3, zeta=0.7,
    ),
}

CHANNEL_NOISE_DEFAULT = {"N_w_dbc": -153.0, "f_corner_hz": 3000.0}
