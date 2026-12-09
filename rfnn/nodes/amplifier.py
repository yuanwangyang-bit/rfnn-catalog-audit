"""RF amplifier (noise figure + gain + IIP3 + soft P1dB compression).

In a phase-noise / spur graph an amplifier mostly acts as a **noise floor
adder**: an amp with noise figure ``NF`` driven by a signal at ``P_sig``
contributes a one-sided phase-noise floor of

    L_amp(f) = 10 log10(kT / P_sig) + NF              [dBc/Hz]

(``-174 + NF - P_sig_dBm`` in convenient log units). On top of that,
its third-order intercept ``IIP3`` sets the level at which two input
tones generate IM3 spurs at ``2 f1 - f2`` and ``2 f2 - f1`` with
power ``3 * P_in - 2 * IIP3``. We expose the IM3 generator as the
:meth:`im3_spurs` method so the GUI / composer can wire it into a
two-tone test.

The model is intentionally a "small-signal tone" picture — it is
exact for PN-floor calculations and to first order for IM3 levels.
Compression / saturation enters only as a soft penalty in
:meth:`physical_loss` (signal level approaching ``P1dB`` is penalised
to keep the optimiser away from the non-linear regime).
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn

from rfnn.components.curve_interp import nf_db_from_gain_curve
from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject
from rfnn.utils.units import db_to_linear

# Thermal noise reference: kT at 290 K = -174 dBm/Hz = 4e-21 W/Hz.
_KT_DBM_PER_HZ = -174.0


class RFAmplifier(RFNode):
    """Linear RF amplifier with NF / Gain / IIP3 / P1dB.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs.
    gain_db, nf_db, iip3_dbm, p1db_dbm:
        Standard small-signal RF specs. Soft-bounded so the optimiser
        cannot wander into unphysical regions
        (``0 <= NF <= 30``, ``-30 <= P1dB <= 30`` dBm, etc.).
    p_sig_in_dbm:
        Input signal power. Stored as a state variable so the chain
        composer can update it as the graph propagates downstream.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="RFAmplifier",
        category="amplifier",
        description=(
            "Linear RF amplifier with thermal noise floor (NF) and IIP3-driven "
            "intermodulation; soft P1dB compression penalty in physical_loss."
        ),
        ports=[
            PortSpec("rf_in",  "spectrum", "in",  "Input spectrum"),
            PortSpec("rf_out", "spectrum", "out", "Output spectrum (PN floor added)"),
            PortSpec("im3",    "spurs",    "out", "Two-tone IM3 spur generator"),
        ],
        params=[
            ParamSpec("gain_db",      "dB",  -10.0,  60.0, 20.0,
                      description="Small-signal voltage gain"),
            ParamSpec("nf_db",        "dB",    0.1,  30.0,  3.0,
                      description="Noise figure"),
            ParamSpec("iip3_dbm",     "dBm", -10.0,  50.0, 25.0,
                      description="Input third-order intercept"),
            ParamSpec("p1db_dbm",     "dBm", -20.0,  30.0, 10.0,
                      description="Input 1 dB compression point"),
            ParamSpec("p_sig_in_dbm", "dBm", -80.0,  20.0, -10.0,
                      description="Input signal level (set by chain composer)"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        gain_db: float = 20.0,
        nf_db: float = 3.0,
        iip3_dbm: float = 25.0,
        p1db_dbm: float = 10.0,
        p_sig_in_dbm: float = -10.0,
        curve_f_hz: list[float] | None = None,
        curve_gain_db: list[float] | None = None,
        curve_nf_db: list[float] | None = None,
        curve_iip3_dbm: list[float] | None = None,
        curve_p1db_dbm: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.raw_gain    = nn.Parameter(self._init_lin(batch, gain_db,      -10.0, 60.0))
        self.raw_nf      = nn.Parameter(self._init_lin(batch, nf_db,         0.1, 30.0))
        self.raw_iip3    = nn.Parameter(self._init_lin(batch, iip3_dbm,    -10.0, 50.0))
        self.raw_p1db    = nn.Parameter(self._init_lin(batch, p1db_dbm,    -20.0, 30.0))
        self.raw_psig_in = nn.Parameter(self._init_lin(batch, p_sig_in_dbm, -80.0, 20.0))

        dtype = torch.get_default_dtype()
        if curve_f_hz and curve_nf_db and len(curve_f_hz) >= 2:
            self.register_buffer("curve_f_hz", torch.tensor(curve_f_hz, dtype=dtype))
            self.register_buffer(
                "curve_gain_db",
                torch.tensor(curve_gain_db or [], dtype=dtype),
            )
            self.register_buffer("curve_nf_db", torch.tensor(curve_nf_db, dtype=dtype))
            self.register_buffer(
                "curve_iip3_dbm",
                torch.tensor(curve_iip3_dbm or [], dtype=dtype),
            )
            self.register_buffer(
                "curve_p1db_dbm",
                torch.tensor(curve_p1db_dbm or [], dtype=dtype),
            )
        else:
            self.register_buffer("curve_f_hz", torch.empty(0, dtype=dtype))
            self.register_buffer("curve_gain_db", torch.empty(0, dtype=dtype))
            self.register_buffer("curve_nf_db", torch.empty(0, dtype=dtype))
            self.register_buffer("curve_iip3_dbm", torch.empty(0, dtype=dtype))
            self.register_buffer("curve_p1db_dbm", torch.empty(0, dtype=dtype))

    @staticmethod
    def _init_lin(batch: int, value: float, lo: float, hi: float) -> torch.Tensor:
        frac = max(min((value - lo) / (hi - lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    # ------------------------------------------------------------ properties

    @property
    def gain_db(self)      -> torch.Tensor: return self.soft_bound(self.raw_gain,    -10.0, 60.0)
    @property
    def nf_db(self)        -> torch.Tensor: return self.soft_bound(self.raw_nf,        0.1, 30.0)
    @property
    def iip3_dbm(self)     -> torch.Tensor: return self.soft_bound(self.raw_iip3,    -10.0, 50.0)
    @property
    def p1db_dbm(self)     -> torch.Tensor: return self.soft_bound(self.raw_p1db,    -20.0, 30.0)
    @property
    def p_sig_in_dbm(self) -> torch.Tensor: return self.soft_bound(self.raw_psig_in, -80.0, 20.0)

    @property
    def p_sig_out_dbm(self) -> torch.Tensor:
        return self.p_sig_in_dbm + self.gain_db

    def _has_gain_curve(self) -> bool:
        return self.curve_f_hz.numel() >= 2

    def _nf_at(self, f_hz: torch.Tensor | None = None) -> torch.Tensor:
        if self._has_gain_curve() and f_hz is not None:
            return nf_db_from_gain_curve(f_hz, self.curve_f_hz, self.curve_nf_db)
        return self.nf_db

    def _gain_at(self, f_hz: torch.Tensor | None = None) -> torch.Tensor:
        if self._has_gain_curve() and f_hz is not None and self.curve_gain_db.numel() >= 2:
            return nf_db_from_gain_curve(f_hz, self.curve_f_hz, self.curve_gain_db)
        return self.gain_db

    # ------------------------------------------------------------ physics

    def noise_floor_lin(self, f_hz: torch.Tensor | None = None) -> torch.Tensor:
        """One-sided PN floor ``[B]`` linear 1/Hz contributed by the amp.

        ``L_amp = kT * NF / P_sig`` in linear, equivalently
        ``L_amp_dbc = -174 + NF - P_sig_dBm``.
        """
        nf = self._nf_at(f_hz)
        floor_dbc = _KT_DBM_PER_HZ + nf - self.p_sig_in_dbm     # [B]
        return torch.pow(torch.tensor(10.0, device=floor_dbc.device,
                                      dtype=floor_dbc.dtype), floor_dbc / 10.0)

    def noise_psd_lin(
        self, offsets: torch.Tensor, f_hz: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Constant-vs-offset noise floor as ``[B, F]`` linear PSD."""
        return self.noise_floor_lin(f_hz).unsqueeze(-1).expand(-1, offsets.numel())

    def im3_spurs(
        self,
        f_tone1_hz: torch.Tensor,
        f_tone2_hz: torch.Tensor,
        p_tone_dbm: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(freqs [B, 2], power_lin [B, 2])`` for the two IM3 products.

        For two equal-power tones at ``P_in`` dBm, IM3 power is
        ``P_IM3 = 3 * P_in - 2 * IIP3``. The two products sit at
        ``2*f1 - f2`` and ``2*f2 - f1``.
        """
        if p_tone_dbm is None:
            p_in = self.p_sig_in_dbm                                     # [B]
        elif isinstance(p_tone_dbm, torch.Tensor):
            p_in = p_tone_dbm
        else:
            p_in = torch.full_like(self.p_sig_in_dbm, float(p_tone_dbm))
        p_im3_dbm = 3.0 * p_in - 2.0 * self.iip3_dbm                     # [B]
        # Spur power referred to input, then translated to dBc by subtracting
        # the carrier (= p_in) so we get the suppression below carrier.
        spur_dbc = p_im3_dbm - p_in                                      # [B]
        powers = torch.stack(
            [db_to_linear(spur_dbc), db_to_linear(spur_dbc)], dim=-1
        )                                                                # [B, 2]
        f1 = f_tone1_hz
        f2 = f_tone2_hz
        freqs = torch.stack([2.0 * f1 - f2, 2.0 * f2 - f1], dim=-1)
        return freqs.abs(), powers

    # ------------------------------------------------------------ forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Add the amp's NF noise floor onto ``spec`` and propagate.

        Gain doesn't change ``L(f)`` (both signal and noise scale equally
        in the SSB ratio); compression is penalised in :meth:`physical_loss`.
        """
        return spec.add_noise(self.noise_psd_lin(spec.offsets, spec.f_center))

    def physical_loss(self) -> torch.Tensor:
        """Penalise input level approaching P1dB (squared hinge above P1dB-3 dB).

        The 3 dB margin keeps the optimiser well below the saturated
        regime where the small-signal IM3 model is no longer trustworthy.
        """
        margin_dbm = self.p1db_dbm - 3.0                                 # [B]
        excess_db = (self.p_sig_in_dbm - margin_dbm).clamp_min(0.0)      # [B]
        return excess_db.pow(2).mean() / 100.0
