"""Programmable RF phase shifter (B-bit, digital or analog).

Used in phased-array transceivers, beamforming front-ends, zero-IF I/Q
generators, and offset-PLL phase trim. Three physical effects matter for
the noise / spur graph:

1. **Quantization phase error** (digital shifters only)
   A B-bit shifter has resolution ``LSB = 360 deg / 2^B`` and an
   RMS phase error of ``LSB / sqrt(12)`` for a uniform distribution.
   Converted to dBc/Hz at offset ``f``, this becomes a flat noise floor
   when the shifter switches at rate ``f_switch`` (often ignored for CW
   beam-pointing). For continuous-update beam-tracking the floor is

       L_quant ~= (LSB_rad)^2 / (12 * f_switch)             [1/Hz]

   We expose ``f_update_hz`` as a learnable parameter (default = 1 kHz,
   typical for radar antenna scanning).

2. **Datasheet phase noise floor** (active shifters)
   Active vector-modulator shifters (HMC647, ADAR300x ...) add a thermal
   floor referred to output. Same model as :class:`RFAmplifier`'s
   ``L = -174 + NF - P_in`` with NF = IL for a passive shifter and
   NF given by the datasheet for an active one.

3. **RMS phase error -> phase-noise pedestal**
   Real shifters have static phase errors per state (calibration residue,
   process spread). The RMS error ``sigma_phi_rms_deg`` translates to a
   close-in PN pedestal ``L_pedestal ~ (sigma_phi/57.3)^2 / f_pedestal_bw``
   on offsets below ``f_pedestal_bw``.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject

_KT_DBM_PER_HZ = -174.0


class PhaseShifter(RFNode):
    """B-bit digital / analog phase shifter with quantization + thermal noise.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs.
    bits:
        Resolution in bits (typical 4..8 for digital phased arrays).
        ``bits = 0`` means "ideal continuous shifter" (no quantization
        contribution).
    insertion_loss_db:
        Total IL of the shifter (passive ~ 6-10 dB, active 0 +/- 3 dB).
    sigma_phi_rms_deg:
        Static RMS phase error after calibration. Datasheet HMC647: ~ 5°,
        ADAR3000 series: ~ 2°.
    f_update_hz:
        Rate at which the shifter state is changed (radar scan rate /
        beam-steer update rate). Used to spread quantization error into
        a noise floor; set to ~ 1 kHz for slow CW pointing, MHz for
        fast LFM chirp.
    f_pedestal_bw_hz:
        Bandwidth over which the static phase error sigma manifests as a
        flat PN pedestal (1/f corner of the shifter). Typical 1-100 kHz.
    p_sig_in_dbm:
        Input signal level (for thermal floor calculation).
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="PhaseShifter",
        category="phase_shifter",
        description=(
            "B-bit digital/analog phase shifter with quantization noise floor, "
            "static RMS-phase-error pedestal, and IL thermal noise."
        ),
        ports=[
            PortSpec("rf_in",  "spectrum", "in",  "Input spectrum"),
            PortSpec("rf_out", "spectrum", "out", "Phase-shifted output spectrum"),
        ],
        params=[
            ParamSpec("bits", "1", 0.0, 12.0, 6.0,
                      integer=True, description="Resolution (0 = ideal continuous)"),
            ParamSpec("insertion_loss_db", "dB", 0.0, 20.0, 6.0,
                      description="Total insertion loss"),
            ParamSpec("sigma_phi_rms_deg", "deg", 0.01, 30.0, 3.0,
                      log_scale=True, description="Static RMS phase error"),
            ParamSpec("f_update_hz", "Hz", 1.0, 1.0e8, 1.0e3,
                      log_scale=True, description="Shifter state update rate"),
            ParamSpec("f_pedestal_bw_hz", "Hz", 10.0, 1.0e7, 1.0e4,
                      log_scale=True, description="Static-error PN pedestal BW"),
            ParamSpec("p_sig_in_dbm", "dBm", -80.0, 20.0, -10.0,
                      description="Input signal level"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        bits: int = 6,
        insertion_loss_db: float = 6.0,
        sigma_phi_rms_deg: float = 3.0,
        f_update_hz: float = 1.0e3,
        f_pedestal_bw_hz: float = 1.0e4,
        p_sig_in_dbm: float = -10.0,
    ) -> None:
        super().__init__()
        if int(bits) < 0 or int(bits) > 12:
            raise ValueError(f"bits must be in [0, 12], got {bits}")
        self.bits = int(bits)

        self.raw_il      = nn.Parameter(self._init_lin(batch, insertion_loss_db,  0.0,    20.0))
        self.raw_sigma   = nn.Parameter(self._init_log(batch, sigma_phi_rms_deg,  0.01,   30.0))
        self.raw_fupd    = nn.Parameter(self._init_log(batch, f_update_hz,        1.0,    1.0e8))
        self.raw_fped    = nn.Parameter(self._init_log(batch, f_pedestal_bw_hz,   10.0,   1.0e7))
        self.raw_psig    = nn.Parameter(self._init_lin(batch, p_sig_in_dbm,      -80.0,   20.0))

    @staticmethod
    def _init_lin(batch: int, v: float, lo: float, hi: float) -> torch.Tensor:
        frac = max(min((v - lo) / (hi - lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    @staticmethod
    def _init_log(batch: int, v: float, lo: float, hi: float) -> torch.Tensor:
        log_v, log_lo, log_hi = math.log10(v), math.log10(lo), math.log10(hi)
        frac = max(min((log_v - log_lo) / (log_hi - log_lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    # ------------------------------------------------------------ properties

    @property
    def insertion_loss_db(self) -> torch.Tensor: return self.soft_bound(self.raw_il,         0.0,    20.0)
    @property
    def sigma_phi_rms_deg(self) -> torch.Tensor: return self.soft_bound_log(self.raw_sigma,  0.01,   30.0)
    @property
    def f_update_hz(self)       -> torch.Tensor: return self.soft_bound_log(self.raw_fupd,   1.0,    1.0e8)
    @property
    def f_pedestal_bw_hz(self)  -> torch.Tensor: return self.soft_bound_log(self.raw_fped,   10.0,   1.0e7)
    @property
    def p_sig_in_dbm(self)      -> torch.Tensor: return self.soft_bound(self.raw_psig,      -80.0,   20.0)

    def get_param_value(self, name: str) -> float:
        if name == "bits":
            return float(self.bits)
        return super().get_param_value(name)

    # ------------------------------------------------------------ physics

    def quantization_floor_lin(self) -> torch.Tensor:
        """Quantization PN floor ``[B]`` linear 1/Hz.

        For B bits, LSB = 2pi/2^B rad. RMS error = LSB / sqrt(12). Spread
        over update bandwidth ``f_update``, the one-sided PN PSD is
        ``(LSB/sqrt(12))^2 / f_update`` (single-sideband convention).

        For B = 0 (ideal continuous) returns zero.
        """
        if self.bits == 0:
            return torch.zeros_like(self.f_update_hz)
        lsb_rad = 2.0 * math.pi / (2 ** self.bits)
        sigma_quant_rad = lsb_rad / math.sqrt(12.0)
        return (sigma_quant_rad ** 2) / self.f_update_hz

    def pedestal_floor_lin(self) -> torch.Tensor:
        """Static-phase-error PN pedestal ``[B]`` linear 1/Hz (in-band)."""
        sigma_rad = self.sigma_phi_rms_deg * (math.pi / 180.0)
        return (sigma_rad ** 2) / self.f_pedestal_bw_hz

    def thermal_floor_lin(self) -> torch.Tensor:
        """IL-driven thermal floor ``[B]`` linear 1/Hz (Friis with NF = IL)."""
        floor_dbc = _KT_DBM_PER_HZ + self.insertion_loss_db - self.p_sig_in_dbm
        return torch.pow(torch.tensor(10.0, device=floor_dbc.device,
                                      dtype=floor_dbc.dtype), floor_dbc / 10.0)

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """Total added PN PSD ``[B, F]`` linear 1/Hz.

        * Quantization floor: white over (0, f_update).
        * Pedestal: white over (0, f_pedestal_bw).
        * Thermal: white everywhere.

        We use a simple step-window: contribution included only at
        offsets <= the relevant cutoff. This keeps the model
        differentiable in linear PSD without needing a sharp filter.
        """
        f = offsets.unsqueeze(0)                                          # [1, F]
        q_floor = self.quantization_floor_lin().unsqueeze(-1)             # [B, 1]
        p_floor = self.pedestal_floor_lin().unsqueeze(-1)                 # [B, 1]
        t_floor = self.thermal_floor_lin().unsqueeze(-1)                  # [B, 1]
        # Soft step (sigmoid) to keep gradient flowing through cutoff.
        f_upd = self.f_update_hz.unsqueeze(-1)
        f_ped = self.f_pedestal_bw_hz.unsqueeze(-1)
        # 1 below cutoff, ~ 0 above; sharpness factor 4 gives a smooth
        # transition over half a decade.
        win_q = torch.sigmoid(4.0 * torch.log10(f_upd / f.clamp_min(1e-3)))
        win_p = torch.sigmoid(4.0 * torch.log10(f_ped / f.clamp_min(1e-3)))
        return q_floor * win_q + p_floor * win_p + t_floor

    # ------------------------------------------------------------ forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Add the shifter's PN floors onto ``spec`` (carrier unchanged)."""
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_il.device, dtype=self.raw_il.dtype)
