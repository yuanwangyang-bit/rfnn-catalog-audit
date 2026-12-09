"""Phase-Frequency Detector (PFD) and Charge Pump (CP) node.

Models PFD/CP noise via the industry-standard *normalized PFD figure of merit*:

    L_pfd_cp(f) = FOM_pfd  +  10*log10(f_pfd)        [dBc/Hz, in-band floor]
                + L_1f_norm + 20*log10(f_pfd/1 GHz)
                            + 10*log10(f_corner/f)   [1/f term]

Reference: ADI AN-1078, Banerjee "PLL Performance, Simulation, and Design",
TI SNAA331/SNAA361 (normalized 1/f noise).

The PFD/CP noise is referred to the **PFD input** (i.e. before the *N* multiplier
and before the loop filter). The PLL combiner multiplies it by ``N^2 |H|^2``.

``flicker_dbc_hz`` follows the datasheet normalization: it is the 1/f
phase noise the chip produces at a **1 GHz output carrier, 10 kHz
offset** (TI ``PN1Hz`` re-anchored, ADI L_1/f).  At the closed-loop
output the 1/f term therefore lands at

    L_1f(out) = flicker_dbc_hz + 20*log10(f_out / 1 GHz)
                                + 10*log10(10 kHz / f)

independent of the comparison rate: raising f_pfd shrinks N by the
same factor, and the PFD-input referral ``+20*log10(f_pfd/1 GHz)``
cancels the combiner's ``+20*log10(N)`` exactly.  (Keep
``f_corner_hz`` at its 10 kHz default -- it is the normalization
anchor, not a physical corner.)

The CP gain ``K_phi [A/rad]`` is exposed as a parameter so that the loop-filter
trans-impedance can be combined with it to form the open-loop gain.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject


class PfdChargePump(RFNode):
    """PFD + CP combo with FOM-based phase-noise floor and 1/f corner."""

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="PfdChargePump",
        category="source",
        description="Phase-frequency detector + charge pump (FOM noise model).",
        ports=[
            PortSpec("ref_in",  "noise_psd", "in",
                     "Reference-clock phase-noise PSD (from XO / distribution)"),
            PortSpec("fb_in",   "noise_psd", "in",
                     "Feedback phase-noise PSD (from divider fb_out)"),
            PortSpec("mash_in", "noise_psd", "in",
                     "Sigma-Delta dither PSD (optional; from MASH modulator)"),
            PortSpec("noise",   "noise_psd", "out",
                     "PFD/CP own phase-noise PSD (referred to PFD input)"),
            PortSpec("i_cp",    "control",   "out",
                     "Charge-pump current to loop filter"),
        ],
        params=[
            ParamSpec("fom_pfd_dbc_hz", "dBc/Hz", -240.0, -210.0, -227.0,
                      description="normalised PFD figure-of-merit"),
            ParamSpec("flicker_dbc_hz", "dBc/Hz", -160.0, -90.0, -120.0,
                      description="PFD 1/f corner amplitude"),
            ParamSpec("f_corner_hz", "Hz", 1.0, 1.0e6, 10.0e3, log_scale=True,
                      description="PFD 1/f bend"),
            ParamSpec("k_phi_a_per_rad", "A/rad", 1.0e-4, 5.0e-2, 5.0e-3,
                      log_scale=True, description="charge-pump gain"),
            ParamSpec("f_pfd_hz", "Hz", 1.0e6, 250.0e6, 25.0e6, log_scale=True,
                      description="PFD reference rate"),
        ],
    )

    def get_param_value(self, name: str) -> float:
        if name == "fom_pfd_dbc_hz":
            return 10.0 * math.log10(self._scalar(self.fom_lin))
        if name == "flicker_dbc_hz":
            return 10.0 * math.log10(self._scalar(self.flicker_lin))
        if name == "f_corner_hz":
            return self._scalar(self.f_corner_hz)
        if name == "k_phi_a_per_rad":
            return self._scalar(self.k_phi)
        if name == "f_pfd_hz":
            return self._scalar(self.f_pfd)
        return super().get_param_value(name)

    def __init__(
        self,
        batch: int = 1,
        fom_pfd_dbc_hz: float = -227.0,
        flicker_dbc_hz: float = -120.0,
        f_corner_hz: float = 10.0e3,
        k_phi_a_per_rad: float = 5.0e-3,
        f_pfd_hz: float = 25.0e6,
    ) -> None:
        super().__init__()
        # FOM floor: -240 .. -210 dBc/Hz  ->  10**((-240..-210)/10) = 1e-24 .. 1e-21
        self.raw_fom = nn.Parameter(self._init_log(batch, fom_pfd_dbc_hz, -240.0, -210.0))
        self.raw_flicker = nn.Parameter(self._init_log(batch, flicker_dbc_hz, -160.0, -90.0))
        self.raw_corner = nn.Parameter(self._init_log_freq(batch, f_corner_hz, 1.0, 1.0e6))
        # CP gain: 100 uA .. 50 mA  (covers consumer to high-end PLL chips)
        self.raw_kphi = nn.Parameter(self._init_log_lin(batch, k_phi_a_per_rad,
                                                        1.0e-4, 5.0e-2))
        # PFD reference frequency: 1 MHz .. 250 MHz (treated as a constant
        # buffer, not learnable for now - it sets the user's architecture).
        self.register_buffer(
            "f_pfd",
            torch.full((batch,), float(f_pfd_hz), dtype=torch.get_default_dtype()),
        )

    # ------------------------------------------------------------ init helpers

    @staticmethod
    def _frac_to_logit(frac: float) -> torch.Tensor:
        frac = max(min(frac, 0.999), 0.001)
        return torch.logit(torch.tensor(frac))

    @classmethod
    def _init_log(cls, batch: int, dbc_hz: float, lo_db: float, hi_db: float) -> torch.Tensor:
        frac = (dbc_hz - lo_db) / (hi_db - lo_db)
        return cls._frac_to_logit(frac).expand(batch).clone()

    @classmethod
    def _init_log_freq(cls, batch: int, hz: float, lo_hz: float, hi_hz: float) -> torch.Tensor:
        frac = (math.log10(hz) - math.log10(lo_hz)) / (math.log10(hi_hz) - math.log10(lo_hz))
        return cls._frac_to_logit(frac).expand(batch).clone()

    @classmethod
    def _init_log_lin(cls, batch: int, val: float, lo: float, hi: float) -> torch.Tensor:
        frac = (math.log10(val) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        return cls._frac_to_logit(frac).expand(batch).clone()

    # -------------------------------------------------------------- properties

    @property
    def fom_lin(self) -> torch.Tensor:
        # Map raw -> [-240, -210] dBc/Hz  ->  [1e-24, 1e-21] linear.
        return self.soft_bound_log(self.raw_fom, 1.0e-24, 1.0e-21)

    @property
    def flicker_lin(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_flicker, 1.0e-16, 1.0e-9)

    @property
    def f_corner_hz(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_corner, 1.0, 1.0e6)

    @property
    def k_phi(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_kphi, 1.0e-4, 5.0e-2)

    # ------------------------------------------------------------ noise model

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """PFD/CP phase-noise PSD referred to PFD input ``[B, F]`` (linear 1/Hz).

        Floor scales with PFD frequency: ``L_floor = FOM * f_pfd``.

        The 1/f term applies the datasheet normalization (1 GHz output
        carrier): referred to the PFD input it scales by
        ``(f_pfd / 1 GHz)^2``, so after the combiner's ``N_eff^2`` the
        output-referred flicker depends only on the output carrier
        ``N_eff * f_pfd`` -- not on the comparison rate.
        """
        f = offsets.unsqueeze(0)
        floor = (self.fom_lin * self.f_pfd).unsqueeze(-1)        # [B, 1]
        flick = (
            self.flicker_lin * (self.f_pfd / 1.0e9) ** 2
        ).unsqueeze(-1)                                          # [B, 1]
        corner = self.f_corner_hz.unsqueeze(-1)
        return floor + flick * (corner / f)

    # ------------------------------------------------------------------ API

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_fom.device, dtype=self.raw_fom.dtype)
