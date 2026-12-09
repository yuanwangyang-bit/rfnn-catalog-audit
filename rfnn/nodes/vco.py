"""VCO node: Leeson phase-noise model + tuning sensitivity ``K_vco``.

This is a *noise source* node (not a SpectrumObject transformer). The PLL
combiner queries :meth:`noise_psd_lin` for the open-loop VCO PSD and weights it
by ``|1 - H(f)|^2``.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.components.curve_interp import pn_table_psd_lin
from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject
from rfnn.physics.leeson import leeson_psd_lin


class LeesonVCO(RFNode):
    """Free-running oscillator following Leeson's phase-noise model."""

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="LeesonVCO",
        category="vco",
        description="Voltage-controlled oscillator (Leeson PN model + K_vco).",
        ports=[
            PortSpec("vctrl",       "control",   "in",  "Control voltage from LF"),
            PortSpec("noise",       "noise_psd", "out", "Open-loop VCO phase-noise PSD"),
            PortSpec("carrier_out", "control",   "out", "VCO carrier (clock) to divider / output"),
        ],
        params=[
            ParamSpec("f_carrier_hz", "Hz", 1.0e6, 100.0e9, 2.4e9,
                      log_scale=True, description="oscillator carrier"),
            ParamSpec("noise_figure_db", "dB", 0.0, 60.0, 6.0,
                      description="active-device noise figure"),
            ParamSpec("p_sig_dbm", "dBm", -90.0, 30.0, 0.0,
                      description="oscillator signal power"),
            ParamSpec("q_loaded", "1", 1.0, 1.0e4, 50.0, log_scale=True,
                      description="loaded tank Q"),
            ParamSpec("f_corner_hz", "Hz", 1.0e3, 1.0e7, 100.0e3,
                      log_scale=True, description="device 1/f corner"),
            ParamSpec("k_vco_hz_per_v", "Hz/V", 1.0e3, 1.0e9, 20.0e6,
                      log_scale=True, description="tuning sensitivity"),
        ],
    )

    def get_param_value(self, name: str) -> float:
        if name == "f_carrier_hz":
            return self._scalar(self.f_carrier)
        if name == "noise_figure_db":
            return 10.0 * math.log10(self._scalar(self.F))
        if name == "p_sig_dbm":
            return 10.0 * math.log10(self._scalar(self.P_sig)) + 30.0
        if name == "q_loaded":
            return self._scalar(self.Q)
        if name == "f_corner_hz":
            return self._scalar(self.f_corner)
        if name == "k_vco_hz_per_v":
            return self._scalar(self.K_vco_hz)
        return super().get_param_value(name)

    def __init__(
        self,
        batch: int = 1,
        f_carrier_hz: float = 2.4e9,
        noise_figure_db: float = 6.0,
        p_sig_dbm: float = 0.0,
        q_loaded: float = 50.0,
        f_corner_hz: float = 100.0e3,
        k_vco_hz_per_v: float = 20.0e6,
        pn_offsets_hz: list[float] | None = None,
        pn_dbc_hz: list[float] | None = None,
    ) -> None:
        super().__init__()
        # f_carrier is treated as fixed for now (set by user spec). M5+ may
        # promote it to a learnable parameter.
        self.register_buffer(
            "f_carrier",
            torch.full((batch,), float(f_carrier_hz), dtype=torch.get_default_dtype()),
        )

        # Leeson parameters.
        self.raw_F = nn.Parameter(self._init_log(batch, 10.0 ** (noise_figure_db / 10.0),
                                                  1.0, 1.0e6))
        self.raw_Psig = nn.Parameter(self._init_log(batch, 10.0 ** ((p_sig_dbm - 30.0) / 10.0),
                                                     1.0e-9, 1.0))   # 1 nW .. 1 W
        self.raw_Q = nn.Parameter(self._init_log(batch, q_loaded, 1.0, 1.0e4))
        self.raw_fc = nn.Parameter(self._init_log(batch, f_corner_hz, 1.0e3, 1.0e7))
        self.raw_kvco = nn.Parameter(self._init_log(batch, k_vco_hz_per_v,
                                                      1.0e3, 1.0e9))

        dtype = torch.get_default_dtype()
        if pn_offsets_hz and pn_dbc_hz and len(pn_offsets_hz) >= 2:
            self.register_buffer(
                "pn_table_offsets_hz",
                torch.tensor(pn_offsets_hz, dtype=dtype),
            )
            self.register_buffer(
                "pn_table_dbc_hz",
                torch.tensor(pn_dbc_hz, dtype=dtype),
            )
        else:
            self.register_buffer("pn_table_offsets_hz", torch.empty(0, dtype=dtype))
            self.register_buffer("pn_table_dbc_hz", torch.empty(0, dtype=dtype))

    @staticmethod
    def _init_log(batch: int, val: float, lo: float, hi: float) -> torch.Tensor:
        frac = (math.log10(val) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    # -------------------------------------------------------------- properties

    @property
    def F(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_F, 1.0, 1.0e6)

    @property
    def P_sig(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_Psig, 1.0e-9, 1.0)

    @property
    def Q(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_Q, 1.0, 1.0e4)

    @property
    def f_corner(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_fc, 1.0e3, 1.0e7)

    @property
    def K_vco_hz(self) -> torch.Tensor:
        """Tuning sensitivity in Hz/V."""
        return self.soft_bound_log(self.raw_kvco, 1.0e3, 1.0e9)

    @property
    def K_vco_rad(self) -> torch.Tensor:
        """Tuning sensitivity in rad/s/V (= 2 pi * K_vco_Hz)."""
        return 2.0 * math.pi * self.K_vco_hz

    # ----------------------------------------------------------- noise model

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """Open-loop VCO phase noise ``L_vco(f)`` ``[B, F]`` linear 1/Hz."""
        batch = self.f_carrier.shape[0]
        if self.pn_table_offsets_hz.numel() >= 2:
            return pn_table_psd_lin(
                offsets, self.pn_table_offsets_hz, self.pn_table_dbc_hz, batch,
            )
        return leeson_psd_lin(
            offsets=offsets,
            f_carrier=self.f_carrier,
            noise_figure=self.F,
            p_sig=self.P_sig,
            q_loaded=self.Q,
            f_corner=self.f_corner,
        )

    # ------------------------------------------------------------------ API

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        # F should be >= 1 (already enforced by soft_bound_log lower bound).
        return torch.zeros((), device=self.raw_F.device, dtype=self.raw_F.dtype)
