"""Reference oscillator node (XO / TCXO / OCXO).

Models the reference clock as a "floor + 1/f corner" template, which is the
standard datasheet representation:

    L_ref(f) = L_floor + L_1f * (f_corner / f)

where both ``L_floor`` and the corner amplitude ``L_1f`` are linear PSDs and
``f_corner`` is the 1/f bend.

This is *not* a node that consumes a SpectrumObject - the reference is a noise
source. It exposes :meth:`noise_psd_lin` and is composed by :class:`IntegerNPLL`.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject


class ReferenceOscillator(RFNode):
    """Reference clock with phase-noise template ``floor + 1/f``.

    Parameters are stored as raw (unconstrained) tensors and mapped to physical
    ranges via :meth:`RFNode.soft_bound_log` (component values span decades).
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="ReferenceOscillator",
        category="source",
        description="Reference XO/TCXO/OCXO with floor + 1/f corner template.",
        ports=[
            PortSpec("noise", "noise_psd", "out", "Phase-noise PSD L_ref(f)"),
        ],
        params=[
            ParamSpec("floor_dbc_hz", "dBc/Hz", -220.0, -100.0, -160.0,
                      log_scale=False, description="white noise floor"),
            ParamSpec("flicker_dbc_hz", "dBc/Hz", -220.0, -100.0, -120.0,
                      log_scale=False, description="1/f corner amplitude"),
            ParamSpec("f_corner_hz", "Hz", 1.0, 1.0e5, 100.0,
                      log_scale=True, description="1/f bend frequency"),
            # Carrier (output) frequency of the reference oscillator. This is
            # a *non-trainable* metadata parameter -- it does not enter the
            # noise-PSD calculation but is consumed by the DAG executor as
            # the source carrier and is shown / editable in the GUI.
            ParamSpec("f_carrier_hz", "Hz", 1.0e6, 1.0e9, 100.0e6,
                      log_scale=True, description="reference output carrier frequency"),
        ],
    )

    def get_param_value(self, name: str) -> float:
        if name == "floor_dbc_hz":
            return 10.0 * math.log10(self._scalar(self.floor_lin))
        if name == "flicker_dbc_hz":
            return 10.0 * math.log10(self._scalar(self.flicker_lin))
        if name == "f_corner_hz":
            return self._scalar(self.f_corner_hz)
        if name == "f_carrier_hz":
            return self._scalar(self.f_carrier_hz)
        return super().get_param_value(name)

    def __init__(
        self,
        batch: int = 1,
        floor_dbc_hz: float = -160.0,
        flicker_dbc_hz: float = -120.0,
        f_corner_hz: float = 100.0,
        f_carrier_hz: float = 100.0e6,
    ) -> None:
        super().__init__()
        # Wide log-bounded ranges: 1e-22 .. 1e-10 covers -220 .. -100 dBc/Hz.
        self.raw_floor = nn.Parameter(self._init_log(batch, floor_dbc_hz))
        self.raw_flicker = nn.Parameter(self._init_log(batch, flicker_dbc_hz))
        # Corner: 1 Hz .. 100 kHz.
        self.raw_corner = nn.Parameter(self._init_log_freq(batch, f_corner_hz))
        # Carrier frequency stored as a non-trainable buffer (metadata only).
        # Kept on the same device/dtype as raw_floor so .to() moves it too.
        self.register_buffer(
            "f_carrier_hz",
            torch.full(
                (batch,), float(f_carrier_hz),
                dtype=self.raw_floor.dtype, device=self.raw_floor.device,
            ),
        )

    @staticmethod
    def _init_log(batch: int, dbc_hz: float) -> torch.Tensor:
        # We want sigmoid(p) such that soft_bound_log(p, 1e-22, 1e-10) ~ 10**(dbc_hz/10).
        # log10 target in [-22, -10], map to sigmoid input.
        target = dbc_hz / 10.0
        frac = (target - (-22.0)) / ((-10.0) - (-22.0))
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    @staticmethod
    def _init_log_freq(batch: int, hz: float) -> torch.Tensor:
        import math
        log_hz = math.log10(hz)
        frac = (log_hz - 0.0) / (5.0 - 0.0)         # 1 Hz .. 100 kHz
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    @property
    def floor_lin(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_floor, 1e-22, 1e-10)

    @property
    def flicker_lin(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_flicker, 1e-22, 1e-10)

    @property
    def f_corner_hz(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_corner, 1.0, 1.0e5)

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """Phase-noise PSD ``L_ref(f)`` ``[B, F]`` linear 1/Hz."""
        f = offsets.unsqueeze(0)                                # [1, F]
        floor = self.floor_lin.unsqueeze(-1)                    # [B, 1]
        flick = self.flicker_lin.unsqueeze(-1)
        corner = self.f_corner_hz.unsqueeze(-1)
        return floor + flick * (corner / f)

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Add reference noise to a SpectrumObject (open-loop usage)."""
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_floor.device, dtype=self.raw_floor.dtype)
