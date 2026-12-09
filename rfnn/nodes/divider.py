"""Integer / fractional feedback divider node.

The divider noise enters the loop in the feedback path; the PLL combiner
weights it by ``N^2 |H|^2`` (see Guide v2 section 4.1).

Noise model
-----------
``L_div(f) = L_floor + L_flicker * (f_corner / f)`` when ``f_corner > 0``;
otherwise a pure white floor (the historical M1 behaviour).

* Standalone prescalers (HMC365, ...) may populate flicker / corner from
  datasheet additive-PN curves.
* On-chip N-dividers inside ``ClosedLoopPLL`` keep ``f_corner_hz = 0``:
  their contribution is already absorbed into the chip PLL FOM /
  in-band PN, so we must not double-count a fake divider 1/f.

Fractional-N ΣΔ quantization noise lives on ClosedLoopPLL / LoopMotif
(via ``mash_quantization_psd_lin``) and on FractionalNPLL /
SigmaDeltaModulator; this node keeps a float N buffer for both plans.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject


class IntegerDivider(RFNode):
    """Divider with additive PN floor and optional 1/f corner."""

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="IntegerDivider",
        category="divider",
        description="Feedback / static divider with floor + optional 1/f PN.",
        ports=[
            PortSpec("vco_in", "control",   "in",  "VCO carrier to divide"),
            PortSpec("fb_out", "noise_psd", "out", "Divided phase-noise PSD to PFD fb_in"),
            PortSpec("noise",  "noise_psd", "out", "Divider's own additive phase-noise PSD"),
        ],
        params=[
            ParamSpec("n_div", "1", 1.0, 1.0e6, 96.0,
                      description="divide ratio (may be fractional)"),
            ParamSpec("floor_dbc_hz", "dBc/Hz", -200.0, -120.0, -160.0,
                      description="white additive phase-noise floor"),
            ParamSpec("flicker_dbc_hz", "dBc/Hz", -220.0, -100.0, -160.0,
                      description="1/f amplitude (unused when f_corner_hz=0)"),
            ParamSpec("f_corner_hz", "Hz", 0.0, 1.0e7, 0.0, log_scale=False,
                      description="1/f bend; 0 disables flicker (on-chip N default)"),
        ],
    )

    def get_param_value(self, name: str) -> float:
        if name == "n_div":
            return self._scalar(self.N)
        if name == "floor_dbc_hz":
            return 10.0 * math.log10(self._scalar(self.floor_lin))
        if name == "flicker_dbc_hz":
            return 10.0 * math.log10(self._scalar(self.flicker_lin))
        if name == "f_corner_hz":
            return float(self._f_corner_hz)
        return super().get_param_value(name)

    def __init__(
        self,
        batch: int = 1,
        n_div: int = 96,
        floor_dbc_hz: float = -160.0,
        flicker_dbc_hz: float = -160.0,
        f_corner_hz: float = 0.0,
    ) -> None:
        super().__init__()
        # N is conceptually integer but we keep it as a floating-point buffer
        # so that gradients can flow through (it shows up as N^2 elsewhere).
        self.register_buffer(
            "N",
            torch.full((batch,), float(n_div), dtype=torch.get_default_dtype()),
        )
        self.raw_floor = nn.Parameter(self._init_log(batch, floor_dbc_hz))
        self.raw_flicker = nn.Parameter(self._init_log(batch, flicker_dbc_hz))
        # Corner is a frozen Python float: 0 means "flicker disabled" so
        # on-chip N-dividers stay pure-floor without soft-bound tricks.
        self._f_corner_hz = max(float(f_corner_hz), 0.0)

    @staticmethod
    def _init_log(batch: int, dbc_hz: float) -> torch.Tensor:
        # Range: -220 .. -100 dBc/Hz  ->  1e-22 .. 1e-10 linear.
        target = dbc_hz / 10.0
        frac = (target - (-22.0)) / ((-10.0) - (-22.0))
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    @property
    def floor_lin(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_floor, 1.0e-22, 1.0e-10)

    @property
    def flicker_lin(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_flicker, 1.0e-22, 1.0e-10)

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """Additive divider PN ``[B, F]`` linear 1/Hz (referred to output)."""
        floor = self.floor_lin.unsqueeze(-1)            # [B, 1]
        if self._f_corner_hz <= 0.0:
            return floor.expand(-1, offsets.numel())
        f = offsets.unsqueeze(0).clamp_min(1.0)         # [1, F]
        flick = self.flicker_lin.unsqueeze(-1)
        corner = float(self._f_corner_hz)
        return floor + flick * (corner / f)

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_floor.device, dtype=self.raw_floor.dtype)
