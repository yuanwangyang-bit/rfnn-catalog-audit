"""Sigma-Delta modulator node (Frac-N quantization noise source).

Wraps :func:`rfnn.physics.sigma_delta.mash_quantization_psd_lin` as an
:class:`RFNode`. The MASH ``order`` is treated as a discrete (frozen)
hyperparameter for M3 - in M5 the Super-Net + Gumbel-Softmax search will pick
between {1, 2, 3} as architecture choices.

Beyond the ideal-MASH PSD, the node exposes one continuous learnable knob:

* ``impl_gain_lin`` (in [0.1, 10] linear, i.e. -10..+10 dB): a multiplicative
  excess-noise term that lets the regression fit absorb non-idealities (DAC
  mismatch, dither imperfections, integrator leakage, ...).

The reference frequency ``f_pfd`` is stored as a frozen buffer, copied from
the parent PLL composer.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject
from rfnn.physics.sigma_delta import mash_quantization_psd_lin


class SigmaDeltaModulator(RFNode):
    """MASH (1-1-...-1) sigma-delta modulator phase-noise source."""

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="SigmaDeltaModulator",
        category="modulator",
        description="MASH 1-1-...-1 危-螖 modulator (Frac-N quantisation noise).",
        ports=[
            PortSpec("noise", "noise_psd", "out", "MASH quantisation PSD at PFD"),
        ],
        params=[
            ParamSpec("order", "1", 1.0, 4.0, 3.0, integer=True,
                      description="MASH order (number of cascaded stages)"),
            ParamSpec("f_pfd_hz", "Hz", 1.0e6, 250.0e6, 25.0e6, log_scale=True,
                      description="reference rate (sampling)"),
            ParamSpec("impl_loss_db", "dB", -10.0, 10.0, 0.0,
                      description="excess-noise multiplier (ideal=0)"),
        ],
    )

    def get_param_value(self, name: str) -> float:
        if name == "order":
            return float(self.order)
        if name == "f_pfd_hz":
            return self._scalar(self.f_pfd)
        if name == "impl_loss_db":
            return 10.0 * math.log10(self._scalar(self.impl_gain_lin))
        return super().get_param_value(name)

    def __init__(
        self,
        batch: int = 1,
        order: int = 3,
        f_pfd_hz: float = 25.0e6,
        impl_loss_db: float = 0.0,
    ) -> None:
        super().__init__()
        if order < 1:
            raise ValueError(f"MASH order must be >= 1, got {order}")
        # Order is a Python int (frozen, discrete). M5 will lift this.
        self.order = int(order)
        self.register_buffer(
            "f_pfd",
            torch.full(
                (batch,), float(f_pfd_hz), dtype=torch.get_default_dtype()
            ),
        )
        self.raw_impl = nn.Parameter(self._init_impl(batch, impl_loss_db))

    @staticmethod
    def _init_impl(batch: int, impl_loss_db: float) -> torch.Tensor:
        # Map (-10 dB .. +10 dB) -> raw via inverse soft_bound_log.
        target_lin = 10.0 ** (impl_loss_db / 10.0)
        # soft_bound_log uses sigmoid in log10 space between log10(lo)..log10(hi).
        log_lo, log_hi = math.log10(0.1), math.log10(10.0)
        frac = (math.log10(target_lin) - log_lo) / (log_hi - log_lo)
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    @property
    def impl_gain_lin(self) -> torch.Tensor:
        """Excess-noise multiplier in linear scale (1.0 = ideal MASH)."""
        return self.soft_bound_log(self.raw_impl, 1.0e-1, 1.0e1)

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """SD quantization PSD referred to PFD input phase ``[B, F]`` (rad^2/Hz)."""
        ideal = mash_quantization_psd_lin(
            offsets=offsets,
            f_pfd=self.f_pfd,
            order=self.order,
        )
        return ideal * self.impl_gain_lin.unsqueeze(-1)

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_impl.device, dtype=self.raw_impl.dtype)
