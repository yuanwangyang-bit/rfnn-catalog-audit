"""Reference-feedthrough spurs in a charge-pump PLL.

In every charge-pump PLL the PFD/CP injects narrowband leakage at integer
multiples of the reference (PFD update) rate. These ``k * f_pfd`` spurs are
the dominant deterministic spurs in commercial synthesizers and are usually
the limiting factor in carrier purity beyond the loop bandwidth.

Model (Banerjee Ch. 18, simplified):

    P_spur(k) = P_base * |F_k|^2 * |H(2 pi k f_pfd)|^2
                                                ^---- closed-loop weighting
                  ^---- Fourier coefficient of the leakage waveform (1/k^2 for
                        a square-wave-like CP leakage)
                ^---- learnable base level in dBc, ~ -80..-30 dBc

The spur frequencies (``k * f_pfd``) and their amplitudes are then written
onto the offset grid via :meth:`SpectrumObject.add_spurs_kernel`, so that
"is the k-th harmonic inside the loop bandwidth?" is a smooth, differentiable
event.

This node does NOT change ``L_lin``; it adds to ``spurs`` only.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject
from rfnn.utils.units import db_to_linear


class ReferenceSpurs(RFNode):
    """Reference-feedthrough spurs at ``k * f_pfd`` offsets, k = 1..K."""

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="ReferenceSpurs",
        category="spurs",
        description="Reference-feedthrough spurs at k路f_PFD (CP leakage).",
        ports=[
            PortSpec("spurs", "spurs", "out", "Spur table written to spectrum"),
        ],
        params=[
            ParamSpec("f_pfd_hz", "Hz", 1.0e6, 250.0e6, 25.0e6, log_scale=True),
            ParamSpec("base_dbc", "dBc", -110.0, -30.0, -75.0,
                      description="fundamental spur level"),
            ParamSpec("num_harmonics", "1", 1.0, 16.0, 4.0, integer=True),
            ParamSpec("kernel_sigma_hz", "Hz", 10.0, 1.0e7, 1.0e5, log_scale=True,
                      description="Gaussian width on offset grid"),
        ],
    )

    def get_param_value(self, name: str) -> float:
        if name == "f_pfd_hz":
            return self._scalar(self.f_pfd)
        if name == "base_dbc":
            return 10.0 * math.log10(self._scalar(self.base_lin))
        if name == "num_harmonics":
            return float(self.num_harmonics)
        if name == "kernel_sigma_hz":
            return float(self.kernel_sigma.item())
        return super().get_param_value(name)

    def __init__(
        self,
        batch: int = 1,
        f_pfd_hz: float = 25.0e6,
        base_dbc: float = -75.0,
        num_harmonics: int = 4,
        kernel_sigma_hz: float | None = None,
    ) -> None:
        super().__init__()
        if num_harmonics < 1:
            raise ValueError(f"num_harmonics must be >= 1, got {num_harmonics}")
        if base_dbc > 0.0:
            raise ValueError(f"base_dbc should be a negative dBc value, got {base_dbc}")

        self.num_harmonics = int(num_harmonics)
        self.register_buffer(
            "f_pfd",
            torch.full((batch,), float(f_pfd_hz), dtype=torch.get_default_dtype()),
        )
        self.raw_base = nn.Parameter(self._init_base(batch, base_dbc))

        # Default kernel sigma = f_pfd / 200, narrow enough not to bleed into
        # neighbouring harmonics but wide enough to register on the offset grid.
        sigma = float(kernel_sigma_hz) if kernel_sigma_hz is not None \
            else float(f_pfd_hz) / 200.0
        self.register_buffer(
            "kernel_sigma",
            torch.tensor(sigma, dtype=torch.get_default_dtype()),
        )

    @staticmethod
    def _init_base(batch: int, base_dbc: float) -> torch.Tensor:
        # Map (-110 .. -30 dBc) to logit space.
        lo, hi = -110.0, -30.0
        frac = (base_dbc - lo) / (hi - lo)
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    @property
    def base_lin(self) -> torch.Tensor:
        """Spur base level (linear power, fundamental k=1) ``[B]``."""
        # Use soft_bound on the dBc value, then convert to linear.
        # We bound dBc directly to keep the optimizer in a sensible range.
        sig = torch.sigmoid(self.raw_base)
        base_dbc = -110.0 + sig * 80.0                # in [-110, -30]
        return db_to_linear(base_dbc)

    # --------------------------------------------------------------- compute

    def spur_table(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(freqs[B, K], powers_lin_no_H[B, K])`` for k=1..K.

        ``powers_lin_no_H`` already includes the 1/k^2 Fourier coefficient
        but **not** the closed-loop weighting (caller multiplies by
        ``|H(2*pi*k*f_pfd)|^2``). Splitting these makes the loop dynamics
        explicit at the call site.
        """
        device = self.f_pfd.device
        dtype = self.f_pfd.dtype
        ks = torch.arange(1, self.num_harmonics + 1, device=device, dtype=dtype)
        freqs = ks.unsqueeze(0) * self.f_pfd.unsqueeze(-1)              # [B, K]
        # Fourier coefficient: |F_k|^2 = 1/k^2 (square-wave-like leakage)
        fourier = 1.0 / (ks ** 2)                                       # [K]
        powers = self.base_lin.unsqueeze(-1) * fourier.unsqueeze(0)     # [B, K]
        return freqs, powers

    def add_to(
        self,
        spec: SpectrumObject,
        H_jw_mag2_eval: torch.Tensor | None = None,
    ) -> SpectrumObject:
        """Inject the spurs into ``spec.spurs`` after closed-loop weighting.

        Parameters
        ----------
        spec:
            Target SpectrumObject (its ``L_lin`` field is left untouched).
        H_jw_mag2_eval:
            ``[B, K]`` evaluation of ``|H(j 2 pi k f_pfd)|^2`` at every
            harmonic. If ``None`` we assume an unfiltered injection
            (``|H|^2 = 1``), which is the worst case.
        """
        freqs, powers = self.spur_table()
        if H_jw_mag2_eval is not None:
            if H_jw_mag2_eval.shape != freqs.shape:
                raise ValueError(
                    f"H_jw_mag2_eval must have shape {tuple(freqs.shape)}, "
                    f"got {tuple(H_jw_mag2_eval.shape)}"
                )
            powers = powers * H_jw_mag2_eval

        sigma = self.kernel_sigma.to(freqs.dtype).to(freqs.device)
        return spec.add_spurs_kernel(freqs, powers, sigma=sigma)

    # ---------------------------------------------------------------- forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Inject spurs WITHOUT loop-filter weighting (worst-case)."""
        return self.add_to(spec, H_jw_mag2_eval=None)

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_base.device, dtype=self.raw_base.dtype)


