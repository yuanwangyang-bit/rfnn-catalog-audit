"""SpectrumObject: batched, linear-domain phase noise / spur carrier.

Design rationale (see Guide v2 §3.1):

* All internal tensors live in the **linear** domain so that combining noise
  contributions from independent sources is just elementwise addition - which is
  exactly what makes the chain differentiable. Phase noise stored as
  ``L_lin [1/Hz]`` (single sideband), spurs stored as linear power on the same
  offset grid.
* Shape convention: ``[B, F]`` where ``B`` is the batch (parallel candidate
  designs being optimized) and ``F`` is the offset-frequency resolution.
* Conversion to dBc/Hz happens only at display / logging / loss-evaluation time
  via :meth:`SpectrumObject.to_dBcHz`.
* Discrete spurs are written onto the offset grid through a Gaussian kernel
  expansion to keep "is this spur inside the loop bandwidth?" a differentiable
  event.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from rfnn.utils.units import EPS_LIN, linear_to_dbc_hz


@dataclass
class SpectrumObject:
    """Batched spectrum carrier in the linear domain.

    Attributes
    ----------
    f_center:
        Carrier frequency tensor of shape ``[B]`` in Hz. May be a plain tensor or
        a tensor that participates in autograd (when wrapped by an outer module).
    offsets:
        1-D tensor of frequency offsets ``[F]`` in Hz, shared across the batch.
        Typically a log-spaced grid from 10 Hz to 100 MHz.
    L_lin:
        Linear single-sideband phase noise ``[B, F]`` in 1/Hz.
    spurs:
        Spur power-spectral-density ``[B, F]`` in linear units, expanded onto the
        same offset grid via Gaussian kernels.
    """

    f_center: torch.Tensor
    offsets: torch.Tensor
    L_lin: torch.Tensor
    spurs: torch.Tensor

    # ------------------------------------------------------------------ ctor

    @classmethod
    def empty(
        cls,
        batch: int,
        f_center: torch.Tensor | float,
        f_min: float = 10.0,
        f_max: float = 1.0e8,
        resolution: int = 1024,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> SpectrumObject:
        """Create an empty (noise-floor) spectrum object.

        Parameters
        ----------
        batch:
            Number of parallel design candidates ``B``.
        f_center:
            Either a scalar (broadcast to ``[B]``) or a ``[B]`` tensor.
        f_min, f_max:
            Frequency offset range in Hz (log-spaced grid).
        resolution:
            Number of points ``F`` on the offset grid.
        device, dtype:
            Tensor placement / precision.
        """
        if batch <= 0:
            raise ValueError(f"batch must be positive, got {batch}")
        if resolution <= 1:
            raise ValueError(f"resolution must be > 1, got {resolution}")
        if f_min <= 0 or f_max <= f_min:
            raise ValueError(f"require 0 < f_min < f_max, got {f_min=}, {f_max=}")

        device = torch.device(device)

        if isinstance(f_center, torch.Tensor):
            fc = f_center.to(device=device, dtype=dtype)
            if fc.ndim == 0:
                fc = fc.expand(batch).contiguous()
            elif fc.shape != (batch,):
                raise ValueError(f"f_center shape {tuple(fc.shape)} != ({batch},)")
        else:
            fc = torch.full((batch,), float(f_center), device=device, dtype=dtype)

        offsets = torch.logspace(
            math.log10(f_min),
            math.log10(f_max),
            steps=resolution,
            device=device,
            dtype=dtype,
        )
        L_lin = torch.full((batch, resolution), EPS_LIN, device=device, dtype=dtype)
        spurs = torch.zeros((batch, resolution), device=device, dtype=dtype)
        return cls(f_center=fc, offsets=offsets, L_lin=L_lin, spurs=spurs)

    # -------------------------------------------------------------- shape API

    @property
    def batch(self) -> int:
        return int(self.L_lin.shape[0])

    @property
    def resolution(self) -> int:
        return int(self.L_lin.shape[1])

    @property
    def device(self) -> torch.device:
        return self.L_lin.device

    @property
    def dtype(self) -> torch.dtype:
        return self.L_lin.dtype

    # ----------------------------------------------------------- conversions

    def to_dBcHz(self) -> torch.Tensor:
        """Return the phase noise in dBc/Hz (display only, do **not** add in this domain)."""
        return linear_to_dbc_hz(self.L_lin)

    def spurs_dBc(self) -> torch.Tensor:
        """Return the spur PSD in dB (display only)."""
        return linear_to_dbc_hz(self.spurs)

    # -------------------------------------------------------------- combine

    def add_noise(self, L_extra_lin: torch.Tensor) -> SpectrumObject:
        """Add an extra phase-noise contribution **in the linear domain**.

        ``L_extra_lin`` must broadcast against ``L_lin`` (i.e. ``[B, F]``,
        ``[1, F]`` or ``[F]``).
        """
        if L_extra_lin.shape[-1] != self.resolution:
            raise ValueError(
                f"last dim of L_extra_lin must equal resolution={self.resolution},"
                f" got {tuple(L_extra_lin.shape)}"
            )
        return replace(self, L_lin=self.L_lin + L_extra_lin)

    def add_spurs_kernel(
        self,
        freqs: torch.Tensor,
        powers_lin: torch.Tensor,
        sigma: float | torch.Tensor = 1.0,
    ) -> SpectrumObject:
        """Expand discrete spurs onto the offset grid with a Gaussian kernel.

        Parameters
        ----------
        freqs:
            Spur frequencies of shape ``[B, K]`` in Hz (offset from carrier).
        powers_lin:
            Linear spur powers of shape ``[B, K]``.
        sigma:
            Gaussian kernel std-dev in Hz. A scalar or a tensor broadcastable to
            ``[B, K, 1]``. Choose ~ a fraction of the offset bin spacing.

        Notes
        -----
        Using a kernel expansion (rather than nearest-bin assignment) keeps the
        derivative of "spur is inside the loop bandwidth" well-defined. See
        Guide v2 §3.1 / §4.4.
        """
        if freqs.shape != powers_lin.shape:
            raise ValueError(
                f"freqs and powers_lin must share shape, got {tuple(freqs.shape)}"
                f" vs {tuple(powers_lin.shape)}"
            )
        if freqs.ndim != 2 or freqs.shape[0] != self.batch:
            raise ValueError(
                f"freqs must have shape [B={self.batch}, K], got {tuple(freqs.shape)}"
            )

        sigma_t = torch.as_tensor(sigma, device=freqs.device, dtype=freqs.dtype)
        if sigma_t.ndim == 0:
            sigma_t = sigma_t.expand_as(freqs).unsqueeze(-1)  # [B, K, 1]
        elif sigma_t.shape == freqs.shape:
            sigma_t = sigma_t.unsqueeze(-1)
        else:
            raise ValueError(
                f"sigma must be scalar or shape == freqs ({tuple(freqs.shape)}),"
                f" got {tuple(sigma_t.shape)}"
            )

        offsets = self.offsets[None, None, :]                       # [1, 1, F]
        x = (offsets - freqs.unsqueeze(-1)) / sigma_t               # [B, K, F]
        kernel = torch.exp(-0.5 * x * x) / (sigma_t * math.sqrt(2.0 * math.pi))
        contribution = (powers_lin.unsqueeze(-1) * kernel).sum(dim=1)  # [B, F]
        return replace(self, spurs=self.spurs + contribution)

    # --------------------------------------------------------------- moves

    def to(self, device: str | torch.device | None = None,
           dtype: torch.dtype | None = None) -> SpectrumObject:
        """Return a new SpectrumObject moved to ``device`` / cast to ``dtype``."""
        kwargs: dict = {}
        if device is not None:
            kwargs["device"] = torch.device(device)
        if dtype is not None:
            kwargs["dtype"] = dtype
        if not kwargs:
            return self
        return SpectrumObject(
            f_center=self.f_center.to(**kwargs),
            offsets=self.offsets.to(**kwargs),
            L_lin=self.L_lin.to(**kwargs),
            spurs=self.spurs.to(**kwargs),
        )

    def clone(self) -> SpectrumObject:
        return SpectrumObject(
            f_center=self.f_center.clone(),
            offsets=self.offsets.clone(),
            L_lin=self.L_lin.clone(),
            spurs=self.spurs.clone(),
        )

    # ---------------------------------------------------------------- repr

    def __repr__(self) -> str:
        return (
            f"SpectrumObject(B={self.batch}, F={self.resolution}, "
            f"device={self.device}, dtype={self.dtype})"
        )
