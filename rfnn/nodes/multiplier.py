"""Frequency multiplier / harmonic generator (x N).

A frequency multiplier (NLTL, step-recovery diode, frequency doubler/quadrupler
chain, GaAs HBT cell, ...) takes an input carrier ``f_in`` and produces an
output at ``N * f_in``. From the noise-graph perspective three things happen:

1. **Phase-noise multiplication: +20 log10(N) dB**
   This is the textbook penalty: phase noise multiplied by ``N`` in the
   frequency domain corresponds to multiplying the *phase* by ``N`` in
   the time domain, hence the SSB PN PSD scales as ``N^2`` linearly
   (``20·log10(N)`` in dB). Confirmed by every reference (Razavi 2nd ed
   §15, Pozar 4th ed §10.6, ADI MT-008).

2. **Multiplier additive noise floor**
   The active multiplier itself adds a thermal-driven floor referred to
   the input - typical numbers from ADI HMC561 (x2) or HMC1105 (x4):
   ``L_floor ≈ -150 ... -160`` dBc/Hz. We expose ``additive_floor_dbc_hz``
   as a learnable parameter (the optimiser can trade IC choice).

3. **Sub-harmonic / harmonic spurs**
   A real x N stage leaks the input fundamental and the unwanted harmonics
   k != N. We model the worst spur as the *next* unwanted harmonic
   (k = N-1 or k = N+1, whichever is closer to N) sitting at a configurable
   suppression below the desired output - typical 20-40 dBc.

The output ``SpectrumObject`` keeps the original offset axis but its
implicit ``f_center`` is multiplied by ``N``. We do NOT mutate
``spec.f_center`` here (the SpectrumObject is offset-centric), but the
chain composer / GUI is expected to track the carrier shift.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject


class FrequencyMultiplier(RFNode):
    """Ideal x N multiplier with PN penalty + additive floor + harmonic spur.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs.
    multiplication_factor:
        Integer ``N`` >= 2. Common values: 2 (doubler), 3, 4, 6, 8.
    additive_floor_dbc_hz:
        Multiplier's own additive PN floor (referred to *output*),
        typically -140 to -165 dBc/Hz on commercial parts.
    harmonic_suppression_db:
        Suppression of the dominant unwanted harmonic (the one closest to
        N) below the wanted output, in dB. Typical 20-40 dB.
    output_carrier_dbm:
        Output carrier power. Used only to compute spur kernel power
        (the spur is at -suppression dBc).
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="FrequencyMultiplier",
        category="multiplier",
        description=(
            "Frequency multiplier x N: PN penalty +20 log10(N), additive "
            "noise floor, dominant harmonic spur."
        ),
        ports=[
            PortSpec("rf_in",  "spectrum", "in",
                     "Input spectrum (carrier at f_in)"),
            PortSpec("rf_out", "spectrum", "out",
                     "Output spectrum (carrier at N * f_in)"),
        ],
        params=[
            ParamSpec("multiplication_factor", "1", 2.0, 32.0, 2.0,
                      integer=True, description="Integer multiplication N"),
            ParamSpec("additive_floor_dbc_hz", "dBc/Hz", -180.0, -100.0, -150.0,
                      description="Multiplier additive noise floor"),
            ParamSpec("harmonic_suppression_db", "dB", 5.0, 60.0, 25.0,
                      description="Suppression of dominant unwanted harmonic"),
            ParamSpec("output_carrier_dbm", "dBm", -30.0, 30.0, 0.0,
                      description="Output carrier level"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        multiplication_factor: int = 2,
        additive_floor_dbc_hz: float = -150.0,
        harmonic_suppression_db: float = 25.0,
        output_carrier_dbm: float = 0.0,
    ) -> None:
        super().__init__()
        N = int(multiplication_factor)
        if N < 2:
            raise ValueError(f"multiplication_factor must be >= 2, got {N}")
        self.multiplication_factor = N

        self.raw_floor       = nn.Parameter(self._init_lin(batch, additive_floor_dbc_hz, -180.0, -100.0))
        self.raw_suppression = nn.Parameter(self._init_lin(batch, harmonic_suppression_db,  5.0,   60.0))
        self.raw_pout        = nn.Parameter(self._init_lin(batch, output_carrier_dbm,     -30.0,   30.0))

    @staticmethod
    def _init_lin(batch: int, v: float, lo: float, hi: float) -> torch.Tensor:
        frac = max(min((v - lo) / (hi - lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    # ------------------------------------------------------------ properties

    @property
    def additive_floor_dbc_hz(self)   -> torch.Tensor: return self.soft_bound(self.raw_floor,       -180.0, -100.0)
    @property
    def harmonic_suppression_db(self) -> torch.Tensor: return self.soft_bound(self.raw_suppression,    5.0,   60.0)
    @property
    def output_carrier_dbm(self)      -> torch.Tensor: return self.soft_bound(self.raw_pout,         -30.0,   30.0)

    def get_param_value(self, name: str) -> float:
        if name == "multiplication_factor":
            return float(self.multiplication_factor)
        return super().get_param_value(name)

    # ------------------------------------------------------------ physics

    @property
    def pn_penalty_db(self) -> float:
        """Constant +20 log10(N) dB applied to *every* offset bin."""
        import math
        return 20.0 * math.log10(self.multiplication_factor)

    def additive_floor_lin(self) -> torch.Tensor:
        """Multiplier's own additive PN floor as ``[B]`` linear 1/Hz."""
        floor_dbc = self.additive_floor_dbc_hz
        return torch.pow(torch.tensor(10.0, device=floor_dbc.device,
                                      dtype=floor_dbc.dtype), floor_dbc / 10.0)

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """Constant additive floor as ``[B, F]`` linear PSD (offset-independent)."""
        return self.additive_floor_lin().unsqueeze(-1).expand(-1, offsets.numel())

    # ------------------------------------------------------------ forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Apply +20 log10(N) PN penalty + additive floor.

        Convention: the SpectrumObject's offset axis is preserved, but
        the *carrier* is now at N * f_center. We propagate this in
        ``f_center`` (a 0-d tensor on the spec) so downstream nodes
        (BPFs, mixers) see the correct carrier.

        ``spec.spurs`` are also scaled by N^2 - they are tones at the
        same offsets, so their phase-noise-equivalent power on the SSB
        ratio increases the same way.
        """
        N2 = float(self.multiplication_factor) ** 2
        # PN scaling: L_out = N^2 * L_in (linear) + additive floor.
        floor = self.additive_floor_lin().unsqueeze(-1)              # [B, 1]
        L_out = spec.L_lin * N2 + floor
        spurs_out = spec.spurs * N2 if spec.spurs is not None else spec.spurs
        # Carrier moves: f_center *= N.
        from dataclasses import replace
        new_center = spec.f_center * float(self.multiplication_factor)
        return replace(spec, L_lin=L_out, spurs=spurs_out, f_center=new_center)

    def physical_loss(self) -> torch.Tensor:
        """No hard constraints (ranges enforced by soft_bound)."""
        return torch.zeros((), device=self.raw_floor.device, dtype=self.raw_floor.dtype)

    # ------------------------------------------------------------ utility

    def emit_dominant_harmonic_spur(
        self, f_in_hz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(offset_from_wanted [B, 1], power_lin [B, 1])`` for the
        worst unwanted harmonic.

        The dominant unwanted harmonic is at ``(N-1) * f_in`` (for N >= 3)
        or at ``f_in`` itself (for N == 2). Power = ``-suppression`` dBc.
        Useful for the chain composer to write a spur kernel.
        """
        N = self.multiplication_factor
        wanted_hz = float(N) * f_in_hz                                # [B]
        unwanted_k = N - 1 if N >= 3 else 1                           # closest neighbour
        unwanted_hz = float(unwanted_k) * f_in_hz                     # [B]
        offset_hz = (wanted_hz - unwanted_hz).abs().unsqueeze(-1)     # [B, 1]
        # Convert dBc -> linear ratio, applied as PSD-equivalent power.
        sup_db = self.harmonic_suppression_db.unsqueeze(-1)           # [B, 1]
        power_lin = torch.pow(torch.tensor(10.0, device=sup_db.device,
                                           dtype=sup_db.dtype), -sup_db / 10.0)
        return offset_hz, power_lin
