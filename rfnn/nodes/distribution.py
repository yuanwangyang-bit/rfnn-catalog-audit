"""Reference / clock distribution: 1 -> N fan-out with isolation noise penalty.

Real reference-clock distribution chips (HMC988, AD9510, LMK04832,
ADCLK954 ...) take one input clock and fan it out to N outputs through
internal buffers. Each output sees:

* the **input clock** (additive PSD from upstream),
* the **buffer's own additive noise floor** (typically -150 .. -160 dBc/Hz),
* a small **isolation-driven crosstalk** penalty that grows with fan-out
  (more outputs = lower isolation = more crosstalk between siblings).

This node returns a *single* output spectrum (the user instantiates one
node per "tap") but its noise model already incorporates the fan-out
parameter so that the BOM / Pareto front reflects the choice of a
2-output vs 12-output buffer chip.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject


class ReferenceDistribution(RFNode):
    """1 -> N reference clock buffer / fan-out with additive + crosstalk noise.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs.
    num_outputs:
        Fan-out N (typical 2, 4, 8, 12).
    buffer_floor_dbc_hz:
        Additive PN floor of one buffer slice (referred to its own output).
        Datasheet HMC988 ~ -163 dBc/Hz; LMK04832 ~ -157 dBc/Hz.
    isolation_db:
        Isolation between any two outputs (dB). Crosstalk floor =
        ``signal level - isolation_db``, which we convert into an
        equivalent PN floor at the output. Larger isolation = quieter.
    fanout_penalty_db_per_octave:
        Empirical degradation: every doubling of fan-out worsens the
        effective additive floor by this much (typical 0.5 - 2.0 dB).
        Soft-bounded so optimiser can fit datasheet curves.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="ReferenceDistribution",
        category="distribution",
        description=(
            "1 -> N reference clock distribution buffer with additive PN "
            "floor, fan-out penalty, and inter-output isolation crosstalk."
        ),
        ports=[
            PortSpec("clk_in",  "spectrum", "in",
                     "Input reference spectrum"),
            PortSpec("clk_out", "spectrum", "out",
                     "One output tap (instantiate N copies for full fan-out)"),
        ],
        params=[
            ParamSpec("num_outputs", "1", 2.0, 16.0, 4.0,
                      integer=True, description="Fan-out N"),
            ParamSpec("buffer_floor_dbc_hz", "dBc/Hz", -180.0, -120.0, -160.0,
                      description="Per-buffer additive PN floor"),
            ParamSpec("isolation_db", "dB", 30.0, 120.0, 80.0,
                      description="Inter-output isolation"),
            ParamSpec("fanout_penalty_db_per_octave", "dB", 0.0, 5.0, 1.0,
                      description="Floor degradation per doubling of N"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        num_outputs: int = 4,
        buffer_floor_dbc_hz: float = -160.0,
        isolation_db: float = 80.0,
        fanout_penalty_db_per_octave: float = 1.0,
    ) -> None:
        super().__init__()
        N = int(num_outputs)
        if N < 2:
            raise ValueError(f"num_outputs must be >= 2, got {N}")
        self.num_outputs = N

        self.raw_floor   = nn.Parameter(self._init_lin(batch, buffer_floor_dbc_hz, -180.0, -120.0))
        self.raw_iso     = nn.Parameter(self._init_lin(batch, isolation_db,          30.0,  120.0))
        self.raw_penalty = nn.Parameter(self._init_lin(batch, fanout_penalty_db_per_octave, 0.0, 5.0))

    @staticmethod
    def _init_lin(batch: int, v: float, lo: float, hi: float) -> torch.Tensor:
        frac = max(min((v - lo) / (hi - lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    # ------------------------------------------------------------ properties

    @property
    def buffer_floor_dbc_hz(self)          -> torch.Tensor: return self.soft_bound(self.raw_floor,   -180.0, -120.0)
    @property
    def isolation_db(self)                 -> torch.Tensor: return self.soft_bound(self.raw_iso,       30.0,  120.0)
    @property
    def fanout_penalty_db_per_octave(self) -> torch.Tensor: return self.soft_bound(self.raw_penalty,    0.0,    5.0)

    def get_param_value(self, name: str) -> float:
        if name == "num_outputs":
            return float(self.num_outputs)
        return super().get_param_value(name)

    # ------------------------------------------------------------ physics

    def effective_floor_dbc_hz(self) -> torch.Tensor:
        """Buffer floor degraded by fan-out penalty: ``floor + penalty * log2(N)``."""
        log2N = math.log2(self.num_outputs)
        return self.buffer_floor_dbc_hz + self.fanout_penalty_db_per_octave * log2N  # [B]

    def crosstalk_floor_dbc_hz(self) -> torch.Tensor:
        """Crosstalk-equivalent PN floor.

        In a reference *fan-out* every output carries the **same
        carrier from the same source**, so the leaked sibling signal is
        coherent with the wanted one: vector addition perturbs
        amplitude/static phase but adds no phase *noise*.  The only
        incoherent part that couples across is the sibling buffer's own
        additive noise, i.e. ``buffer_floor - isolation`` -- far below
        the local buffer floor for any sane isolation.

        (An earlier revision modelled the full ``-isolation_db`` leakage
        as an uncorrelated PN floor; that is only correct when outputs
        carry *different* frequencies, and it wrongly demolished every
        multiplied-reference chain: -80 dBc/Hz on a 100 MHz reference
        multiplied by x150 is -36 dBc/Hz at 15 GHz.)
        """
        return self.effective_floor_dbc_hz() - self.isolation_db     # [B]

    def total_added_floor_lin(self) -> torch.Tensor:
        """Combined additive floor (buffer + crosstalk) ``[B]`` linear 1/Hz."""
        floor1_db = self.effective_floor_dbc_hz()                    # [B]
        floor2_db = self.crosstalk_floor_dbc_hz()                    # [B]
        ten = torch.tensor(10.0, device=floor1_db.device, dtype=floor1_db.dtype)
        return torch.pow(ten, floor1_db / 10.0) + torch.pow(ten, floor2_db / 10.0)

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        return self.total_added_floor_lin().unsqueeze(-1).expand(-1, offsets.numel())

    # ------------------------------------------------------------ forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Pass input clock through one buffer tap, adding the floor."""
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_floor.device, dtype=self.raw_floor.dtype)
