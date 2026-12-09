"""SP{N}T RF switch (single-pole, multi-throw) with isolation leakage.

Used for multi-band switching, antenna selection, T/R switching, calibration
loop-back, and reconfigurable architectures. Two effects matter for the
noise / spur graph:

1. **Insertion loss + thermal noise floor**
   The selected (ON) path has IL of typically 1-3 dB; treated as Friis NF
   = IL on a 290 K matched element. Adds ``L = -174 + IL - P_in`` dBc/Hz.

2. **OFF-path isolation leakage**
   Every OFF input couples through the switch fabric at
   ``-isolation_db`` below carrier. The model represents this as an
   *additive PN floor* contribution -- conservative, but useful as a
   knob for trading switch IC choice (cheap CMOS ~ 25-35 dB iso vs
   GaAs PIN ~ 50-70 dB iso).

The active port selection is a state knob (``selected_port``) but does
not change the physics of the chosen path -- that's why we don't model
spur translation; the user inserts one ``RFSwitch`` per "T" position
and the GUI shows them as switchable taps.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject

_KT_DBM_PER_HZ = -174.0


class RFSwitch(RFNode):
    """SP{N}T RF switch with IL thermal floor + per-port isolation leakage.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs.
    num_throws:
        Number of switchable outputs N (typical 2, 4, 6, 8).
    selected_port:
        Currently active port (0 .. N-1). State-only - does not affect
        per-port physics in this model.
    insertion_loss_db:
        ON-path insertion loss.
    isolation_db:
        OFF-port isolation (per OFF port). Total leakage adds
        ``(N - 1)`` paths in linear power, each at ``-isolation_db``.
    p_sig_in_dbm:
        Input signal level for thermal floor calculation.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="RFSwitch",
        category="switch",
        description=(
            "SP{N}T RF switch with insertion-loss thermal floor and "
            "OFF-port isolation leakage as additive PN."
        ),
        ports=[
            PortSpec("rf_in",  "spectrum", "in",
                     "Input spectrum (to ON path)"),
            PortSpec("rf_out", "spectrum", "out",
                     "Selected output spectrum"),
        ],
        params=[
            ParamSpec("num_throws", "1", 2.0, 16.0, 2.0,
                      integer=True, description="Number of switch positions N"),
            ParamSpec("selected_port", "1", 0.0, 15.0, 0.0,
                      integer=True, description="Active port (0..N-1)"),
            ParamSpec("insertion_loss_db", "dB", 0.1, 10.0, 1.5,
                      description="ON-path IL"),
            ParamSpec("isolation_db", "dB", 15.0, 100.0, 40.0,
                      description="Per OFF-port isolation"),
            ParamSpec("p_sig_in_dbm", "dBm", -80.0, 20.0, -10.0,
                      description="Input signal level"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        num_throws: int = 2,
        selected_port: int = 0,
        insertion_loss_db: float = 1.5,
        isolation_db: float = 40.0,
        p_sig_in_dbm: float = -10.0,
    ) -> None:
        super().__init__()
        N = int(num_throws)
        if N < 2:
            raise ValueError(f"num_throws must be >= 2, got {N}")
        sel = int(selected_port)
        if sel < 0 or sel >= N:
            raise ValueError(f"selected_port {sel} out of range [0, {N})")
        self.num_throws = N
        self.selected_port = sel

        self.raw_il   = nn.Parameter(self._init_lin(batch, insertion_loss_db, 0.1,   10.0))
        self.raw_iso  = nn.Parameter(self._init_lin(batch, isolation_db,     15.0,  100.0))
        self.raw_psig = nn.Parameter(self._init_lin(batch, p_sig_in_dbm,    -80.0,   20.0))

    @staticmethod
    def _init_lin(batch: int, v: float, lo: float, hi: float) -> torch.Tensor:
        frac = max(min((v - lo) / (hi - lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    # ------------------------------------------------------------ properties

    @property
    def insertion_loss_db(self) -> torch.Tensor: return self.soft_bound(self.raw_il,    0.1,   10.0)
    @property
    def isolation_db(self)      -> torch.Tensor: return self.soft_bound(self.raw_iso,  15.0,  100.0)
    @property
    def p_sig_in_dbm(self)      -> torch.Tensor: return self.soft_bound(self.raw_psig, -80.0,  20.0)

    def get_param_value(self, name: str) -> float:
        if name == "num_throws":
            return float(self.num_throws)
        if name == "selected_port":
            return float(self.selected_port)
        return super().get_param_value(name)

    # ------------------------------------------------------------ physics

    def thermal_floor_lin(self) -> torch.Tensor:
        """ON-path IL thermal floor ``[B]`` linear 1/Hz."""
        floor_dbc = _KT_DBM_PER_HZ + self.insertion_loss_db - self.p_sig_in_dbm
        return torch.pow(torch.tensor(10.0, device=floor_dbc.device,
                                      dtype=floor_dbc.dtype), floor_dbc / 10.0)

    def leakage_floor_lin(self) -> torch.Tensor:
        """OFF-port leakage equivalent PN floor ``[B]`` linear 1/Hz.

        With ``N - 1`` OFF ports each at ``-isolation_db`` below carrier,
        their power-additive contribution is ``(N - 1) * 10^(-iso/10)``.
        """
        n_off = max(self.num_throws - 1, 0)
        if n_off == 0:
            return torch.zeros_like(self.isolation_db)
        leak_db = -self.isolation_db
        leak_lin = torch.pow(torch.tensor(10.0, device=leak_db.device,
                                          dtype=leak_db.dtype), leak_db / 10.0)
        return float(n_off) * leak_lin

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        total = self.thermal_floor_lin() + self.leakage_floor_lin()       # [B]
        return total.unsqueeze(-1).expand(-1, offsets.numel())

    # ------------------------------------------------------------ forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        return spec.add_noise(self.noise_psd_lin(spec.offsets))

    def physical_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.raw_il.device, dtype=self.raw_il.dtype)
