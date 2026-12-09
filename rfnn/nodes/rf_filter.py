"""Generic RF filter (BPF / LPF, Butterworth or Chebyshev-I).

A filter in the noise-graph sense applies a frequency-dependent transfer
``|H(f)|^2`` to the **offset** axis of a :class:`SpectrumObject`. For
narrow-band BPFs centred on the carrier, the relevant response is the
low-pass equivalent ``|H_LP(f_offset)|^2``; for true LPFs the response
is the same. Either way the optimiser treats the filter as a knob that
shapes far-out PN.

Two prototypes are supported:

* **Butterworth** - maximally flat, no ripple. ``|H|^2 = 1 / (1 + x^(2N))``
  with ``x = f / f_3dB``.
* **Chebyshev-I** - equiripple in the passband (``ripple_db`` controls the
  amplitude). ``|H|^2 = 1 / (1 + eps^2 * T_N(x)^2)``
  with ``eps^2 = 10^(ripple/10) - 1``.

Insertion loss (``il_db``) drops the carrier level uniformly; in PN
ratio terms ``L(f)`` is unchanged because both signal and noise drop
equally - we model only the *thermal* noise floor added by a lossy
filter (``kT * (NF_filter)``, with ``NF_filter = il_db`` for a passive
matched lossy element).
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject

_KT_DBM_PER_HZ = -174.0


def _chebyshev_T(n: int, x: torch.Tensor) -> torch.Tensor:
    """Chebyshev polynomial of the first kind, order n, evaluated at x."""
    # Stable recurrence: T_0 = 1, T_1 = x, T_{n+1} = 2 x T_n - T_{n-1}.
    if n == 0:
        return torch.ones_like(x)
    if n == 1:
        return x
    Tnm1 = torch.ones_like(x)
    Tn = x
    for _ in range(2, n + 1):
        Tnp1 = 2.0 * x * Tn - Tnm1
        Tnm1 = Tn
        Tn = Tnp1
    return Tn


class RFFilter(RFNode):
    """Lumped-equivalent BPF / LPF (Butterworth or Chebyshev-I).

    The ``filter_type`` integer encoding lets the M5/M11 search treat
    BPF vs LPF as just another categorical knob:

    * 0 = LPF
    * 1 = BPF (lowpass-equivalent — narrow-band approximation)

    The ``prototype`` integer:

    * 0 = Butterworth
    * 1 = Chebyshev-I
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="RFFilter",
        category="filter",
        description=(
            "Generic LPF/BPF (Butterworth or Chebyshev-I) shaping the offset "
            "PN response, with insertion-loss thermal noise floor."
        ),
        ports=[
            PortSpec("rf_in",  "spectrum", "in",  "Input spectrum"),
            PortSpec("rf_out", "spectrum", "out", "Filtered spectrum"),
        ],
        params=[
            ParamSpec("filter_type",  "1",  0.0,    1.0,   0.0,
                      integer=True, description="0=LPF, 1=BPF (lowpass-equiv)"),
            ParamSpec("prototype",    "1",  0.0,    1.0,   0.0,
                      integer=True, description="0=Butterworth, 1=Chebyshev-I"),
            ParamSpec("order",        "1",  1.0,   12.0,   3.0,
                      integer=True, description="Filter order"),
            ParamSpec("f_3db_hz",     "Hz", 1.0e3, 1.0e10, 1.0e6,
                      log_scale=True, description="3 dB cutoff (LPF) / half-BW (BPF)"),
            ParamSpec("il_db",        "dB", 0.0,   20.0,   1.5,
                      description="In-band insertion loss"),
            ParamSpec("ripple_db",    "dB", 0.001, 3.0,    0.1,
                      description="Cheby-I passband ripple (ignored for Butterworth)"),
            ParamSpec("p_sig_in_dbm", "dBm", -80.0, 20.0, -10.0,
                      description="Input signal level (for thermal floor calc)"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        filter_type: int = 0,
        prototype: int = 0,
        order: int = 3,
        f_3db_hz: float = 1.0e6,
        il_db: float = 1.5,
        ripple_db: float = 0.1,
        p_sig_in_dbm: float = -10.0,
    ) -> None:
        super().__init__()
        if int(filter_type) not in (0, 1):
            raise ValueError(f"filter_type must be 0(LPF) or 1(BPF), got {filter_type}")
        if int(prototype) not in (0, 1):
            raise ValueError(f"prototype must be 0(Butter) or 1(Cheby1), got {prototype}")
        if int(order) < 1 or int(order) > 12:
            raise ValueError(f"order must be in [1, 12], got {order}")
        self.filter_type = int(filter_type)
        self.prototype = int(prototype)
        self.order = int(order)

        self.raw_f3db   = nn.Parameter(self._init_log(batch, f_3db_hz, 1.0e3, 1.0e10))
        self.raw_il     = nn.Parameter(self._init_lin(batch, il_db,    0.0,   20.0))
        self.raw_ripple = nn.Parameter(self._init_log(batch, ripple_db, 0.001, 3.0))
        self.raw_psig   = nn.Parameter(self._init_lin(batch, p_sig_in_dbm, -80.0, 20.0))

    @staticmethod
    def _init_log(batch: int, v: float, lo: float, hi: float) -> torch.Tensor:
        log_v, log_lo, log_hi = math.log10(v), math.log10(lo), math.log10(hi)
        frac = max(min((log_v - log_lo) / (log_hi - log_lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    @staticmethod
    def _init_lin(batch: int, v: float, lo: float, hi: float) -> torch.Tensor:
        frac = max(min((v - lo) / (hi - lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    # ------------------------------------------------------------ properties

    @property
    def f_3db_hz(self)     -> torch.Tensor: return self.soft_bound_log(self.raw_f3db,   1.0e3, 1.0e10)
    @property
    def il_db(self)        -> torch.Tensor: return self.soft_bound(self.raw_il,         0.0,   20.0)
    @property
    def ripple_db(self)    -> torch.Tensor: return self.soft_bound_log(self.raw_ripple, 0.001, 3.0)
    @property
    def p_sig_in_dbm(self) -> torch.Tensor: return self.soft_bound(self.raw_psig,     -80.0,  20.0)

    def get_param_value(self, name: str) -> float:
        if name == "filter_type":
            return float(self.filter_type)
        if name == "prototype":
            return float(self.prototype)
        if name == "order":
            return float(self.order)
        return super().get_param_value(name)

    # ------------------------------------------------------------ physics

    def magnitude_squared(self, offsets: torch.Tensor) -> torch.Tensor:
        """Return ``|H(f_offset)|^2`` ``[B, F]`` for the lowpass-equivalent.

        Both LPF and BPF (narrow-band) collapse to the same lowpass
        envelope on the offset axis — the BPF type flag is reserved for
        downstream displays (the GUI draws different symbols).
        """
        f3db = self.f_3db_hz.unsqueeze(-1)                              # [B, 1]
        x = offsets.unsqueeze(0).abs() / f3db                           # [B, F]
        if self.prototype == 0:                                         # Butterworth
            return 1.0 / (1.0 + x.pow(2 * self.order))
        # Chebyshev-I: ripple sets eps^2.
        eps2 = (torch.pow(torch.tensor(10.0, device=x.device, dtype=x.dtype),
                          self.ripple_db / 10.0) - 1.0).unsqueeze(-1)   # [B, 1]
        T = _chebyshev_T(self.order, x)                                 # [B, F]
        return 1.0 / (1.0 + eps2 * T.pow(2))

    def thermal_floor_lin(self) -> torch.Tensor:
        """Thermal noise floor ``[B]`` linear 1/Hz contributed by the IL.

        A lossy passive filter has ``NF = IL`` (matched at 290 K), so it
        adds ``L_th = kT * IL / P_sig`` PN floor.
        """
        floor_dbc = _KT_DBM_PER_HZ + self.il_db - self.p_sig_in_dbm     # [B]
        return torch.pow(torch.tensor(10.0, device=floor_dbc.device,
                                      dtype=floor_dbc.dtype), floor_dbc / 10.0)

    # ------------------------------------------------------------ forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Apply ``|H|^2`` to the input PN and add the thermal floor.

        Spurs are *also* filtered (same |H|^2 weighting on the spur
        power axis) — this is the whole point of inserting a clean-up
        BPF after a multiplier or DDS.
        """
        H2 = self.magnitude_squared(spec.offsets)                       # [B, F]
        floor = self.thermal_floor_lin().unsqueeze(-1)                  # [B, 1]
        L_out = spec.L_lin * H2 + floor
        # Filter spurs the same way (per-bin element-wise weighting).
        spurs_out = spec.spurs * H2 if spec.spurs is not None else None
        from dataclasses import replace
        return replace(spec, L_lin=L_out,
                       spurs=spurs_out if spurs_out is not None else spec.spurs)

    def physical_loss(self) -> torch.Tensor:
        """No hard constraints: ranges already enforced by soft bounds."""
        return torch.zeros((), device=self.raw_il.device, dtype=self.raw_il.dtype)
