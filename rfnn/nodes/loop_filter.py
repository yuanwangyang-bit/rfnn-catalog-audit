"""Passive loop-filter nodes (M1: 2nd order, M5: 3rd / 4th order).

The 2nd-order passive Type-II charge-pump loop filter:

    CP output (Vctrl) ----+----[ R ]----[C2]---+
                          |                    |
                         [C1]                 GND
                          |
                         GND

* ``R + C2`` (large ``C2``): integrating lead branch - this is where the loop
  charge is stored; ``C2`` is typically tens of nF.
* ``C1`` (small): high-frequency / spur-rejection bypass directly at the CP
  output; typically a few nF or less.

The trans-impedance ``Z(s) = V_ctrl / I_cp`` evaluates to

    Z(s) = (1 + s R C2) / [ s (C1 + C2) (1 + s R (C1*C2 / (C1+C2))) ]

so the stabilising zero sits at ``omega_z = 1/(R*C2)`` and the 3rd pole at
``omega_p = (C1+C2)/(R*C1*C2)``. Their ratio simplifies to

    omega_p / omega_z = 1 + C2/C1

so we want ``C2 >> C1`` to push the pole well above the zero (typically a
ratio of 5-30).

This node is differentiable end-to-end via ``torch.complex64`` arithmetic.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject


class LoopFilter2(RFNode):
    """Type-II 2nd-order passive loop filter (R, C1, C2).

    * ``C1`` is the *small* high-frequency bypass at the CP output.
    * ``C2`` is the *large* integration capacitor in series with R.
    * Pole-to-zero ratio is ``1 + C2/C1`` (see module docstring).

    Component values are stored as raw parameters and mapped to physical ranges
    via :meth:`RFNode.soft_bound_log`. Defaults give ~50-100 kHz loop bandwidth
    when paired with K_phi=5 mA, K_vco=40 MHz/V, N=96 (ADF4351-like).
    """

    R_RANGE = (10.0, 1.0e6)        # Ohm: 10 .. 1 M
    C_RANGE = (1.0e-12, 1.0e-5)    # F:   1 pF .. 10 uF

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="LoopFilter2",
        category="loop_filter",
        description="Type-II 2nd-order passive loop filter (R, C1, C2).",
        ports=[
            PortSpec("i_cp", "control", "in", "Charge-pump current"),
            PortSpec("z_jw", "impedance", "out", "Trans-impedance Z(j蠅)"),
        ],
        params=[
            ParamSpec("R", "Ohm", 10.0, 1.0e6, 5.6e3, log_scale=True,
                      description="series resistor R (lead)"),
            ParamSpec("C1", "F", 1.0e-12, 1.0e-5, 1.5e-9, log_scale=True,
                      description="small HF bypass cap"),
            ParamSpec("C2", "F", 1.0e-12, 1.0e-5, 27.0e-9, log_scale=True,
                      description="large integration cap"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        r_init: float = 5.6e3,
        c1_init: float = 1.5e-9,    # small HF bypass cap
        c2_init: float = 27.0e-9,   # large integration cap
    ) -> None:
        super().__init__()
        self.raw_r = nn.Parameter(self._init(batch, r_init, *self.R_RANGE))
        self.raw_c1 = nn.Parameter(self._init(batch, c1_init, *self.C_RANGE))
        self.raw_c2 = nn.Parameter(self._init(batch, c2_init, *self.C_RANGE))

    @staticmethod
    def _init(batch: int, val: float, lo: float, hi: float) -> torch.Tensor:
        import math
        frac = (math.log10(val) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        frac = max(min(frac, 0.999), 0.001)
        p = torch.logit(torch.tensor(frac))
        return p.expand(batch).clone()

    # -------------------------------------------------------------- properties

    @property
    def R(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_r, *self.R_RANGE)

    @property
    def C1(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_c1, *self.C_RANGE)

    @property
    def C2(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_c2, *self.C_RANGE)

    @property
    def r_thermal(self) -> torch.Tensor:
        """Resistor used for the 4 k T R thermal-noise term."""
        return self.R

    # --------------------------------------------------------- transfer fn

    def impedance(self, omega: torch.Tensor) -> torch.Tensor:
        """Compute ``Z(j omega)`` as a complex ``[B, F]`` tensor (Ohm).

        Implements

            Z(s) = (1 + s R C2) / [ s (C1 + C2) (1 + s R (C1*C2/(C1+C2))) ]

        Parameters
        ----------
        omega:
            Angular-frequency grid ``[F]`` in rad/s.
        """
        s = (1j * omega).to(torch.complex64).unsqueeze(0)         # [1, F]
        R = self.R.to(torch.float32).unsqueeze(-1).to(torch.complex64)
        C1 = self.C1.to(torch.float32).unsqueeze(-1).to(torch.complex64)
        C2 = self.C2.to(torch.float32).unsqueeze(-1).to(torch.complex64)

        # zero time constant: tau2 = R * C2 (lead from the small series cap)
        tau2 = R * C2
        # 3rd pole time constant: R times parallel combination of C1, C2
        tau1 = R * C1 * C2 / (C1 + C2)

        num = 1.0 + s * tau2
        den = s * (C1 + C2) * (1.0 + s * tau1)
        return num / den

    # ---------------------------------------------------------------- API

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        # Stand-alone "forward" of the LF doesn't really make sense in the PLL
        # topology - the IntegerNPLL combiner queries .impedance() directly.
        # We return the input unchanged for nn.Sequential compatibility.
        return spec

    def physical_loss(self) -> torch.Tensor:
        # For Type-II passive LF stability we want C2 >> C1 (sets pole/zero
        # ratio = 1 + C2/C1). Typical designs have C2/C1 in [3, 30]; outside
        # that range we issue a soft penalty so the search keeps the loop
        # well-damped.
        ratio = self.C2 / self.C1
        too_small = torch.relu(2.0 - ratio)
        too_large = torch.relu(ratio - 50.0)
        return (too_small ** 2 + (too_large / 50.0) ** 2).mean()


class LoopFilter3(LoopFilter2):
    """Type-II 3rd-order passive loop filter (R, C1, C2 + R3, C3).

    Adds a single R3-C3 RC stage in series with the LF2 output. Under the
    standard Banerjee/ADIsim assumption that R3-C3 presents negligible
    loading on the LF2 stage (i.e. ``Z_R3C3 >> Z_C2`` in the band of
    interest), the trans-impedance multiplies cleanly:

        Z_3(s) = Z_2(s) / (1 + s R3 C3)

    giving an extra +20 dB/dec rolloff above ``omega_3 = 1/(R3 C3)``. This
    is exactly what's needed to suppress out-of-band MASH-N quantization
    noise that the M3 demo couldn't reach with a 2nd-order LF.

    Defaults are tuned for ADF4351-class boards (BW ~ 30 kHz, PM ~ 50 deg).
    """

    R3_RANGE = (10.0, 1.0e6)
    C3_RANGE = (1.0e-12, 1.0e-5)

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="LoopFilter3",
        category="loop_filter",
        description="Type-II 3rd-order passive LF (LF2 + R3-C3 stage).",
        ports=[
            PortSpec("i_cp", "control", "in", "Charge-pump current"),
            PortSpec("z_jw", "impedance", "out", "Trans-impedance Z(j蠅)"),
        ],
        params=[
            ParamSpec("R", "Ohm", 10.0, 1.0e6, 5.6e3, log_scale=True),
            ParamSpec("C1", "F", 1.0e-12, 1.0e-5, 1.5e-9, log_scale=True),
            ParamSpec("C2", "F", 1.0e-12, 1.0e-5, 27.0e-9, log_scale=True),
            ParamSpec("R3", "Ohm", 10.0, 1.0e6, 22.0e3, log_scale=True),
            ParamSpec("C3", "F", 1.0e-12, 1.0e-5, 27.0e-12, log_scale=True),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        r_init: float = 5.6e3,
        c1_init: float = 1.5e-9,
        c2_init: float = 27.0e-9,
        r3_init: float = 22.0e3,
        c3_init: float = 27.0e-12,
    ) -> None:
        super().__init__(batch=batch, r_init=r_init, c1_init=c1_init, c2_init=c2_init)
        self.raw_r3 = nn.Parameter(self._init(batch, r3_init, *self.R3_RANGE))
        self.raw_c3 = nn.Parameter(self._init(batch, c3_init, *self.C3_RANGE))

    @property
    def R3(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_r3, *self.R3_RANGE)

    @property
    def C3(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_c3, *self.C3_RANGE)

    @property
    def r_thermal(self) -> torch.Tensor:
        # Both R and R3 contribute thermal noise to the control line; we
        # add their power contributions (4 k T R) by returning R+R3 as the
        # effective resistance for noise-budget accounting.
        return self.R + self.R3

    def impedance(self, omega: torch.Tensor) -> torch.Tensor:
        Z2 = super().impedance(omega)                                # [B, F]
        s = (1j * omega).to(torch.complex64).unsqueeze(0)            # [1, F]
        R3 = self.R3.to(torch.float32).unsqueeze(-1).to(torch.complex64)
        C3 = self.C3.to(torch.float32).unsqueeze(-1).to(torch.complex64)
        return Z2 / (1.0 + s * R3 * C3)

    def physical_loss(self) -> torch.Tensor:
        base = super().physical_loss()
        # We want omega_3 (= 1/(R3 C3)) to sit a decade or so above the loop
        # bandwidth so it adds rolloff without eating phase margin. Anchor it
        # to a "safe" range relative to the LF2 zero (omega_zero = 1/(R C2)).
        omega_zero = 1.0 / (self.R * self.C2).clamp_min(1e-30)
        omega_3 = 1.0 / (self.R3 * self.C3).clamp_min(1e-30)
        # Penalize if omega_3 / omega_zero falls outside [3, 300].
        ratio = omega_3 / omega_zero.clamp_min(1e-30)
        too_close = torch.relu(3.0 - ratio)
        too_far = torch.relu(ratio - 300.0)
        return base + (too_close ** 2 + (too_far / 300.0) ** 2).mean()


class LoopFilter4(LoopFilter3):
    """Type-II 4th-order passive loop filter (LoopFilter3 + R4-C4).

        Z_4(s) = Z_3(s) / (1 + s R4 C4)

    Same loading approximation as :class:`LoopFilter3`. Used in commercial
    chips like the LMX2594 to suppress wideband sigma-delta noise below the
    -150 dBc/Hz noise floor at 10-100 MHz offset.
    """

    R4_RANGE = (10.0, 1.0e6)
    C4_RANGE = (1.0e-12, 1.0e-5)

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="LoopFilter4",
        category="loop_filter",
        description="Type-II 4th-order passive LF (LF3 + R4-C4 stage).",
        ports=[
            PortSpec("i_cp", "control", "in", "Charge-pump current"),
            PortSpec("z_jw", "impedance", "out", "Trans-impedance Z(j蠅)"),
        ],
        params=[
            ParamSpec("R", "Ohm", 10.0, 1.0e6, 5.6e3, log_scale=True),
            ParamSpec("C1", "F", 1.0e-12, 1.0e-5, 1.5e-9, log_scale=True),
            ParamSpec("C2", "F", 1.0e-12, 1.0e-5, 27.0e-9, log_scale=True),
            ParamSpec("R3", "Ohm", 10.0, 1.0e6, 22.0e3, log_scale=True),
            ParamSpec("C3", "F", 1.0e-12, 1.0e-5, 27.0e-12, log_scale=True),
            ParamSpec("R4", "Ohm", 10.0, 1.0e6, 22.0e3, log_scale=True),
            ParamSpec("C4", "F", 1.0e-12, 1.0e-5, 8.2e-12, log_scale=True),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        r_init: float = 5.6e3,
        c1_init: float = 1.5e-9,
        c2_init: float = 27.0e-9,
        r3_init: float = 22.0e3,
        c3_init: float = 27.0e-12,
        r4_init: float = 22.0e3,
        c4_init: float = 8.2e-12,
    ) -> None:
        super().__init__(
            batch=batch, r_init=r_init, c1_init=c1_init, c2_init=c2_init,
            r3_init=r3_init, c3_init=c3_init,
        )
        self.raw_r4 = nn.Parameter(self._init(batch, r4_init, *self.R4_RANGE))
        self.raw_c4 = nn.Parameter(self._init(batch, c4_init, *self.C4_RANGE))

    @property
    def R4(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_r4, *self.R4_RANGE)

    @property
    def C4(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_c4, *self.C4_RANGE)

    @property
    def r_thermal(self) -> torch.Tensor:
        return self.R + self.R3 + self.R4

    def impedance(self, omega: torch.Tensor) -> torch.Tensor:
        Z3 = super().impedance(omega)
        s = (1j * omega).to(torch.complex64).unsqueeze(0)
        R4 = self.R4.to(torch.float32).unsqueeze(-1).to(torch.complex64)
        C4 = self.C4.to(torch.float32).unsqueeze(-1).to(torch.complex64)
        return Z3 / (1.0 + s * R4 * C4)

    def physical_loss(self) -> torch.Tensor:
        base = super().physical_loss()
        omega_3 = 1.0 / (self.R3 * self.C3).clamp_min(1e-30)
        omega_4 = 1.0 / (self.R4 * self.C4).clamp_min(1e-30)
        # omega_4 should sit above omega_3 (further out) by at most ~10x so
        # it doesn't eat extra phase margin near the crossover.
        ratio = omega_4 / omega_3.clamp_min(1e-30)
        too_low = torch.relu(0.5 - ratio)
        too_high = torch.relu(ratio - 30.0)
        return base + (too_low ** 2 + (too_high / 30.0) ** 2).mean()
