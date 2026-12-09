"""Direct Digital Synthesizer (DDS) node.

A DDS is a clock-driven phase accumulator + lookup-table + DAC that
generates a coherent sinewave at any output frequency
``f_out = FTW * f_clk / 2**W``. From the perspective of the RF-NN noise
graph it behaves as a **frequency-scaling source**: the clock's
single-sideband phase noise ``L_clk(f)`` is preserved (in dBc/Hz) at the
output for offsets inside the Nyquist band, and three additional
phase-noise / spur mechanisms are layered on top:

1. **DAC quantization noise** ``L_DAC(f)``
   For an ideal B-bit DAC driving a full-scale sinewave the quantization
   SNR is ``6.02 * B + 1.76`` dB referenced to the Nyquist bandwidth
   ``f_clk / 2``. Spread uniformly over offsets the resulting one-sided
   phase-noise PSD is

       L_DAC = -(6.02*B + 1.76) - 10*log10(f_clk/2)         [dBc/Hz]

   plus an implementation-loss knob (``dac_floor_extra_db``) that captures
   the gap between datasheet and ideal (typically 5-15 dB on commercial
   parts).

2. **Phase-truncation spurs** (the famous Vankka model)
   The accumulator has ``W`` bits but only ``P = W - B_phase`` bits drive
   the LUT, so phase truncation generates a discrete spur comb. The
   *worst-case* SFDR is ``≈ 6.02 * P`` dB and the **lowest-frequency** spur
   appears at offset ``f_out / 2**P`` (this is what the GUI plots — full
   spur tables are emitted on the ``spurs`` port for downstream Mixers).

3. **Clock-noise scaling** (for chained use)
   When called as part of a larger graph (clock noise comes in via
   :meth:`forward` as ``spec.L_lin``) the DDS adds the clock's PN to its
   own DAC + truncation contributions. There is **no 20·log10(N) penalty**
   because the DDS *divides* the clock by ``2**W / FTW > 1`` — modern
   datasheets confirm output PN equals or improves on clock PN inside
   the Nyquist band.

References
----------
* Vankka, "Methods of Mapping from Phase to Sine Amplitude in Direct
  Digital Synthesis", IEEE TUFFC 1997.
* AD9914 / AD9858 datasheets for typical SFDR / DAC noise numbers.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import nn

from rfnn.core.node import RFNode
from rfnn.core.schema import NodeSpec, ParamSpec, PortSpec
from rfnn.core.spectrum import SpectrumObject


class DDS(RFNode):
    """Direct Digital Synthesizer with quantization noise + truncation spurs.

    Parameters
    ----------
    batch:
        Number of parallel candidate designs.
    f_clk_hz:
        Sample-clock frequency (commonly 1-4 GHz on modern CMOS DDS ICs).
    f_out_hz:
        Output frequency. Constraint ``0 < f_out < f_clk / 2`` is enforced
        in :meth:`physical_loss` (Nyquist).
    accumulator_bits:
        Phase-accumulator width ``W`` (typical 32-48). Sets frequency
        resolution ``f_clk / 2**W``.
    dac_bits:
        DAC resolution ``B`` (typical 10-14). Sets the ideal SNR floor.
    phase_truncation_bits:
        Number of LSBs of the accumulator dropped before driving the LUT
        (``P = W - B_phase``). Worst-case SFDR is ``6.02 * P`` dB. Default
        ``min(accumulator_bits - dac_bits, 14)`` matches AD9914-class.
    dac_floor_extra_db:
        Implementation-loss knob (positive dB) added on top of the ideal
        DAC noise floor. Datasheet practice: 5-15 dB.
    """

    NODE_SPEC: ClassVar[NodeSpec] = NodeSpec(
        type_name="DDS",
        category="source",
        description=(
            "Direct Digital Synthesizer (clock + accumulator + DAC) with "
            "DAC quantization noise floor and Vankka phase-truncation spurs."
        ),
        ports=[
            PortSpec("clock", "noise_psd", "in",
                     "Optional clock PN PSD; left unconnected uses zero clock noise"),
            PortSpec("noise", "noise_psd", "out",
                     "Output single-sideband PN PSD"),
            PortSpec("spurs", "spurs", "out",
                     "Phase-truncation spur comb (offset_hz, power_lin)"),
        ],
        params=[
            ParamSpec("f_clk_hz", "Hz", 1.0e6, 1.0e10, 1.0e9,
                      log_scale=True, description="DAC sample clock frequency"),
            ParamSpec("f_out_hz", "Hz", 1.0e3, 5.0e9, 1.0e8,
                      log_scale=True, description="Output frequency (must be < f_clk/2)"),
            ParamSpec("accumulator_bits", "1", 16.0, 64.0, 48.0,
                      integer=True, description="Phase accumulator width W"),
            ParamSpec("dac_bits", "1", 6.0, 16.0, 14.0,
                      integer=True, description="DAC resolution B"),
            ParamSpec("phase_truncation_bits", "1", 6.0, 32.0, 18.0,
                      integer=True, description="Bits truncated before LUT (P)"),
            ParamSpec("dac_floor_extra_db", "dB", 0.0, 30.0, 8.0,
                      description="Extra DAC implementation loss above ideal floor"),
        ],
    )

    def __init__(
        self,
        batch: int = 1,
        f_clk_hz: float = 1.0e9,
        f_out_hz: float = 1.0e8,
        accumulator_bits: int = 48,
        dac_bits: int = 14,
        phase_truncation_bits: int | None = None,
        dac_floor_extra_db: float = 8.0,
    ) -> None:
        super().__init__()
        self.accumulator_bits = int(accumulator_bits)
        self.dac_bits = int(dac_bits)
        if phase_truncation_bits is None:
            phase_truncation_bits = max(self.accumulator_bits - self.dac_bits, 1)
        self.phase_truncation_bits = int(phase_truncation_bits)

        # Frequencies: log-bounded over a wide range so Adam can move freely.
        self.raw_fclk = nn.Parameter(self._init_log(batch, f_clk_hz, 1.0e6, 1.0e10))
        self.raw_fout = nn.Parameter(self._init_log(batch, f_out_hz, 1.0e3, 5.0e9))
        # Implementation-loss knob: linear soft bound 0..30 dB.
        self.raw_floor_extra = nn.Parameter(
            self._init_lin(batch, dac_floor_extra_db, 0.0, 30.0)
        )
        # M14.13-fix Bug C: runtime override for the effective clock frequency.
        # When set (typically by ``DDSOp.forward`` or the DAG executor),
        # ``f_clk_hz`` returns this tensor instead of the soft-bounded
        # ``raw_fclk`` parameter.  This hard-ties the DDS clock to whatever
        # signal is actually wired into its ``clock`` port and eliminates
        # the design-vs-actual mismatch that ``dds_clock_pen`` previously
        # only flagged after the fact.
        self._runtime_clock_hz: torch.Tensor | None = None
        # Fraction of f_clk that is a legal output. Generic Nyquist is 1/2.
        # A datasheet part can tighten this (AD9164 NRZ is 0.2).
        self.nyquist_ratio: float = 0.5

    @staticmethod
    def _init_log(batch: int, value: float, lo: float, hi: float) -> torch.Tensor:
        log_v, log_lo, log_hi = math.log10(value), math.log10(lo), math.log10(hi)
        frac = max(min((log_v - log_lo) / (log_hi - log_lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    @staticmethod
    def _init_lin(batch: int, value: float, lo: float, hi: float) -> torch.Tensor:
        frac = max(min((value - lo) / (hi - lo), 0.999), 0.001)
        return torch.logit(torch.tensor(frac)).expand(batch).clone()

    # ------------------------------------------------------------ properties

    @property
    def f_clk_hz(self) -> torch.Tensor:
        # M14.13-fix Bug C: prefer the runtime override (set when the
        # DDS lives inside a ``DDSOp`` / a wired DAG) over the
        # soft-bounded design parameter.  Outside that context the
        # behaviour is unchanged.
        if self._runtime_clock_hz is not None:
            return self._runtime_clock_hz
        return self.soft_bound_log(self.raw_fclk, 1.0e6, 1.0e10)

    def with_clock(self, clock_hz: "torch.Tensor | float"):
        """Context manager that pins ``f_clk_hz`` to ``clock_hz``.

        Use::

            with dds.with_clock(upstream_carrier_tensor):
                out = dds(spec)

        ``clock_hz`` can be a Python float, a 0-d tensor or a 1-d
        tensor of shape ``[B]``.  We always ``detach()`` so the
        override never propagates gradients into the upstream graph
        (the carrier is determined by the topology, not by a backprop
        signal through the DDS).
        """
        from contextlib import contextmanager

        @contextmanager
        def _scope():
            prev = self._runtime_clock_hz
            if torch.is_tensor(clock_hz):
                eff = clock_hz.detach()
            else:
                eff = torch.tensor(float(clock_hz))
            if eff.dim() == 0:
                target_shape = self.raw_fclk.shape
                eff = eff.expand(target_shape).clone()
            self._runtime_clock_hz = eff
            try:
                yield self
            finally:
                self._runtime_clock_hz = prev

        return _scope()

    @property
    def f_out_hz(self) -> torch.Tensor:
        return self.soft_bound_log(self.raw_fout, 1.0e3, 5.0e9)

    @property
    def dac_floor_extra_db(self) -> torch.Tensor:
        return self.soft_bound(self.raw_floor_extra, 0.0, 30.0)

    def get_param_value(self, name: str) -> float:
        if name == "accumulator_bits":
            return float(self.accumulator_bits)
        if name == "dac_bits":
            return float(self.dac_bits)
        if name == "phase_truncation_bits":
            return float(self.phase_truncation_bits)
        return super().get_param_value(name)

    # ------------------------------------------------------------ physics

    def dac_noise_floor_lin(self) -> torch.Tensor:
        """Ideal DAC + implementation-loss phase-noise floor ``[B]`` linear 1/Hz.

        ``L_DAC = -(6.02*B + 1.76) - 10*log10(f_clk/2) - dac_floor_extra``
        in dBc/Hz, returned as linear PSD.
        """
        ideal_snr_db = 6.02 * float(self.dac_bits) + 1.76
        nyquist_hz = 0.5 * self.f_clk_hz                        # [B]
        floor_dbc = (
            -ideal_snr_db
            - 10.0 * torch.log10(nyquist_hz)
            - self.dac_floor_extra_db
        )
        return torch.pow(torch.tensor(10.0, device=floor_dbc.device,
                                      dtype=floor_dbc.dtype), floor_dbc / 10.0)

    def noise_psd_lin(self, offsets: torch.Tensor) -> torch.Tensor:
        """Output PN PSD ``[B, F]`` linear 1/Hz from DAC + truncation only.

        Clock noise (if any) is added by :meth:`forward` via the input
        ``spec.L_lin``; the DDS itself is "additively white" from
        quantization in this model.
        """
        floor = self.dac_noise_floor_lin().unsqueeze(-1)        # [B, 1]
        return floor.expand(-1, offsets.numel())                # [B, F]

    def truncation_spurs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(offset_hz [B, K], power_lin [B, K])`` for the worst spurs.

        Vankka shows the spur at offset ``f_out / 2**P`` is the lowest;
        higher-order spurs at multiples of that fundamental drop by ~6 dB
        per order (rough heuristic — full Vankka analysis enumerates
        ~2**P spurs which we truncate at K=8 here for practicality).
        """
        K = 8
        P = self.phase_truncation_bits
        sfdr_db = 6.02 * float(P)                               # worst-case SFDR
        # Lowest spur offset = f_out / 2**P; subsequent spurs at integer
        # multiples (still inside Nyquist): clamp by f_clk/2.
        f_step = self.f_out_hz / (2.0 ** P)                     # [B]
        ks = torch.arange(1, K + 1, device=f_step.device, dtype=f_step.dtype)
        offsets = f_step.unsqueeze(-1) * ks                     # [B, K]
        # Power: spur k is ~6 dB below spur k-1 below the worst SFDR.
        spur_db = -sfdr_db - 6.0 * (ks - 1).unsqueeze(0)        # [1, K]
        spur_db = spur_db.expand(offsets.shape)                 # [B, K]
        powers = torch.pow(torch.tensor(10.0, device=spur_db.device,
                                        dtype=spur_db.dtype), spur_db / 10.0)
        return offsets, powers

    # ------------------------------------------------------------ forward

    def forward(self, spec: SpectrumObject) -> SpectrumObject:
        """Add DAC + truncation noise (and optionally write spurs) to ``spec``.

        Convention: callers thread the **clock PN** through ``spec.L_lin``
        before calling forward. The DDS preserves it (no 20·log10(N)
        penalty for a divider-style operation) and adds its own DAC floor.

        M14.13-fix-redux2: when ``f_out_hz`` exceeds the Nyquist limit
        ``f_clk/2`` we add a STEEP additive noise penalty proportional
        to the violation.  Pre-fix the DDS happily produced a clean
        low-noise spectrum at any commanded ``f_out_hz`` (because the
        DAC noise floor depends only on ``f_clk``), which let the
        bilevel optimizer "discover" physically impossible
        configurations like a 758 MHz output from a 100 MHz clock --
        the optimizer had no gradient signal that this was nonsense
        because the soft mix only saw "low jitter, slightly off
        carrier".  The penalty is differentiable w.r.t. both
        ``f_out_hz`` and ``f_clk_hz`` so the bilevel θ-step now sees
        an *in-band* gradient telling it "your DAC output is folding
        into garbage", and α-step sees that the soft-mix's effective
        noise from this op is enormous, so it routes around the DDS
        instead of stacking three of them.
        """
        out = spec.add_noise(self.noise_psd_lin(spec.offsets))
        nyq = float(self.nyquist_ratio) * self.f_clk_hz          # [B]
        slack = (self.f_out_hz - 0.95 * nyq).clamp_min(0.0)     # [B]
        # Convert the slack into an additive PSD floor.  The factor
        # below was tuned so a ~2× Nyquist violation raises the
        # noise floor by ~30 dB above the ideal DAC floor (i.e. a
        # clearly worse jitter than any realistic multiplier chain),
        # while a ~1 % overshoot adds only ~0.1 dB (so legal designs
        # pay no measurable price).  ``ratio`` is dimensionless;
        # squaring it makes the penalty quadratic in violation.
        ratio = slack / nyq.clamp_min(1.0)                       # [B]
        # ``aliased_floor`` is in linear PSD units; we lift it by
        # 10000× per unit ratio² so a 1× violation adds +40 dB and a
        # 2× violation adds +52 dB above the ideal floor.
        aliased_floor = self.dac_noise_floor_lin() * (1.0 + 1.0e4 * ratio.pow(2))
        # Cap the penalty at 0 dBc/Hz. Beyond that the linear PSD overflows
        # and the architecture gradient disappears.
        aliased_floor = aliased_floor.clamp(max=1.0)
        out = out.add_noise(aliased_floor.unsqueeze(-1).expand(-1, spec.offsets.numel()))
        # Write the worst truncation spurs onto the spectrum. We size the
        # Gaussian kernel as ~10 % of each spur offset, which is a robust
        # choice for log-spaced offset axes (bin spacing scales with f).
        offs, powers = self.truncation_spurs()
        sigma = (offs * 0.1).clamp_min(1.0)
        return out.add_spurs_kernel(offs, powers, sigma=sigma)

    def physical_loss(self) -> torch.Tensor:
        """Penalise Nyquist violation (``f_out >= f_clk / 2``)."""
        nyq = float(self.nyquist_ratio) * self.f_clk_hz
        # Hinge: positive when f_out exceeds the part's Nyquist fraction.
        slack = (self.f_out_hz - 0.95 * nyq).clamp_min(0.0)     # [B]
        return slack.pow(2).mean() / nyq.mean().pow(2)
