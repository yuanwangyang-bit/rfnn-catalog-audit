"""Family simulators for M12 differentiable graph-level architecture search.

Each :class:`FamilySimulator` is a thin :class:`torch.nn.Module` wrapper
that turns one of the M11 macro topology families into a
differentiable, gradient-flowing function

    forward(offsets_hz: Tensor[F]) -> SpectrumObject

with **all RF leaf parameters exposed as** ``nn.Parameter`` so the outer
:class:`MacroSuperNet` can run a bilevel optimisation (θ on leaf params,
α on family logits) without first materialising a JSON ``FlowGraph`` and
re-evaluating it through the M10 dispatcher.

Five families are supported, mirroring M11:

* :class:`PLLFamilySim`            -- wraps M5 :class:`PLLSuperNet`
* :class:`DDSChainFamilySim`       -- XO -> DDS -> BPF -> Amp
* :class:`HeterodyneFamilySim`     -- XO + multiplier (LO) + DDS (IF) -> Mixer
* :class:`PhasedArrayFamilySim`    -- XO -> ×N -> BPF -> PS -> Amp
* :class:`RefDistFamilySim`        -- XO -> 1:N buffer -> Amp

Each simulator also exposes :meth:`to_flow_graph` so once training is
done, the optimised leaf parameters can be baked back into a M11-style
:class:`FlowGraph` ready for the GUI / BOM / downstream evaluator.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import nn

from rfnn.core.spectrum import SpectrumObject
from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance, supernet_to_flow_graph
from rfnn.nodes.amplifier import RFAmplifier
from rfnn.nodes.dds import DDS
from rfnn.nodes.distribution import ReferenceDistribution
from rfnn.nodes.mixer import Mixer
from rfnn.nodes.multiplier import FrequencyMultiplier
from rfnn.nodes.phase_shifter import PhaseShifter
from rfnn.nodes.reference import ReferenceOscillator
from rfnn.nodes.rf_filter import RFFilter
from rfnn.search.supernet import PLLSuperNet

# ============================================================ helpers


def _empty_spectrum(
    offsets_hz: torch.Tensor, f_center_hz: float, batch: int = 1,
) -> SpectrumObject:
    """SpectrumObject seeded with zeros (used by source-style simulators)."""
    F = offsets_hz.numel()
    return SpectrumObject(
        f_center=torch.full((batch,), float(f_center_hz),
                            device=offsets_hz.device, dtype=offsets_hz.dtype),
        offsets=offsets_hz,
        L_lin=torch.zeros(batch, F, device=offsets_hz.device,
                          dtype=offsets_hz.dtype),
        spurs=torch.zeros(batch, F, device=offsets_hz.device,
                          dtype=offsets_hz.dtype),
    )


def _params(node: nn.Module, *, carrier_hz: float | None = None) -> dict[str, float]:
    """Round-trip a node's current leaf params through ``to_dict``.

    Optionally inject the GUI-only ``_carrier_hz`` hint for source nodes.
    """
    out = dict(node.to_dict()["params"])
    if carrier_hz is not None:
        out["_carrier_hz"] = float(carrier_hz)
    return out


# ============================================================ base


class FamilySimulator(nn.Module):
    """Common interface for all M12 family simulators.

    Subclasses MUST implement :meth:`forward` returning a
    :class:`SpectrumObject` whose ``f_center`` reflects the realised
    output carrier and whose ``L_lin`` is gradient-connected to all
    learnable parameters of the family.
    """

    family: str = "abstract"

    def __init__(self, f_carrier_hz: float, batch: int = 1) -> None:
        super().__init__()
        self.f_carrier_hz_target = float(f_carrier_hz)
        self.batch = int(batch)

    def forward(self, offsets_hz: torch.Tensor) -> SpectrumObject:  # noqa: D401
        raise NotImplementedError

    def to_flow_graph(self) -> FlowGraph:
        """Bake the *currently-trained* simulator back to a FlowGraph."""
        raise NotImplementedError

    @property
    def f_carrier_actual_hz(self) -> float:
        """Final carrier frequency the family will land on (post-discretisation)."""
        return self.f_carrier_hz_target


# ============================================================ PLL


class PLLFamilySim(FamilySimulator):
    """Wraps :class:`PLLSuperNet` so the macro super-net can mix it in."""

    family = "pll"

    def __init__(
        self,
        f_carrier_hz: float,
        f_pfd_hz: float = 25.0e6,
        n_int: int | None = None,
        batch: int = 1,
    ) -> None:
        super().__init__(f_carrier_hz, batch)
        self.f_pfd_hz = float(f_pfd_hz)
        if n_int is None:
            n_int = max(int(round(f_carrier_hz / f_pfd_hz)), 4)
        self.n_int = int(n_int)
        self.supernet = PLLSuperNet(
            batch=batch, f_carrier_hz=f_carrier_hz, f_pfd_hz=f_pfd_hz,
            n_int=n_int, k_frac=0, m_frac=4096,
        )

    def forward(
        self, offsets_hz: torch.Tensor, *, tau: float = 0.5,
    ) -> SpectrumObject:
        spec = _empty_spectrum(offsets_hz, self.f_carrier_hz_target, self.batch)
        return self.supernet(spec, tau=tau)

    def to_flow_graph(self) -> FlowGraph:
        with torch.no_grad():
            lf = int(self.supernet.lf_choices[int(self.supernet.alpha_lf.argmax())])
            mash = int(
                self.supernet.mash_choices[int(self.supernet.alpha_mash.argmax())]
            )
        return supernet_to_flow_graph(
            self.supernet, arch=(lf, mash),
            spec_meta={"source": "m12_macro", "family": "pll"},
        )


# ============================================================ DDS chain


class DDSChainFamilySim(FamilySimulator):
    """XO -> DDS -> BPF -> RF Amplifier (frequency-scaling source chain)."""

    family = "dds_chain"

    def __init__(
        self,
        f_carrier_hz: float,
        f_clk_hz: float | None = None,
        dac_bits: int = 14,
        batch: int = 1,
    ) -> None:
        super().__init__(f_carrier_hz, batch)
        if f_clk_hz is None:
            f_clk_hz = max(4.0 * f_carrier_hz, 1.0e9)
        self.f_clk_hz = float(f_clk_hz)
        self.dac_bits = int(dac_bits)
        self.xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-170.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0,
        )
        self.dds = DDS(
            batch=batch, f_clk_hz=f_clk_hz, f_out_hz=f_carrier_hz,
            accumulator_bits=48, dac_bits=dac_bits, phase_truncation_bits=18,
            dac_floor_extra_db=8.0,
        )
        self.bpf = RFFilter(
            batch=batch, filter_type=1, prototype=0, order=5,
            f_3db_hz=max(f_carrier_hz * 0.2, 1.0e6),
            il_db=1.5, ripple_db=0.1, p_sig_in_dbm=-10.0,
        )
        self.amp = RFAmplifier(
            batch=batch, gain_db=18.0, nf_db=3.5,
            iip3_dbm=25.0, p1db_dbm=10.0, p_sig_in_dbm=-10.0,
        )

    def forward(self, offsets_hz: torch.Tensor) -> SpectrumObject:
        spec_xo = _empty_spectrum(offsets_hz, self.f_clk_hz, self.batch)
        spec_clk = self.xo(spec_xo)
        # DDS preserves clock PN at f_out_hz (no 20*log10 penalty), then
        # adds DAC + truncation noise. We move f_center to f_out_hz first.
        spec_at_fout = replace(
            spec_clk,
            f_center=torch.full_like(spec_clk.f_center, self.f_carrier_hz_target),
        )
        spec = self.dds(spec_at_fout)
        spec = self.bpf(spec)
        spec = self.amp(spec)
        return spec

    def to_flow_graph(self) -> FlowGraph:
        nodes = [
            NodeInstance(id="xo",  type="ReferenceOscillator",
                         params=_params(self.xo, carrier_hz=self.f_clk_hz),
                         position=(0.0, 0.0)),
            NodeInstance(id="dds", type="DDS",
                         params=_params(self.dds, carrier_hz=self.f_carrier_hz_target),
                         position=(2.0, 0.0)),
            NodeInstance(id="bpf", type="RFFilter",
                         params=_params(self.bpf), position=(4.0, 0.0)),
            NodeInstance(id="amp", type="RFAmplifier",
                         params=_params(self.amp), position=(6.0, 0.0)),
        ]
        edges = [
            Edge("dds", "noise",  "bpf", "rf_in"),
            Edge("bpf", "rf_out", "amp", "rf_in"),
        ]
        return FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source": "m12_macro", "family": "dds_chain",
                "template": "dds_chain",
                "default_carrier_hz": float(self.f_carrier_hz_target),
                "output_node_id": "amp",
                "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
            },
        )


# ============================================================ Heterodyne


class HeterodyneFamilySim(FamilySimulator):
    """XO -> ×N (LO) + DDS (IF) -> Mixer -> output BPF.

    Carrier: ``f_out = |N * f_xo - f_if|``. We fix (N, f_if) at
    construction so the output lands on the user's target.
    """

    family = "heterodyne"

    def __init__(
        self,
        f_carrier_hz: float,
        f_xo_hz: float = 100.0e6,
        lo_mult_n: int = 24,
        f_if_hz: float = 100.0e6,
        batch: int = 1,
    ) -> None:
        super().__init__(f_carrier_hz, batch)
        self.f_xo_hz = float(f_xo_hz)
        self.lo_mult_n = int(lo_mult_n)
        self.f_if_hz = float(f_if_hz)
        self.f_lo_hz = float(lo_mult_n) * float(f_xo_hz)
        self._f_carrier_actual = abs(self.f_lo_hz - self.f_if_hz)

        self.xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-165.0, flicker_dbc_hz=-125.0,
            f_corner_hz=100.0,
        )
        self.mult = FrequencyMultiplier(
            batch=batch, multiplication_factor=lo_mult_n,
            additive_floor_dbc_hz=-150.0, harmonic_suppression_db=25.0,
            output_carrier_dbm=0.0,
        )
        self.bpf_lo = RFFilter(
            batch=batch, filter_type=1, prototype=0, order=5,
            f_3db_hz=max(self.f_lo_hz * 0.05, 1.0e6),
            il_db=2.0, ripple_db=0.1, p_sig_in_dbm=0.0,
        )
        self.dds_if = DDS(
            batch=batch, f_clk_hz=1.0e9, f_out_hz=f_if_hz,
            accumulator_bits=48, dac_bits=14, phase_truncation_bits=18,
            dac_floor_extra_db=8.0,
        )
        self.dds_xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-170.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0,
        )
        self.mixer = Mixer(
            batch=batch, m_max=3, n_max=3,
            base_loss_db=7.0, ip_db_per_order=18.0,
        )
        self.bpf_out = RFFilter(
            batch=batch, filter_type=1, prototype=1, order=7,
            f_3db_hz=max(self._f_carrier_actual * 0.05, 1.0e6),
            il_db=2.0, ripple_db=0.2, p_sig_in_dbm=-8.0,
        )

    @property
    def f_carrier_actual_hz(self) -> float:
        return self._f_carrier_actual

    def forward(self, offsets_hz: torch.Tensor) -> SpectrumObject:
        # LO branch: XO -> mult -> bpf_lo
        spec_lo = _empty_spectrum(offsets_hz, self.f_xo_hz, self.batch)
        spec_lo = self.xo(spec_lo)
        spec_lo = self.mult(spec_lo)            # f_center now N*f_xo
        spec_lo = self.bpf_lo(spec_lo)

        # IF branch: virtual clock -> DDS at f_if
        spec_if_clk = _empty_spectrum(offsets_hz, 1.0e9, self.batch)
        spec_if_clk = self.dds_xo(spec_if_clk)
        spec_if = replace(
            spec_if_clk,
            f_center=torch.full_like(spec_if_clk.f_center, self.f_if_hz),
        )
        spec_if = self.dds_if(spec_if)

        # Mixer combines noise; f_center = |f_LO - f_IF|.
        spec_mix = self.mixer.propagate_noise(spec_lo, spec_if, rf_level_dbm=-8.0)
        spec_out = self.bpf_out(spec_mix)
        return spec_out

    def to_flow_graph(self) -> FlowGraph:
        f_o = self._f_carrier_actual
        nodes = [
            NodeInstance(id="xo",   type="ReferenceOscillator",
                         params=_params(self.xo, carrier_hz=self.f_xo_hz),
                         position=(0.0, 1.0)),
            NodeInstance(id="mult", type="FrequencyMultiplier",
                         params=_params(self.mult), position=(2.0, 1.0)),
            NodeInstance(id="lo_bpf", type="RFFilter",
                         params=_params(self.bpf_lo), position=(4.0, 1.0)),
            NodeInstance(id="dds",  type="DDS",
                         params=_params(self.dds_if, carrier_hz=self.f_if_hz),
                         position=(2.0, -1.0)),
            NodeInstance(id="mixer", type="Mixer",
                         params=_params(self.mixer), position=(6.0, 0.0)),
            NodeInstance(id="out_bpf", type="RFFilter",
                         params=_params(self.bpf_out), position=(8.0, 0.0)),
        ]
        edges = [
            Edge("xo",      "noise",  "mult",    "rf_in"),
            Edge("mult",    "rf_out", "lo_bpf",  "rf_in"),
            Edge("lo_bpf",  "rf_out", "mixer",   "lo"),
            Edge("dds",     "noise",  "mixer",   "rf"),
            Edge("mixer",   "if_out", "out_bpf", "rf_in"),
        ]
        return FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source": "m12_macro", "family": "heterodyne",
                "template": "heterodyne_upconverter",
                "default_carrier_hz": float(f_o),
                "output_node_id": "out_bpf",
                "f_lo_hz": float(self.f_lo_hz),
                "f_if_hz": float(self.f_if_hz),
                "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
            },
        )


# ============================================================ Phased array


class PhasedArrayFamilySim(FamilySimulator):
    """XO -> ×N -> BPF -> PhaseShifter -> RF Amplifier."""

    family = "phased_array"

    def __init__(
        self,
        f_carrier_hz: float,
        f_xo_hz: float = 100.0e6,
        lo_mult_n: int = 24,
        ps_bits: int = 6,
        batch: int = 1,
    ) -> None:
        super().__init__(f_carrier_hz, batch)
        self.f_xo_hz = float(f_xo_hz)
        self.lo_mult_n = int(lo_mult_n)
        self.ps_bits = int(ps_bits)
        self._f_carrier_actual = float(lo_mult_n * f_xo_hz)

        self.xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-170.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0,
        )
        self.mult = FrequencyMultiplier(
            batch=batch, multiplication_factor=lo_mult_n,
            additive_floor_dbc_hz=-148.0, harmonic_suppression_db=22.0,
            output_carrier_dbm=0.0,
        )
        self.bpf = RFFilter(
            batch=batch, filter_type=1, prototype=0, order=5,
            f_3db_hz=max(self._f_carrier_actual * 0.04, 1.0e6),
            il_db=2.0, ripple_db=0.1, p_sig_in_dbm=-2.0,
        )
        self.ps = PhaseShifter(
            batch=batch, bits=ps_bits, insertion_loss_db=6.0,
            sigma_phi_rms_deg=3.0, f_update_hz=1.0e3, f_pedestal_bw_hz=1.0e4,
            p_sig_in_dbm=-4.0,
        )
        self.amp = RFAmplifier(
            batch=batch, gain_db=18.0, nf_db=4.5,
            iip3_dbm=28.0, p1db_dbm=18.0, p_sig_in_dbm=-10.0,
        )

    @property
    def f_carrier_actual_hz(self) -> float:
        return self._f_carrier_actual

    def forward(self, offsets_hz: torch.Tensor) -> SpectrumObject:
        spec = _empty_spectrum(offsets_hz, self.f_xo_hz, self.batch)
        spec = self.xo(spec)
        spec = self.mult(spec)
        spec = self.bpf(spec)
        spec = self.ps(spec)
        spec = self.amp(spec)
        return spec

    def to_flow_graph(self) -> FlowGraph:
        f_o = self._f_carrier_actual
        nodes = [
            NodeInstance(id="xo",   type="ReferenceOscillator",
                         params=_params(self.xo, carrier_hz=self.f_xo_hz),
                         position=(0.0, 0.0)),
            NodeInstance(id="mult", type="FrequencyMultiplier",
                         params=_params(self.mult), position=(2.0, 0.0)),
            NodeInstance(id="bpf",  type="RFFilter",
                         params=_params(self.bpf), position=(4.0, 0.0)),
            NodeInstance(id="ps",   type="PhaseShifter",
                         params=_params(self.ps), position=(6.0, 0.0)),
            NodeInstance(id="amp",  type="RFAmplifier",
                         params=_params(self.amp), position=(8.0, 0.0)),
        ]
        edges = [
            Edge("xo",   "noise",  "mult", "rf_in"),
            Edge("mult", "rf_out", "bpf",  "rf_in"),
            Edge("bpf",  "rf_out", "ps",   "rf_in"),
            Edge("ps",   "rf_out", "amp",  "rf_in"),
        ]
        return FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source": "m12_macro", "family": "phased_array",
                "template": "phased_array_element",
                "default_carrier_hz": float(f_o),
                "output_node_id": "amp",
                "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
            },
        )


# ============================================================ Reference dist


class RefDistFamilySim(FamilySimulator):
    """XO -> 1:N buffer -> RF Amplifier (low-frequency clean clock)."""

    family = "reference_distribution"

    def __init__(
        self,
        f_carrier_hz: float,
        num_outputs: int = 4,
        batch: int = 1,
    ) -> None:
        super().__init__(f_carrier_hz, batch)
        self.num_outputs = int(num_outputs)

        self.xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-170.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0,
        )
        self.distr = ReferenceDistribution(
            batch=batch, num_outputs=num_outputs,
            buffer_floor_dbc_hz=-160.0, isolation_db=80.0,
            fanout_penalty_db_per_octave=1.0,
        )
        self.amp = RFAmplifier(
            batch=batch, gain_db=12.0, nf_db=2.5,
            iip3_dbm=25.0, p1db_dbm=10.0, p_sig_in_dbm=-10.0,
        )

    def forward(self, offsets_hz: torch.Tensor) -> SpectrumObject:
        spec = _empty_spectrum(offsets_hz, self.f_carrier_hz_target, self.batch)
        spec = self.xo(spec)
        spec = self.distr(spec)
        spec = self.amp(spec)
        return spec

    def to_flow_graph(self) -> FlowGraph:
        nodes = [
            NodeInstance(id="xo",    type="ReferenceOscillator",
                         params=_params(self.xo, carrier_hz=self.f_carrier_hz_target),
                         position=(0.0, 0.0)),
            NodeInstance(id="dist",  type="ReferenceDistribution",
                         params=_params(self.distr), position=(2.0, 0.0)),
            NodeInstance(id="amp0",  type="RFAmplifier",
                         params=_params(self.amp),    position=(4.0, 0.0)),
        ]
        edges = [
            Edge("xo",   "noise",   "dist", "clk_in"),
            Edge("dist", "clk_out", "amp0", "rf_in"),
        ]
        return FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source": "m12_macro", "family": "reference_distribution",
                "template": "reference_distribution_tree",
                "default_carrier_hz": float(self.f_carrier_hz_target),
                "output_node_id": "amp0",
                "offsets": {"f_min": 10.0, "f_max": 1.0e8, "resolution": 256},
            },
        )


# ============================================================ factory


_FAMILY_REGISTRY: dict[str, type[FamilySimulator]] = {
    "pll":                    PLLFamilySim,
    "dds_chain":              DDSChainFamilySim,
    "heterodyne":             HeterodyneFamilySim,
    "phased_array":           PhasedArrayFamilySim,
    "reference_distribution": RefDistFamilySim,
}


def list_families() -> list[str]:
    return list(_FAMILY_REGISTRY.keys())


def make_family(family: str, **kwargs: Any) -> FamilySimulator:
    """Construct the named family simulator from kwargs."""
    if family not in _FAMILY_REGISTRY:
        raise ValueError(
            f"unknown family {family!r}; expected one of {list_families()}"
        )
    return _FAMILY_REGISTRY[family](**kwargs)


def feasible_families(f_carrier_hz: float) -> list[str]:
    """Return the families that can plausibly hit ``f_carrier_hz``.

    Mirrors the M11 ``candidate_generator`` window logic so the macro
    super-net only spins up families that have a chance.
    """
    out: list[str] = []
    if 1.0e8 <= f_carrier_hz <= 5.0e10:
        out.append("pll")
    if f_carrier_hz <= 1.0e9:
        out.append("dds_chain")
    if 5.0e8 <= f_carrier_hz <= 5.0e10:
        out.append("heterodyne")
    if 2.0e8 <= f_carrier_hz <= 1.0e11:
        n = max(int(round(f_carrier_hz / 100.0e6)), 2)
        if 2 <= n <= 32:
            out.append("phased_array")
    if f_carrier_hz <= 1.0e9:
        out.append("reference_distribution")
    return out


def _pick_xo_for_high_frequency(f_carrier_hz: float) -> float:
    """Pick a reference XO frequency that lets a 2..32 multiplier reach the target.

    Returns the smallest "common" XO (100 MHz / 250 MHz / 500 MHz / 1 GHz)
    such that the target is reachable with N <= 32.
    """
    for f_xo in (100.0e6, 250.0e6, 500.0e6, 1.0e9, 2.0e9):
        if f_carrier_hz / f_xo <= 32.0:
            return f_xo
    # Beyond ~64 GHz: cap at 2 GHz XO and let N saturate.
    return 2.0e9


def best_heterodyne_knobs(
    f_carrier_hz: float, f_xo_hz: float | None = None,
) -> tuple[int, float, float]:
    """Pick (lo_mult_n, f_if_hz, f_xo_hz) so |N*f_xo - f_if| ≈ f_carrier_hz.

    Auto-selects a higher reference clock when N would otherwise overflow
    the 2..32 multiplier window. Sweeps a small grid of common IFs and
    chooses the integer multiplier that lands closest.
    """
    if f_xo_hz is None:
        f_xo_hz = _pick_xo_for_high_frequency(f_carrier_hz)

    best: tuple[int, float, float] = (2, 100.0e6, f_xo_hz)
    best_err = float("inf")
    for f_if in (50.0e6, 100.0e6, 250.0e6, 500.0e6, 1.0e9):
        n = max(int(round((f_carrier_hz + f_if) / f_xo_hz)), 2)
        if n < 2 or n > 32:
            continue
        err = abs(n * f_xo_hz - f_if - f_carrier_hz)
        if err < best_err:
            best_err = err
            best = (n, f_if, f_xo_hz)
    return best


def best_phased_array_knobs(
    f_carrier_hz: float, f_xo_hz: float | None = None,
) -> tuple[int, float]:
    """Pick (N, f_xo) so that ``N * f_xo`` is as close to f_carrier as possible."""
    if f_xo_hz is None:
        f_xo_hz = _pick_xo_for_high_frequency(f_carrier_hz)
    n = max(int(round(f_carrier_hz / f_xo_hz)), 2)
    n = max(2, min(n, 32))
    return n, f_xo_hz


# Back-compat for older callers expecting just N.
def best_phased_array_n(
    f_carrier_hz: float, f_xo_hz: float = 100.0e6,
) -> int:
    return best_phased_array_knobs(f_carrier_hz, f_xo_hz)[0]
