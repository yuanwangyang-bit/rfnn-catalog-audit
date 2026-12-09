"""Cell-level Gumbel super-net (M12.2).

Architecture scaffold:

    XO source -> MultCell -> ProcessCell-1 -> ProcessCell-2 -> ProcessCell-3
              -> OutputAmp

* **MultCell** chooses an integer multiplication ratio
  ``N in {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}``. The ``N=1`` slot is a
  passthrough (Identity); all others wrap a :class:`FrequencyMultiplier`.
  Soft-mix of L_lin: ``sum_i w_i * (N_i^2 * L_in + floor_i)``.
  Soft-mix of f_center: ``f_xo * sum_i w_i * N_i`` (continuous relaxation).
  After argmax the chosen N is honoured exactly.

* **ProcessCell** picks one of ``{RFAmplifier, RFFilter, PhaseShifter,
  Identity}``. All four candidates *preserve* the carrier so soft-mixing
  the output L_lin is always physically meaningful. The Filter passband
  is centred on the running carrier (set via the cell's ``carrier_hz``
  property which is updated after each MultCell forward).

* **OutputAmp** is a fixed :class:`RFAmplifier` (no Gumbel choice; it
  ensures every exported graph terminates in a real RF sink so the
  evaluator picks it as the output node).

The discretised export drops Identity slots so the resulting
:class:`FlowGraph` has variable node count. Carrier propagation in the
exported graph is done analytically by the ``_carrier_hz`` hint on
sources plus the multiplier's own ``f_center``-update logic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
from torch import nn

from rfnn.core.spectrum import SpectrumObject
from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance
from rfnn.nodes.amplifier import RFAmplifier
from rfnn.nodes.multiplier import FrequencyMultiplier
from rfnn.nodes.phase_shifter import PhaseShifter
from rfnn.nodes.reference import ReferenceOscillator
from rfnn.nodes.rf_filter import RFFilter
from rfnn.search.family_sim import _empty_spectrum, _params
from rfnn.search.gumbel import gumbel_softmax

if TYPE_CHECKING:
    from rfnn.search.spec import DesignSpec


# ============================================================ MultCell


# Conservative multiplier ladder; "1" stands for passthrough (no mult node).
DEFAULT_N_LADDER: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


class MultCell(nn.Module):
    """One Gumbel slot picking from a ladder of multiplication ratios.

    Each non-unity ratio owns its own :class:`FrequencyMultiplier`
    instance (so per-N additive floors are independent learnable
    parameters); the unity slot is a no-op.
    """

    def __init__(
        self,
        n_ladder: tuple[int, ...] = DEFAULT_N_LADDER,
        batch: int = 1,
    ) -> None:
        super().__init__()
        if 1 not in n_ladder:
            raise ValueError("n_ladder must include 1 (the passthrough slot)")
        self.n_ladder = tuple(int(n) for n in n_ladder)
        mults = []
        for n in self.n_ladder:
            if n == 1:
                mults.append(None)
            else:
                mults.append(FrequencyMultiplier(
                    batch=batch, multiplication_factor=int(n),
                    additive_floor_dbc_hz=-150.0,
                    harmonic_suppression_db=25.0,
                    output_carrier_dbm=0.0,
                ))
        self.mults = nn.ModuleList([m for m in mults if m is not None])
        self._mult_index = [i for i, n in enumerate(self.n_ladder) if n != 1]

        self.alpha = nn.Parameter(torch.zeros(len(self.n_ladder)))

    def weights(self, tau: float, *, hard: bool = False,
                generator: torch.Generator | None = None) -> torch.Tensor:
        return gumbel_softmax(self.alpha, tau, hard=hard, generator=generator)

    def expected_n(self, w: torch.Tensor) -> torch.Tensor:
        """Expected multiplication ratio under weights ``w`` ([F] -> scalar)."""
        n_t = torch.tensor(self.n_ladder, device=w.device, dtype=w.dtype)
        return (w * n_t).sum()

    def forward(
        self, spec: SpectrumObject, *, w: torch.Tensor,
    ) -> SpectrumObject:
        # Per-candidate L_lin output.
        L_each: list[torch.Tensor] = []
        floor_each: list[torch.Tensor] = []
        f_center = spec.f_center
        for i, n in enumerate(self.n_ladder):
            if n == 1:
                # Passthrough.
                L_each.append(spec.L_lin)
            else:
                m_idx = self._mult_index.index(i)
                mult = self.mults[m_idx]
                floor = mult.additive_floor_lin().unsqueeze(-1)            # [B,1]
                L_each.append(spec.L_lin * (n ** 2) + floor)
                floor_each.append(floor)

        L_stack = torch.stack(L_each, dim=0)                                # [K,B,F]
        # Mix via Gumbel weights on the K axis.
        w3 = w.view(-1, 1, 1)
        L_out = (w3 * L_stack).sum(dim=0)                                   # [B,F]

        # Carrier mixed continuously; in hard mode w is one-hot so this
        # is already exact.
        n_t = torch.tensor(self.n_ladder, device=w.device, dtype=w.dtype)
        new_center = f_center * (w * n_t).sum()
        return replace(spec, L_lin=L_out, f_center=new_center)

    def argmax_n(self) -> int:
        with torch.no_grad():
            return int(self.n_ladder[int(self.alpha.argmax())])

    def export_node(self, node_id: str, position: tuple[float, float]
                    ) -> NodeInstance | None:
        """Return the chosen multiplier as a NodeInstance, or None for passthrough."""
        n = self.argmax_n()
        if n == 1:
            return None
        m_idx = self._mult_index.index(self.n_ladder.index(n))
        mult = self.mults[m_idx]
        return NodeInstance(
            id=node_id, type="FrequencyMultiplier",
            params=_params(mult), position=position,
        )


# ============================================================ ProcessCell


PROCESS_KINDS = ("amp", "filter", "ps", "identity")


class ProcessCell(nn.Module):
    """One slot among {RFAmplifier, RFFilter (BPF), PhaseShifter, Identity}.

    All four candidates preserve the spectrum's carrier, so soft-mixing
    L_lin is unambiguous.
    """

    def __init__(self, batch: int = 1, ps_bits: int = 6) -> None:
        super().__init__()
        self.amp = RFAmplifier(
            batch=batch, gain_db=15.0, nf_db=4.0,
            iip3_dbm=25.0, p1db_dbm=12.0, p_sig_in_dbm=-10.0,
        )
        self.filt = RFFilter(
            batch=batch, filter_type=1, prototype=0, order=5,
            f_3db_hz=1.0e8, il_db=2.0, ripple_db=0.1, p_sig_in_dbm=-10.0,
        )
        self.ps = PhaseShifter(
            batch=batch, bits=ps_bits, insertion_loss_db=5.0,
            sigma_phi_rms_deg=2.0, f_update_hz=1.0e3,
            f_pedestal_bw_hz=1.0e4, p_sig_in_dbm=-8.0,
        )
        self.alpha = nn.Parameter(torch.zeros(len(PROCESS_KINDS)))

    def weights(self, tau: float, *, hard: bool = False,
                generator: torch.Generator | None = None) -> torch.Tensor:
        return gumbel_softmax(self.alpha, tau, hard=hard, generator=generator)

    def forward(
        self, spec: SpectrumObject, *, w: torch.Tensor,
    ) -> SpectrumObject:
        L_amp = self.amp(spec).L_lin
        L_filt = self.filt(spec).L_lin
        L_ps = self.ps(spec).L_lin
        L_id = spec.L_lin
        L_stack = torch.stack([L_amp, L_filt, L_ps, L_id], dim=0)
        w3 = w.view(-1, 1, 1)
        L_out = (w3 * L_stack).sum(dim=0)
        return replace(spec, L_lin=L_out)

    def argmax_kind(self) -> str:
        with torch.no_grad():
            return PROCESS_KINDS[int(self.alpha.argmax())]

    def export_node(self, node_id: str, position: tuple[float, float]
                    ) -> NodeInstance | None:
        kind = self.argmax_kind()
        if kind == "identity":
            return None
        if kind == "amp":
            return NodeInstance(id=node_id, type="RFAmplifier",
                                params=_params(self.amp), position=position)
        if kind == "filter":
            return NodeInstance(id=node_id, type="RFFilter",
                                params=_params(self.filt), position=position)
        if kind == "ps":
            return NodeInstance(id=node_id, type="PhaseShifter",
                                params=_params(self.ps), position=position)
        raise RuntimeError(f"unreachable kind {kind}")


# ============================================================ DAGCellSuperNet


class DAGCellSuperNet(nn.Module):
    """Source -> MultCell -> 3x ProcessCell -> output Amp.

    Operating-point assumption: a single 100 MHz reference XO drives the
    multiplier ladder; targets above ~3 GHz should use a higher
    ``f_xo_hz`` (200 MHz / 500 MHz / 1 GHz) so the ladder can land
    within ±tolerance of the spec's f_carrier.
    """

    def __init__(
        self,
        design_spec: DesignSpec,
        *,
        f_xo_hz: float | None = None,
        n_ladder: tuple[int, ...] = DEFAULT_N_LADDER,
        n_process_cells: int = 3,
        batch: int = 1,
    ) -> None:
        super().__init__()
        self.design_spec = design_spec
        self.batch = int(batch)
        if f_xo_hz is None:
            # M14.14: honour an explicit DesignSpec.f_xo_hz first.
            spec_xo = getattr(design_spec, "f_xo_hz", None)
            f_xo_hz = float(spec_xo) if spec_xo else _pick_f_xo(design_spec.f_carrier_hz)
        self.f_xo_hz = float(f_xo_hz)

        self.xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-170.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0,
        )
        self.mult_cell = MultCell(n_ladder=n_ladder, batch=batch)
        self.process_cells = nn.ModuleList(
            [ProcessCell(batch=batch) for _ in range(int(n_process_cells))]
        )
        self.out_amp = RFAmplifier(
            batch=batch, gain_db=10.0, nf_db=3.5,
            iip3_dbm=25.0, p1db_dbm=12.0, p_sig_in_dbm=-10.0,
        )

    # --------------------------------------------------------- forward

    def all_weights(
        self, tau: float, *, hard: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        w_mult = self.mult_cell.weights(tau, hard=hard, generator=generator)
        w_proc = [c.weights(tau, hard=hard, generator=generator)
                  for c in self.process_cells]
        return w_mult, w_proc

    def forward(
        self,
        offsets_hz: torch.Tensor,
        *,
        tau: float = 1.0,
        generator: torch.Generator | None = None,
        hard: bool = False,
    ) -> tuple[SpectrumObject, dict[str, torch.Tensor]]:
        """One forward pass; returns (spectrum, weights-dict)."""
        spec = _empty_spectrum(offsets_hz, self.f_xo_hz, self.batch)
        spec = self.xo(spec)

        w_mult, w_proc = self.all_weights(tau, hard=hard, generator=generator)
        spec = self.mult_cell(spec, w=w_mult)
        for cell, w in zip(self.process_cells, w_proc, strict=True):
            spec = cell(spec, w=w)
        spec = self.out_amp(spec)

        weights = {"mult": w_mult}
        for i, w in enumerate(w_proc):
            weights[f"proc_{i}"] = w
        return spec, weights

    @property
    def expected_carrier_hz(self) -> float:
        with torch.no_grad():
            w = torch.softmax(self.mult_cell.alpha, dim=-1)
            n = self.mult_cell.expected_n(w)
            return float(self.f_xo_hz * n)

    def argmax_carrier_hz(self) -> float:
        return float(self.f_xo_hz * self.mult_cell.argmax_n())

    # --------------------------------------------------------- export

    def export_flow_graph(self) -> FlowGraph:
        """Bake the argmax cell choices into a flat :class:`FlowGraph`."""
        carrier = self.argmax_carrier_hz()

        nodes: list[NodeInstance] = []
        edges: list[Edge] = []

        nodes.append(NodeInstance(
            id="xo", type="ReferenceOscillator",
            params=_params(self.xo, carrier_hz=self.f_xo_hz),
            position=(0.0, 0.0),
        ))
        prev_id = "xo"
        prev_port = "noise"

        x = 2.0
        mult_node = self.mult_cell.export_node("mult", (x, 0.0))
        if mult_node is not None:
            nodes.append(mult_node)
            edges.append(Edge(prev_id, prev_port, "mult", "rf_in"))
            prev_id, prev_port = "mult", "rf_out"
            x += 2.0

        for i, cell in enumerate(self.process_cells):
            node = cell.export_node(f"proc_{i}", (x, 0.0))
            if node is not None:
                nodes.append(node)
                edges.append(Edge(prev_id, prev_port, f"proc_{i}", "rf_in"))
                prev_id, prev_port = f"proc_{i}", "rf_out"
                x += 2.0

        nodes.append(NodeInstance(
            id="amp_out", type="RFAmplifier",
            params=_params(self.out_amp), position=(x, 0.0),
        ))
        edges.append(Edge(prev_id, prev_port, "amp_out", "rf_in"))

        return FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source":             "m12_cell",
                "template":           "cell_supernet",
                "default_carrier_hz": float(carrier),
                "output_node_id":     "amp_out",
                "f_xo_hz":            float(self.f_xo_hz),
                "offsets":            {"f_min": 10.0, "f_max": 1.0e8,
                                       "resolution": 256},
            },
        )

    def chosen_summary(self) -> dict[str, str]:
        """Argmax discretisation as a human-readable label dict."""
        out: dict[str, str] = {
            "mult_n": str(self.mult_cell.argmax_n()),
            "f_xo_hz": f"{self.f_xo_hz:.3e}",
            "f_carrier_hz": f"{self.argmax_carrier_hz():.3e}",
        }
        for i, cell in enumerate(self.process_cells):
            out[f"proc_{i}"] = cell.argmax_kind()
        return out


# ============================================================ training


@dataclass
class CellTrainHistory:
    losses: list[float]
    taus: list[float]
    mult_weights: list[list[float]]
    proc_weights: list[list[list[float]]]
    expected_carrier_hz: list[float]
    final_summary: dict[str, str]
    final_loss: float


def _spec_loss_for_cell(
    spec_obj: SpectrumObject,
    *,
    spec: DesignSpec,
    f_actual_hz: torch.Tensor | float,
) -> torch.Tensor:
    """Differentiable spec loss; same shape as the macro variant.

    Carrier mismatch term uses a *tensor* f_actual so that gradient
    flows back into the multiplier alpha (continuous-relaxation phase).
    """
    import math
    f_low, f_high = spec.jitter_band_hz
    in_band = (spec_obj.offsets >= float(f_low)) & (spec_obj.offsets <= float(f_high))
    f = spec_obj.offsets[in_band]
    L = spec_obj.L_lin[..., in_band]
    df = f[1:] - f[:-1]
    integ = 0.5 * (L[..., 1:] + L[..., :-1])
    sigma_phi2 = 2.0 * (integ * df).sum(dim=-1)

    if isinstance(f_actual_hz, torch.Tensor):
        f0 = f_actual_hz
    else:
        f0 = spec_obj.L_lin.new_tensor(float(f_actual_hz))
    omega0 = 2.0 * math.pi * f0
    sigma_t = (sigma_phi2 / (omega0 ** 2 + 1e-30)).clamp_min(0.0).sqrt()
    jitter_loss = torch.log10(sigma_t.clamp_min(1e-30)
                              / float(spec.jitter_seconds_target)).clamp_min(0.0).mean()

    mask_loss = jitter_loss.new_zeros(())
    if spec.pn_mask_dbc_hz:
        L_dbc = 10.0 * torch.log10(spec_obj.L_lin.clamp_min(1e-30))
        for off_hz, target_dbc in spec.pn_mask_dbc_hz.items():
            idx = int(torch.argmin((spec_obj.offsets - float(off_hz)).abs()))
            actual = L_dbc[..., idx].mean()
            excess = (actual - float(target_dbc)).clamp_min(0.0)
            mask_loss = mask_loss + excess / 10.0

    f_target = float(spec.f_carrier_hz)
    f_safe = f0.clamp_min(1.0)
    log_ratio = torch.log10(f_safe / f_target)
    rel_err = (f0 - f_target) / f_target
    carrier_loss = (
        (log_ratio ** 2).mean()
        + 0.1 * (rel_err ** 2).clamp_max(1.0).mean()
    )

    w = spec.weights
    return (
        float(w.get("jitter", 1.0))   * jitter_loss
        + float(w.get("mask", 0.5))   * mask_loss
        + float(w.get("carrier", 2.0)) * carrier_loss
    )


def train_cell_supernet(
    supernet: DAGCellSuperNet,
    *,
    offsets_hz: torch.Tensor | None = None,
    n_steps: int = 300,
    lr_theta: float = 5.0e-3,
    lr_alpha: float = 5.0e-2,
    tau_start: float = 5.0,
    tau_end: float = 0.2,
    seed: int | None = None,
    verbose: bool = False,
    log_every: int = 25,
) -> CellTrainHistory:
    """Bilevel θ/α Adam training for a :class:`DAGCellSuperNet`."""
    from rfnn.search.gumbel import anneal_tau_cosine

    if offsets_hz is None:
        offsets_hz = torch.logspace(1.0, 8.0, 256)

    alpha_params = [supernet.mult_cell.alpha] + [
        c.alpha for c in supernet.process_cells
    ]
    alpha_set = {id(p) for p in alpha_params}
    theta_params = [p for p in supernet.parameters() if id(p) not in alpha_set]

    opt_theta = torch.optim.Adam(theta_params, lr=lr_theta)
    opt_alpha = torch.optim.Adam(alpha_params, lr=lr_alpha)

    gen: torch.Generator | None = None
    if seed is not None:
        gen = torch.Generator(device=offsets_hz.device).manual_seed(int(seed))

    hist = CellTrainHistory(
        losses=[], taus=[], mult_weights=[], proc_weights=[],
        expected_carrier_hz=[], final_summary={}, final_loss=float("inf"),
    )

    for step in range(int(n_steps)):
        tau = anneal_tau_cosine(
            step, epochs=int(n_steps), tau_start=tau_start, tau_end=tau_end,
        )

        # ----- θ step
        opt_theta.zero_grad(set_to_none=True)
        spec_out, w_dict = supernet(offsets_hz, tau=tau, generator=gen)
        loss = _spec_loss_for_cell(
            spec_out, spec=supernet.design_spec, f_actual_hz=spec_out.f_center.mean(),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(theta_params, max_norm=10.0)
        opt_theta.step()

        # ----- α step
        opt_alpha.zero_grad(set_to_none=True)
        spec_out_a, w_dict_a = supernet(offsets_hz, tau=tau, generator=gen)
        loss_a = _spec_loss_for_cell(
            spec_out_a, spec=supernet.design_spec,
            f_actual_hz=spec_out_a.f_center.mean(),
        )
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(alpha_params, max_norm=5.0)
        opt_alpha.step()

        hist.losses.append(float(loss.detach()))
        hist.taus.append(float(tau))
        hist.mult_weights.append([float(x) for x in w_dict["mult"].detach()])
        hist.proc_weights.append([
            [float(x) for x in w_dict[f"proc_{i}"].detach()]
            for i in range(len(supernet.process_cells))
        ])
        hist.expected_carrier_hz.append(float(spec_out.f_center.mean().detach()))

        if verbose and (step % log_every == 0 or step == n_steps - 1):
            print(
                f"  step {step:4d}  τ={tau:.2f}  loss={float(loss):.4f}  "
                f"E[fc]={float(spec_out.f_center.mean()):.3e}  "
                f"argmax(N)={supernet.mult_cell.argmax_n()}  "
                f"argmax(proc)={[c.argmax_kind() for c in supernet.process_cells]}"
            )

    hist.final_summary = supernet.chosen_summary()
    hist.final_loss = hist.losses[-1] if hist.losses else float("inf")
    return hist


def _pick_f_xo(f_carrier_hz: float) -> float:
    """Choose the smallest XO frequency that lets ``N <= 32`` reach the target."""
    for f_xo in (100.0e6, 200.0e6, 250.0e6, 500.0e6, 1.0e9, 2.0e9):
        if f_carrier_hz / f_xo <= 32.0:
            return f_xo
    return 2.0e9
