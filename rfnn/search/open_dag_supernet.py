"""Open-DAG cell super-net (M13.1 + M13.2).

Architecture scaffold:

    XO source -> Slot[0] -> Slot[1] -> ... -> Slot[K-1] -> OutputAmp

* Each :class:`Slot` picks one op from a unified op pool
  (:mod:`rfnn.search.cell_ops`) by Gumbel-Softmax over op logits ``α_op``.
* Mixer / 2-input LoopMotif ops have a *second input* selected by
  Gumbel-Softmax over ``{slot[0..i-1].output}`` via ``α_pred``.
* 3-input LoopMotif recipes (``mix:lo|ddsdiv:R``) add a third
  predecessor selector ``α_pred2`` (M14.7 cont.).
* Carrier propagates analytically: each slot's expected output carrier
  is ``Σ_o w_o · op_o.transform_carrier(f_in)`` so the carrier-mismatch
  loss has a usable gradient back to ``α_op`` (and through Mixer,
  back to ``α_pred``).
* L_lin under soft mixing is ``Σ_o w_o · L_o``; spurs are similarly
  averaged. After argmax discretisation the chosen op runs alone, so
  the soft mix is only used during the relaxation phase.

This widens M12.2's search space dramatically:

* Mult / Div / DDS in the op pool unlock heterodyne-style frequency
  ladders, decade dividers, and DDS-driven retiming.
* Mixer + per-slot predecessor selector unlocks **branched** /
  **non-linear** topologies where a slot consumes two earlier outputs
  (LO + RF), letting the search discover heterodyne up/down-converter
  variants the M11/M12 fixed scaffold could never reach.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

from rfnn.core.spectrum import SpectrumObject
from rfnn.io.flow_graph import Edge, FlowGraph, NodeInstance
from rfnn.nodes.amplifier import RFAmplifier
from rfnn.nodes.reference import ReferenceOscillator
from rfnn.search.cell_ops import (
    default_rich_op_pool,
    op_pool_kinds,
)
from rfnn.search.family_sim import _empty_spectrum, _params
from rfnn.search.gumbel import gumbel_softmax

if TYPE_CHECKING:
    from rfnn.search.spec import DesignSpec


# ============================================================ wiring helpers


_FAMILY_OF_KIND = {
    "identity": "bypass",
    "amp": "amplifier",
    "real_amp": "amplifier",
    "filter": "filter",
    "real_filter": "filter",
    "ps": "phase_shifter",
    "mult": "multiplier",
    "real_mult": "multiplier",
    "div": "divider",
    "real_div": "divider",
    "dds": "dds",
    "real_dds": "dds",
    "mixer": "mixer",
    "real_mixer": "mixer",
    "pll": "pll",
    "offset_pll": "pll",
    "loop_motif": "pll",
    "real_pll": "pll",
    "real_pfd": "phase_detector",
    "real_wb_synth": "synthesizer",
}


# Initial Gumbel temperature. tau=5 flattens the class-balance and
# bypass priors; the open-DAG trainer starts here and anneals to TAU_END.
OPEN_DAG_TAU_START = 2.0
OPEN_DAG_TAU_END = 0.5
# Slots after the first one are empty in a one-PLL synthesizer. This is
# the bypass probability those slots start with, evaluated at TAU_START.
DOWNSTREAM_BYPASS_PRIOR = 0.75


def _geometric_carrier(weights: torch.Tensor, carriers: torch.Tensor) -> torch.Tensor:
    """Carrier soft-mix in log frequency: exp(sum w ln f).

    An arithmetic mean gives a 10% weight on a 100x tone about a 10x
    pull. The geometric mean stays on the same order of magnitude.
    """
    log_f = carriers.clamp_min(1.0).log()
    return torch.exp((weights * log_f).sum(dim=0))


def _pin_bypass_probability(slot: Slot, probability: float, tau: float) -> None:
    """Set the identity logit so its softmax at ``tau`` equals ``probability``."""
    idx = next(
        (i for i, op in enumerate(slot.ops) if getattr(op, "kind", "") == "identity"),
        None,
    )
    if idx is None:
        return
    z = slot.alpha_op.detach()
    others = torch.cat([z[:idx], z[idx + 1:]])
    if others.numel() == 0:
        return
    sum_exp = torch.exp(others / float(tau)).sum().clamp_min(1.0e-30)
    odds = float(probability) / (1.0 - float(probability))
    zb = float(tau) * torch.log(odds * sum_exp)
    with torch.no_grad():
        slot.alpha_op[idx] = zb


def _multiplier_drive_miss_db(op: object) -> float:
    """How far 0 dBm sits from the multiplier's rated input window.

    A catalog PLL's RF output is a few dBm at most. A doubler specified
    at +15 dBm cannot be the initial choice over one rated at 0 dBm.
    """
    spec = getattr(getattr(op, "constrained", None), "spec", None)
    lo = getattr(spec, "input_power_dbm_min", None)
    hi = getattr(spec, "input_power_dbm_max", None)
    if lo is None or hi is None:
        return 30.0
    if float(lo) <= 0.0 <= float(hi):
        return 0.0
    if 0.0 < float(lo):
        return float(lo) - 0.0
    return 0.0 - float(hi)


def class_balanced_logits(ops: list) -> torch.Tensor:
    """Initial logits ``-ln|C|`` so each functional family shares ``1/M``.

    ``|C|`` is the number of ops in that op's family. A lone bypass gets
    0; each of 334 amplifiers gets ``-ln 334``.
    """
    names = []
    for op in ops:
        kind = str(getattr(op, "kind", "") or op.__class__.__name__)
        names.append(_FAMILY_OF_KIND.get(kind, kind))
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return torch.tensor(
        [-math.log(float(counts[name])) for name in names],
        dtype=torch.float32,
    )


def _mix_predecessor_spectrum(
    prev_outputs: list[SpectrumObject],
    weights: torch.Tensor,
) -> SpectrumObject:
    """Gumbel-soft-mix a list of predecessor spectra into one."""
    from dataclasses import replace as _replace

    primary = prev_outputs[-1]
    n = min(int(weights.numel()), len(prev_outputs))
    w_eff = torch.softmax(weights[:n], dim=-1)
    L_stack = torch.stack([p.L_lin for p in prev_outputs[:n]], dim=0)
    f_stack = torch.stack([p.f_center for p in prev_outputs[:n]], dim=0)
    spurs_stack = torch.stack([p.spurs for p in prev_outputs[:n]], dim=0)
    second_L = (w_eff.view(-1, 1, 1) * L_stack).sum(dim=0)
    f_w = w_eff.view(-1, *([1] * (f_stack.ndim - 1)))
    second_f = _geometric_carrier(f_w, f_stack)
    second_spurs = (w_eff.view(-1, 1, 1) * spurs_stack).sum(dim=0)
    return _replace(
        primary, L_lin=second_L, f_center=second_f, spurs=second_spurs,
    )


def _pick_distinct_pred_carrier(
    prev_f: list[torch.Tensor],
    idx_pred: int,
    avoid: list[torch.Tensor],
) -> torch.Tensor:
    """Pick a predecessor carrier, avoiding duplicates when possible."""
    idx = min(int(idx_pred), len(prev_f) - 1)
    candidate = prev_f[idx]
    if any(torch.equal(candidate, a) for a in avoid) and len(prev_f) >= 2:
        for j in range(len(prev_f) - 2, -1, -1):
            if not any(torch.equal(prev_f[j], a) for a in avoid):
                return prev_f[j]
    return candidate


def _resolve_slot_input_source(
    slot_outputs: list[tuple[str, str]],
    pred_idx: int,
    *,
    chain_prev: tuple[str, str],
    already_used: set[tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """Map a predecessor logit argmax to a distinct (node_id, port) edge."""
    used = set(already_used or ())
    used.add(chain_prev)
    idx = min(int(pred_idx), len(slot_outputs) - 1)
    src_id, src_port = slot_outputs[idx]
    if (src_id, src_port) in used:
        distinct = next(
            ((sid, sport) for sid, sport in reversed(slot_outputs)
             if (sid, sport) not in used),
            None,
        )
        if distinct is not None:
            src_id, src_port = distinct
    return src_id, src_port


# ============================================================ Second source slot (M13.4)


class SecondSourceSlot(nn.Module):
    """Optional second-source slot: Gumbel choice over {silence, XO@f2, DDS@f3}.

    "Silence" produces a copy of the primary XO output (no extra signal,
    so 2-input ops that reach for the second source effectively reuse
    the primary -- harmless), while the XO/DDS branches produce
    independent low-noise references at distinct carriers, unlocking
    true heterodyne / DDS-driven mixing topologies that a single-source
    super-net cannot express.

    Implementation note: rather than wiring an *actual* extra source
    node into the graph at every step, we expose a single Gumbel choice
    and emit one of the three branches. Soft mixing of the L_lin /
    f_center is done in :class:`OpenDAGCellSuperNet.forward`.
    """

    def __init__(self, f_xo_hz: float, f_dds_hz: float, batch: int = 1) -> None:
        super().__init__()
        self.f_xo_hz  = float(f_xo_hz)
        self.f_dds_hz = float(f_dds_hz)
        self.batch    = int(batch)
        self.xo2 = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-165.0, flicker_dbc_hz=-128.0,
            f_corner_hz=100.0,
        )
        from rfnn.nodes.dds import DDS
        self.dds2 = DDS(
            batch=batch, f_clk_hz=1.0e9, f_out_hz=f_dds_hz,
            accumulator_bits=48, dac_bits=14,
            phase_truncation_bits=18, dac_floor_extra_db=8.0,
        )
        self.alpha = nn.Parameter(torch.zeros(3))   # {silence, xo2, dds2}
        self.kinds = ("silence", "xo2", "dds2")

    def forward(
        self, primary: SpectrumObject, *, tau: float,
        generator: torch.Generator | None = None,
    ) -> tuple[SpectrumObject, torch.Tensor]:
        from dataclasses import replace as _replace

        w = gumbel_softmax(self.alpha, tau, generator=generator)

        spec_silence = primary
        spec_xo2     = self.xo2(_replace(
            primary, f_center=torch.full_like(primary.f_center, self.f_xo_hz),
        ))
        spec_dds2    = self.dds2(_replace(
            primary, f_center=torch.full_like(primary.f_center, self.f_dds_hz),
        ))
        L_stack    = torch.stack([spec_silence.L_lin, spec_xo2.L_lin, spec_dds2.L_lin], dim=0)
        f_stack    = torch.stack([spec_silence.f_center, spec_xo2.f_center,
                                  spec_dds2.f_center], dim=0)
        spurs_stack = torch.stack([spec_silence.spurs, spec_xo2.spurs, spec_dds2.spurs], dim=0)
        L_out  = (w.view(-1, 1, 1) * L_stack).sum(dim=0)
        f_out  = (w.view(-1, *([1] * (f_stack.ndim - 1))) * f_stack).sum(dim=0)
        sp_out = (w.view(-1, 1, 1) * spurs_stack).sum(dim=0)
        return _replace(primary, L_lin=L_out, f_center=f_out, spurs=sp_out), w

    def argmax_kind(self) -> str:
        override = getattr(self, "_forced_kind", None)
        if override is not None:
            return str(override)
        with torch.no_grad():
            return self.kinds[int(self.alpha.argmax())]

    def sample_kind(self, generator: torch.Generator | None = None,
                    *, temperature: float = 1.0) -> str:
        with torch.no_grad():
            logits = self.alpha / max(float(temperature), 1e-3)
            probs = torch.softmax(logits, dim=0)
            idx = int(torch.multinomial(probs, 1, generator=generator).item())
        return self.kinds[idx]

    def push_sampled_kind(self, kind: str) -> None:
        self._forced_kind = str(kind)

    def pop_sampled_kind(self) -> None:
        if hasattr(self, "_forced_kind"):
            delattr(self, "_forced_kind")

    def argmax_carrier_hz(self, fallback_hz: float) -> float:
        kind = self.argmax_kind()
        if kind == "silence":
            return float(fallback_hz)
        if kind == "xo2":
            return self.f_xo_hz
        return self.f_dds_hz


# ============================================================ Slot


class Slot(nn.Module):
    """One position in the open-DAG cell chain.

    Owns:
      * a fresh copy of the op pool (so per-slot leaf parameters are
        independent and trainable);
      * ``α_op`` over the K ops in the pool;
      * ``α_pred`` over the i previous slot outputs (2nd input for
        Mixer / 2-input LoopMotif);
      * ``α_pred2`` over the same predecessor set (3rd input for
        ``mix:lo|ddsdiv:R`` LoopMotif recipes -- M14.7 cont.).
    """

    def __init__(
        self,
        slot_idx:    int,
        n_predecessors: int,
        batch:        int = 1,
        op_pool_factory=None,
    ) -> None:
        super().__init__()
        self.slot_idx       = int(slot_idx)
        self.n_predecessors = int(n_predecessors)
        if op_pool_factory is None:
            def op_pool_factory(_b=batch):
                return default_rich_op_pool(batch=_b)
        pool = op_pool_factory()
        self.ops      = nn.ModuleList(pool)
        self.op_kinds = op_pool_kinds(pool)
        self.alpha_op = nn.Parameter(torch.zeros(len(pool)))
        # Predecessor logits — only meaningful when n_predecessors > 0.
        # We always allocate at least one entry so the parameter has shape.
        n_pred_eff = max(1, int(n_predecessors))
        self.alpha_pred = nn.Parameter(torch.zeros(n_pred_eff))
        self.alpha_pred2 = nn.Parameter(torch.zeros(n_pred_eff))

    # --------------------------------------------------------- weights

    def op_weights(
        self, tau: float, *, hard: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return gumbel_softmax(self.alpha_op, tau, hard=hard, generator=generator)

    def pred_weights(
        self, tau: float, *, hard: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return gumbel_softmax(
            self.alpha_pred, tau, hard=hard, generator=generator,
        )

    def pred2_weights(
        self, tau: float, *, hard: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return gumbel_softmax(
            self.alpha_pred2, tau, hard=hard, generator=generator,
        )

    # --------------------------------------------------------- forward

    def forward(
        self,
        prev_outputs: list[SpectrumObject],
        *,
        tau: float,
        generator: torch.Generator | None = None,
        hard: bool = False,
    ) -> tuple[SpectrumObject, dict[str, torch.Tensor]]:
        """Compute soft-mixed output of this slot.

        ``prev_outputs[-1]`` is the primary input for 1-input ops
        (linear chain); 2-input ops additionally consume a Gumbel-mixed
        earlier output as the second input; 3-input LoopMotif recipes
        add a third Gumbel-mixed predecessor (``α_pred2``).

        ``hard=True`` (TA4 single-path Gumbel) makes every weight a
        straight-through one-hot sample: the forward pass then computes
        one *bona fide* discrete architecture instead of an α-mixture,
        while gradients still flow through the soft weights.
        """
        w_op = self.op_weights(tau, hard=hard, generator=generator)
        primary = prev_outputs[-1]

        if len(prev_outputs) >= 1:
            w_pred = self.pred_weights(tau, hard=hard, generator=generator)
            n = min(int(w_pred.numel()), len(prev_outputs))
            w_eff = w_pred[:n]
            second_input = _mix_predecessor_spectrum(prev_outputs, w_eff)
            w_pred2 = self.pred2_weights(
                tau, hard=hard, generator=generator,
            )
            w_eff2 = w_pred2[:n]
            third_input = _mix_predecessor_spectrum(prev_outputs, w_eff2)
        else:
            w_eff = torch.zeros(1, device=primary.L_lin.device,
                                dtype=primary.L_lin.dtype)
            w_eff2 = w_eff
            second_input = primary
            third_input = primary

        L_each: list[torch.Tensor]    = []
        fc_each: list[torch.Tensor]   = []
        spurs_each: list[torch.Tensor] = []
        wired = torch.zeros((), device=primary.L_lin.device, dtype=primary.L_lin.dtype)
        for i_op, op in enumerate(self.ops):
            op._wired_hinge = torch.zeros(
                (), device=primary.L_lin.device, dtype=primary.L_lin.dtype,
            )
            n_in = int(getattr(op, "n_inputs", 1))
            if n_in <= 1:
                specs = [primary]
            elif n_in == 2:
                specs = [primary, second_input]
            else:
                specs = [primary, second_input, third_input]
            f_in_list = [s.f_center for s in specs]
            new_fc = op.transform_carrier(f_in_list)
            out_spec = op(specs)
            L_each.append(out_spec.L_lin)
            # Force the carrier to the analytical transform so the
            # carrier-mismatch loss has a clean gradient (some ops update
            # f_center via .replace; we override here for consistency).
            fc_each.append(new_fc)
            spurs_each.append(out_spec.spurs)
            hinge = getattr(op, "_wired_hinge", None)
            if hinge is not None and torch.is_tensor(hinge):
                wired = wired + w_op[i_op] * hinge.to(wired.dtype)
        self._wired_hinge = wired

        L_stack    = torch.stack(L_each,     dim=0)            # [K,B,F]
        spurs_stack = torch.stack(spurs_each, dim=0)
        fc_stack   = torch.stack(fc_each,    dim=0)            # [K,B] or [K,1]
        w3 = w_op.view(-1, 1, 1)
        L_out  = (w3 * L_stack).sum(dim=0)
        spurs_out = (w3 * spurs_stack).sum(dim=0)
        fc_w = w_op.view(-1, *([1] * (fc_stack.ndim - 1)))
        fc_out = _geometric_carrier(fc_w, fc_stack)

        from dataclasses import replace as _replace
        out = _replace(primary, L_lin=L_out, f_center=fc_out, spurs=spurs_out)
        return out, {"op": w_op, "pred": w_eff, "pred2": w_eff2}

    # --------------------------------------------------------- export

    def argmax_op_idx(self) -> int:
        # M14.7-fix: respect temporary sample overrides (set by
        # :meth:`push_sampled_choice`); otherwise fall back to argmax
        # over the trained α_op.
        override = getattr(self, "_forced_op_idx", None)
        if override is not None:
            return int(override)
        with torch.no_grad():
            return int(self.alpha_op.argmax())

    def argmax_pred_idx(self) -> int:
        override = getattr(self, "_forced_pred_idx", None)
        if override is not None:
            return int(override)
        with torch.no_grad():
            n = max(self.n_predecessors, 1)
            return int(self.alpha_pred[:n].argmax())

    def argmax_pred2_idx(self) -> int:
        override = getattr(self, "_forced_pred2_idx", None)
        if override is not None:
            return int(override)
        with torch.no_grad():
            n = max(self.n_predecessors, 1)
            return int(self.alpha_pred2[:n].argmax())

    def chosen_kind(self) -> str:
        return self.op_kinds[self.argmax_op_idx()]

    # ------------------------------------------------------ sampling hooks
    # M14.7-fix Bug 3: to produce *multiple* discrete candidates per
    # trained super-net (instead of only the argmax), we expose temporary
    # overrides that the export paths pick up through
    # :meth:`argmax_op_idx` / :meth:`argmax_pred_idx`.  ``push`` installs
    # the overrides, ``pop`` restores the argmax behaviour.  Callers are
    # responsible for pairing push/pop (or using the context helper on
    # the parent super-net).

    def sample_discrete_indices(
        self, generator: torch.Generator | None = None,
        *, temperature: float = 1.0,
    ) -> tuple[int, int, int]:
        """Draw a categorical sample of ``(op_idx, pred_idx, pred2_idx)``
        from the trained α distributions."""
        with torch.no_grad():
            logits = self.alpha_op / max(float(temperature), 1e-3)
            probs = torch.softmax(logits, dim=0)
            op_idx = int(torch.multinomial(probs, 1, generator=generator).item())
            n = max(self.n_predecessors, 1)
            logits_p = self.alpha_pred[:n] / max(float(temperature), 1e-3)
            probs_p = torch.softmax(logits_p, dim=0)
            pred_idx = int(torch.multinomial(probs_p, 1, generator=generator).item())
            logits_p2 = self.alpha_pred2[:n] / max(float(temperature), 1e-3)
            probs_p2 = torch.softmax(logits_p2, dim=0)
            pred2_idx = int(torch.multinomial(probs_p2, 1, generator=generator).item())
        return op_idx, pred_idx, pred2_idx

    def push_sampled_choice(
        self, op_idx: int, pred_idx: int, pred2_idx: int | None = None,
    ) -> None:
        self._forced_op_idx = int(op_idx)
        self._forced_pred_idx = int(pred_idx)
        if pred2_idx is not None:
            self._forced_pred2_idx = int(pred2_idx)

    def pop_sampled_choice(self) -> None:
        if hasattr(self, "_forced_op_idx"):
            delattr(self, "_forced_op_idx")
        if hasattr(self, "_forced_pred_idx"):
            delattr(self, "_forced_pred_idx")
        if hasattr(self, "_forced_pred2_idx"):
            delattr(self, "_forced_pred2_idx")


# ============================================================ OpenDAGCellSuperNet


class OpenDAGCellSuperNet(nn.Module):
    """Source -> [opt source-2] -> K Slots -> [opt depth-mix] -> OutputAmp.

    Compared to M12.2 :class:`DAGCellSuperNet`:

    * Op pool is the **rich** library (Identity / Amp / Filter / PS /
      Mult-N / Div-N / DDS / Mixer / [opt PllLoop]) — see
      :func:`rfnn.search.cell_ops.default_rich_op_pool`.
    * Each slot has a learnable predecessor weight vector so 2-input
      ops (Mixer) can pull from any earlier slot, enabling true
      heterodyne / branching topologies.
    * **M13.4 second source slot**: when ``enable_second_source=True``
      a Gumbel-mixed second oscillator (XO@f2 vs. DDS@f3 vs. silence)
      is prepended as predecessor index 1, so 2-input ops can pull a
      genuinely independent reference instead of being limited to slot
      copies.
    * **M13.4 depth Gumbel**: when ``enable_depth_gumbel=True`` an
      ``α_depth ∈ ℝ^K`` chooses which slot's output is the final pre-amp
      input; argmax discretisation drops every slot beyond the chosen
      depth, so the search learns the right pipeline length 1..K.

    Soft training is bilevel θ/α Adam; argmax discretisation drops
    Identity slots and drops Mixer's predecessor-edge if it points at
    the immediate predecessor (collapses to the chain).
    """

    def __init__(
        self,
        design_spec: DesignSpec,
        *,
        f_xo_hz: float | None = None,
        n_slots: int = 5,
        batch: int = 1,
        op_pool_factory=None,
        enable_second_source: bool = False,
        enable_depth_gumbel: bool = False,
        f_xo2_hz: float | None = None,
        f_dds2_hz: float | None = None,
        use_real_parts: bool = False,
        catalog_only: bool = False,
        component_library=None,
    ) -> None:
        super().__init__()
        self.design_spec = design_spec
        self.batch = int(batch)
        if f_xo_hz is None:
            # M14.14: prefer an explicit DesignSpec.f_xo_hz over the
            # heuristic ``_pick_f_xo`` so user-pinned references stick.
            spec_xo = getattr(design_spec, "f_xo_hz", None)
            f_xo_hz = float(spec_xo) if spec_xo else _pick_f_xo(design_spec.f_carrier_hz)
        self.f_xo_hz = float(f_xo_hz)
        # Catalog search has one reference: the spec XO. A second source
        # would soft-mix a free DDS into slot 0 and blow the PLL OSCin limit.
        if catalog_only:
            enable_second_source = False
        self.enable_second_source = bool(enable_second_source)
        self.enable_depth_gumbel  = bool(enable_depth_gumbel)

        # Default factory adapts the DDS retiming pool to the target so the
        # network can actually land on the requested carrier (otherwise
        # high-frequency targets get stuck at the pool's max DDS f_out).
        if op_pool_factory is None:
            from rfnn.search.cell_ops import default_rich_op_pool

            f_target = float(design_spec.f_carrier_hz)
            dds_targets = _pick_dds_targets(f_target)
            # PllLoopOp's internal Leeson VCO needs a sensible nominal carrier
            # to give physically meaningful PN; bias it to the spec target so
            # its noise floor reflects the actual closed-loop output band.
            pll_f_ref = max(50.0e6, f_target / 32.0)

            # When the caller asked for real-component search, also load the
            # M14.1 datasheet library and append a *fresh* real-part op pool
            # to every slot (so each slot's leaf params are independently
            # tunable). The abstract ops stay in the pool so the search can
            # fall back to them when no real part fits the target band.
            # ``catalog_only`` closes that fallback: the slot pool is the
            # identity plus datasheet parts, referenced to this spec's XO.
            real_ctx: dict[str, object] = {
                "enabled": bool(use_real_parts or catalog_only),
                "catalog_only": bool(catalog_only),
                "f_xo": float(self.f_xo_hz),
            }
            if real_ctx["enabled"]:
                from rfnn.components import load_library
                from rfnn.search.real_cell_ops import pll_n_divs_for_target
                real_ctx["lib"] = (
                    component_library if component_library is not None else load_library()
                )
                real_ctx["n_divs"] = pll_n_divs_for_target(f_target, float(self.f_xo_hz))

            def op_pool_factory(
                _b=batch, _d=dds_targets, _r=pll_f_ref,
                _ft=f_target, _real=real_ctx,
            ):
                from rfnn.search.cell_ops import IdentityOp
                from rfnn.search.real_cell_ops import build_real_op_pool

                if _real.get("catalog_only"):
                    pool = [IdentityOp()]
                    pool.extend(build_real_op_pool(
                        target_hz=_ft, library=_real["lib"], batch=_b,
                        pll_ref_hz=float(_real["f_xo"]),
                        pll_n_divs=_real["n_divs"],
                    ))
                    return pool
                pool = default_rich_op_pool(
                    batch=_b, dds_targets_hz=_d, pll_f_ref_hint_hz=_r,
                    offset_pll_f_target_hint_hz=_ft,
                    filter_target_carrier_hz=_ft,
                )
                if _real["enabled"]:
                    pool.extend(build_real_op_pool(
                        target_hz=_ft, library=_real["lib"], batch=_b,
                    ))
                return pool

        self.xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-170.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0,
        )
        # ----- optional second source slot
        if self.enable_second_source:
            from rfnn.search.cell_ops import default_rich_op_pool  # noqa: F401

            self.f_xo2_hz = float(
                f_xo2_hz if f_xo2_hz is not None else self.f_xo_hz * 1.5
            )
            self.f_dds2_hz = float(
                f_dds2_hz if f_dds2_hz is not None
                else max(50.0e6, design_spec.f_carrier_hz * 0.25)
            )
            self.source2 = SecondSourceSlot(
                f_xo_hz=self.f_xo2_hz, f_dds_hz=self.f_dds2_hz, batch=batch,
            )
            n_pred_offset = 2     # xo + source2 are both predecessors of slot 0
        else:
            self.f_xo2_hz = 0.0
            self.f_dds2_hz = 0.0
            self.source2 = None
            n_pred_offset = 1

        self.slots = nn.ModuleList([
            Slot(
                slot_idx=i,
                n_predecessors=i + n_pred_offset,
                batch=batch,
                op_pool_factory=op_pool_factory,
            )
            for i in range(int(n_slots))
        ])

        # ----- optional depth Gumbel (chooses which slot's output feeds OutAmp)
        if self.enable_depth_gumbel:
            # Bias depth toward the *deepest* slot so the depth Gumbel doesn't
            # win an early-termination prize during soft mixing (terminating
            # the chain at slot 0 always looks "clean" because it preserves
            # the XO with no added op noise, but it also discards every
            # carrier-translating op the search just learned).
            depth_bias = torch.linspace(-1.0, 1.0, int(n_slots))
            self.alpha_depth = nn.Parameter(depth_bias)
        else:
            self.alpha_depth = None

        self.out_amp = RFAmplifier(
            batch=batch, gain_db=10.0, nf_db=3.5,
            iip3_dbm=25.0, p1db_dbm=12.0, p_sig_in_dbm=-10.0,
        )

        # ----- carrier-aware warm start for α_op (M14.8 → extended in M14.11)
        # The bilevel optimiser struggles to escape "stack-more-ops" local
        # minima when uniform softmax mass is spread over ~24 ops: each slot
        # picks a non-Identity op with ~96 % probability, so 5 slots produce
        # the "5×DDS candy-stick" pathology even when 1×DDS already meets
        # spec.  Mirrors the StageHybrid warm-start (M14.8) so OpenDAG
        # also collapses to the *simplest* spec-meeting design by default.
        self._warm_start_alpha_op(target_hz=design_spec.f_carrier_hz)

    def _warm_start_alpha_op(self, target_hz: float) -> None:
        """Bias α so the *simplest spec-meeting* design wins by default.

        Four biases are layered in (parity with stage_hybrid M14.8):

        0. **Class balance** — each op starts at ``-ln|C|``, where ``|C|``
           is the number of ops in its functional family (amplifier,
           PLL, mixer, bypass, ...). A flat softmax over a few hundred
           amplifiers otherwise gives the one bypass and the one
           in-band PLL a probability near ``1/N``. After this step every
           family has the same total probability.
        1. **Identity bias** (every slot) — Identity gets a +0.7 logit
           so it's the natural tie-breaker.  Bilevel training can still
           override it whenever another op proves it helps.
        2. **Carrier-match bias on slot[0] and slot[-1]** — for every
           1-input op, score how close ``op.transform_carrier(f_xo)``
           lands to ``target_hz`` (in decades) and add up to +2.0 logit
           for an exact match.  This gives the search a viable
           "single-step landing" basin both for *short* (depth=1)
           and *long* (final-slot only) chains.
        3. **Identity boost on middle slots[1:-1]** — extra +0.5 logit
           so once an early slot has landed on the target, later slots
           default to identity instead of stacking redundant ops.
        """
        if not self.slots:
            return

        f_xo = torch.tensor([float(self.f_xo_hz)])
        target = float(target_hz)

        # --- Bias 0: equal total probability per functional family.
        for slot in self.slots:
            bias = class_balanced_logits(list(slot.ops))
            with torch.no_grad():
                slot.alpha_op.copy_(bias)

        # --- Bias 1: tiny Identity bonus on every slot.
        for slot in self.slots:
            for i, op in enumerate(slot.ops):
                if op.__class__.__name__ == "IdentityOp":
                    with torch.no_grad():
                        slot.alpha_op[i] += 0.7

        # --- Bias 2: carrier-match nudge on slot[0] and slot[-1].
        carrier_bias_slots: list[Slot] = [self.slots[0]]
        if len(self.slots) > 1:
            carrier_bias_slots.append(self.slots[-1])
        # M14.13-fix-redux: include multi-input ops too (estimate their
        # output by feeding the XO into every input slot).  See the
        # matching note in :meth:`StageHybridSuperNet._warm_start_alpha_op`
        # for the rationale -- the previous skip excluded all the
        # ``mix:lo|div:N`` and ``ddsdiv:R`` LoopMotif recipes from the
        # carrier-match bias, which let the search collapse onto
        # off-target mixer recipes.  Sharper bonus formula (3.0 max
        # vs 2.0; 6× vs 2× slope) so an exact match dominates.
        for slot in carrier_bias_slots:
            for i, op in enumerate(slot.ops):
                # The bonus scores transform(f_xo). Only slot 0 is fed
                # from the reference. A PLL in the last slot does not
                # see f_xo, so the +3 reward there is not a real match.
                if slot is not self.slots[0] and getattr(op, "kind", "") == "real_pll":
                    continue
                n_in = max(int(getattr(op, "n_inputs", 1)), 1)
                f_inputs = [f_xo] * n_in
                try:
                    with torch.no_grad():
                        f_out = float(op.transform_carrier(f_inputs).mean())
                except Exception:  # noqa: BLE001
                    continue
                if f_out <= 0:
                    continue
                log_miss = abs(math.log10(max(f_out, 1.0) / max(target, 1.0)))
                bonus = max(-1.0, 3.0 - 6.0 * log_miss)
                with torch.no_grad():
                    slot.alpha_op[i] += bonus

        # --- Bias 3: extra Identity boost on the *middle* slots so the
        # chain naturally collapses once a viable carrier exists.
        for slot in list(self.slots)[1:-1] if len(self.slots) > 2 else []:
            for i, op in enumerate(slot.ops):
                if op.__class__.__name__ == "IdentityOp":
                    with torch.no_grad():
                        slot.alpha_op[i] += 0.5

        # Two-step plan, only when no one-slot op lands in band. Slot 0
        # then starts on the PLL a later catalog multiplier can finish.
        # The 2.4 / 10 / 14 GHz pools already contain that one-slot PLL,
        # so this branch does not move their initial argmax.
        relax_slot = self._warm_start_two_step(target)

        # Slots after the first default to bypass at the initial temperature.
        # One PLL at the reference, then a straight-through chain.
        # When the target needs a second stage, that stage's bypass prior
        # is 0.30 so the warmed doubler stays the argmax.
        for idx, slot in enumerate(list(self.slots)[1:], start=1):
            prior = 0.30 if idx == relax_slot else DOWNSTREAM_BYPASS_PRIOR
            _pin_bypass_probability(slot, prior, OPEN_DAG_TAU_START)

    def _warm_start_two_step(self, target_hz: float) -> int | None:
        """Start slot 0 on an intermediate PLL when nothing hits the target.

        The one-step carrier bonus scores ``transform(f_xo)``. A 20 GHz
        PLL is a full octave off a 40 GHz target, so that bonus stays
        below the bypass logit and the chain never leaves the reference.
        Pick the PLL whose output some one-input op in the next slot
        brings inside the carrier window, and place that PLL just above
        bypass. The finisher a 0 dBm PLL can drive is raised so it,
        rather than the bypass, is the initial argmax. The caller
        relaxes that slot's bypass prior.
        Returns the slot index to relax, or None.
        """
        if len(self.slots) < 2:
            return None
        target = float(target_hz)
        f_xo = torch.tensor([float(self.f_xo_hz)])
        slot0 = self.slots[0]
        carriers: list[float | None] = []
        for op in slot0.ops:
            n_in = max(int(getattr(op, "n_inputs", 1)), 1)
            try:
                with torch.no_grad():
                    f_out = float(op.transform_carrier([f_xo] * n_in).mean())
            except Exception:  # noqa: BLE001
                carriers.append(None)
                continue
            carriers.append(f_out)
            if f_out > 0.0 and abs(f_out - target) / target <= 0.05:
                return None
        slot1 = self.slots[1]
        best: tuple[float, int, list[int]] | None = None
        for i, f_mid in enumerate(carriers):
            if f_mid is None or f_mid <= 0.0:
                continue
            if getattr(slot0.ops[i], "kind", "") != "real_pll":
                continue
            f_mid_t = torch.tensor([float(f_mid)])
            finishers: list[int] = []
            for j, op in enumerate(slot1.ops):
                if int(getattr(op, "n_inputs", 1)) != 1:
                    continue
                if getattr(op, "kind", "") != "real_mult":
                    continue
                try:
                    with torch.no_grad():
                        f_out = float(op.transform_carrier([f_mid_t]).mean())
                except Exception:  # noqa: BLE001
                    continue
                if f_out > 0.0 and abs(f_out - target) / target <= 0.05:
                    finishers.append(j)
            if not finishers:
                continue
            miss = abs(math.log10(max(f_mid, 1.0) / max(target, 1.0)))
            if best is None or miss < best[0]:
                best = (miss, i, finishers)
        if best is None:
            return None
        identity = next(
            (k for k, op in enumerate(slot0.ops)
             if op.__class__.__name__ == "IdentityOp"),
            None,
        )
        identity_logit = (
            float(slot0.alpha_op[identity]) if identity is not None else 0.0
        )
        # One finisher has to own the non-bypass mass. Raising every
        # legal doubler by the same amount leaves bypass as the argmax,
        # because the 0.45 pin sits above each of them. Prefer the part
        # a ~0 dBm PLL output can actually drive.
        winner = min(
            best[2],
            key=lambda j: (_multiplier_drive_miss_db(slot1.ops[j]), j),
        )
        with torch.no_grad():
            slot0.alpha_op[best[1]] = max(
                float(slot0.alpha_op[best[1]]), identity_logit + 0.3,
            )
            # +8 still left the bypass logit above the doubler: hundreds of
            # other ops share the non-bypass mass at tau=2. +14 puts this
            # one part over the 0.30 bypass pin, so the initial argmax is
            # the two-stage chain.
            slot1.alpha_op[winner] = float(slot1.alpha_op[winner]) + 14.0
        return 1

    # --------------------------------------------------------- forward

    def forward(
        self,
        offsets_hz: torch.Tensor,
        *,
        tau: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[SpectrumObject, list[dict[str, torch.Tensor]]]:
        spec = _empty_spectrum(offsets_hz, self.f_xo_hz, self.batch)
        spec = self.xo(spec)
        prev_outputs = [spec]
        weight_logs: list[dict[str, torch.Tensor]] = []

        if self.source2 is not None:
            src2_spec, src2_w = self.source2(spec, tau=tau, generator=generator)
            prev_outputs.append(src2_spec)
            weight_logs.append({"source2": src2_w})

        for slot in self.slots:
            out, w = slot(prev_outputs, tau=tau, generator=generator)
            prev_outputs.append(out)
            weight_logs.append(w)

        # Optional depth Gumbel: pick which slot output feeds the OutAmp.
        slot_outputs = prev_outputs[(2 if self.source2 is not None else 1):]
        if self.alpha_depth is not None and len(slot_outputs) > 0:
            from dataclasses import replace as _replace

            w_d = gumbel_softmax(self.alpha_depth, tau, generator=generator)
            L_stack = torch.stack([s.L_lin    for s in slot_outputs], dim=0)
            f_stack = torch.stack([s.f_center for s in slot_outputs], dim=0)
            sp_stack = torch.stack([s.spurs   for s in slot_outputs], dim=0)
            L_mix = (w_d.view(-1, 1, 1) * L_stack).sum(dim=0)
            f_w = w_d.view(-1, *([1] * (f_stack.ndim - 1)))
            f_mix = _geometric_carrier(f_w, f_stack)
            sp_mix = (w_d.view(-1, 1, 1) * sp_stack).sum(dim=0)
            final_in = _replace(slot_outputs[-1], L_lin=L_mix, f_center=f_mix, spurs=sp_mix)
            weight_logs.append({"depth": w_d})
        else:
            final_in = prev_outputs[-1]

        out = self.out_amp(final_in)
        return out, weight_logs

    @property
    def expected_carrier_hz(self) -> float:
        with torch.no_grad():
            offsets = torch.logspace(2.0, 7.0, 32)
            spec, _ = self.forward(offsets, tau=0.2)
            return float(spec.f_center.mean())

    # ----------------------------------------------------- physical_loss
    # (M14.12) Aggregate constraint penalties across every leaf RFNode
    # in the supernet so the bilevel trainer can push leaf parameters
    # toward physically realisable values (e.g. DDS f_out < f_clk/2).
    # Pre-fix the trainer only saw ``_spec_loss`` (jitter / spur /
    # carrier) so DDS leaves could drift to f_out > f_clk/2 with no
    # gradient pressure -- the M14.11-fix Bug E pathology the user
    # reported as "DDS 输入 1.04G 输出 1.2G" originated here.
    #
    # We sum unconditionally (rather than soft-mixing by α weights)
    # so every op in the pool is nudged toward realism even when not
    # currently selected -- this keeps argmax / sample exports clean
    # regardless of which op the search ends up picking.

    def physical_loss(self) -> torch.Tensor:
        loss = torch.zeros((), dtype=torch.float32)
        for mod in (self.xo, self.out_amp):
            fn = getattr(mod, "physical_loss", None)
            if callable(fn):
                term = fn()
                if term is not None and torch.is_tensor(term):
                    loss = loss + term.to(loss.dtype).mean()
        if self.source2 is not None:
            for mod in (self.source2.xo2, self.source2.dds2):
                fn = getattr(mod, "physical_loss", None)
                if callable(fn):
                    term = fn()
                    if term is not None and torch.is_tensor(term):
                        loss = loss + term.to(loss.dtype).mean()
        for slot in self.slots:
            for op in slot.ops:
                term = op.physical_loss()
                if term is not None and torch.is_tensor(term):
                    loss = loss + term.to(loss.dtype).mean()
        return loss

    def wired_constraint_loss(self) -> torch.Tensor:
        """Nyquist hinge on the clock that was actually wired this forward.

        Weighted by the slot's operator mixture, so the architecture step
        sees it. ``physical_loss`` still reads the leaf clock parameter,
        which the forward has already released.
        """
        loss = torch.zeros((), dtype=torch.float32)
        for slot in self.slots:
            term = getattr(slot, "_wired_hinge", None)
            if term is not None and torch.is_tensor(term):
                loss = loss + term.to(loss.dtype).mean()
        return loss

    def argmax_carrier_hz(self) -> float:
        """Closed-form carrier through the argmax-discretised chain.

        Mirrors :meth:`export_flow_graph` exactly: 2-input ops (Mixer)
        whose ``argmax_pred`` collapses to the immediate predecessor are
        rerouted to the next-newer slot output, so the predicted carrier
        matches what the DAG executor will actually produce.
        """
        with torch.no_grad():
            f = torch.full((self.batch,), self.f_xo_hz)
            prev_f = [f]
            if self.source2 is not None:
                f2 = torch.full((self.batch,),
                                self.source2.argmax_carrier_hz(self.f_xo_hz))
                prev_f.append(f2)
            slot_carriers: list[torch.Tensor] = []
            max_slot_idx = self.argmax_depth_idx()
            for i, slot in enumerate(self.slots):
                if i > max_slot_idx:
                    break
                idx_op = slot.argmax_op_idx()
                op = slot.ops[idx_op]
                f_in: list[torch.Tensor] = [prev_f[-1]]
                n_in = int(getattr(op, "n_inputs", 1))
                if n_in >= 2:
                    second_f = _pick_distinct_pred_carrier(
                        prev_f, slot.argmax_pred_idx(), [prev_f[-1]],
                    )
                    f_in.append(second_f)
                if n_in >= 3:
                    third_f = _pick_distinct_pred_carrier(
                        prev_f, slot.argmax_pred2_idx(), f_in,
                    )
                    f_in.append(third_f)
                f_new = op.transform_carrier(f_in)
                prev_f.append(f_new)
                # Identity slots don't materialise as a downstream node, so
                # they shouldn't shift the carrier accumulator either.
                if op.kind != "identity":
                    slot_carriers.append(f_new)
            if slot_carriers:
                return float(slot_carriers[-1].mean())
            return float(prev_f[-1].mean())

    def _last_non_identity_slot_idx(self) -> int:
        """Largest slot index whose argmax op is not Identity, or ``-1``."""
        last = -1
        for i, slot in enumerate(self.slots):
            if slot.chosen_kind() != "identity":
                last = i
        return last

    def argmax_depth_idx(self) -> int:
        """Effective depth (slot index) after argmax discretisation.

        We **never** terminate the chain before the last non-Identity slot:
        otherwise the depth Gumbel can prune away the very ops that the op
        Gumbel selected, producing a graph whose carrier collapses to the
        XO. The effective depth is therefore
        ``max(alpha_depth.argmax(), last_non_identity_slot_idx)``.
        """
        last_useful = self._last_non_identity_slot_idx()
        override = getattr(self, "_forced_depth_idx", None)
        if override is not None:
            base = int(override)
        elif self.alpha_depth is None:
            base = len(self.slots) - 1
        else:
            with torch.no_grad():
                base = int(self.alpha_depth.argmax())
        return max(base, last_useful, 0)

    def sample_and_export(
        self,
        generator: torch.Generator | None = None,
        *,
        temperature: float = 1.0,
    ) -> FlowGraph:
        """Export a FlowGraph by *sampling* each slot's op / predecessor
        (and ``α_depth`` / ``source2`` kind when applicable) from the
        trained α distributions instead of argmax (M14.7-fix Bug 3)."""
        slot_picks = [
            slot.sample_discrete_indices(
                generator=generator, temperature=temperature,
            )
            for slot in self.slots
        ]  # each entry is (op_idx, pred_idx, pred2_idx)
        src2_pick: str | None = None
        if self.source2 is not None:
            src2_pick = self.source2.sample_kind(
                generator=generator, temperature=temperature,
            )
        depth_pick: int | None = None
        if self.alpha_depth is not None:
            with torch.no_grad():
                logits = self.alpha_depth / max(float(temperature), 1e-3)
                probs = torch.softmax(logits, dim=0)
                depth_pick = int(
                    torch.multinomial(probs, 1, generator=generator).item()
                )
        try:
            for slot, (op_i, pred_i, pred2_i) in zip(self.slots, slot_picks):
                slot.push_sampled_choice(op_i, pred_i, pred2_i)
            if src2_pick is not None:
                self.source2.push_sampled_kind(src2_pick)
            if depth_pick is not None:
                self._forced_depth_idx = int(depth_pick)
            return self.export_flow_graph()
        finally:
            for slot in self.slots:
                slot.pop_sampled_choice()
            if self.source2 is not None:
                self.source2.pop_sampled_kind()
            if hasattr(self, "_forced_depth_idx"):
                delattr(self, "_forced_depth_idx")

    # --------------------------------------------------------- export

    def export_flow_graph(self) -> FlowGraph:
        """Bake the argmax DAG to a flat :class:`FlowGraph`.

        * Identity slots are dropped.
        * Mixer's second input falls back to the next-newer slot output
          whenever ``argmax_pred`` collapses to the primary.
        * If a second source is enabled and selected (xo2/dds2), an
          extra source node is emitted as predecessor index 1.
        * If depth Gumbel is enabled, only slots up to the chosen
          depth are emitted (later slots are pruned).
        """
        nodes: list[NodeInstance] = []
        edges: list[Edge] = []

        carrier_xo = self.f_xo_hz
        nodes.append(NodeInstance(
            id="xo", type="ReferenceOscillator",
            params=_params(self.xo, carrier_hz=carrier_xo),
            position=(0.0, 0.0),
        ))
        slot_outputs: list[tuple[str, str]] = [("xo", "noise")]   # (node_id, port)

        # ----- second source (M13.4)
        if self.source2 is not None:
            kind = self.source2.argmax_kind()
            if kind == "xo2":
                nodes.append(NodeInstance(
                    id="xo2", type="ReferenceOscillator",
                    params=_params(self.source2.xo2, carrier_hz=self.f_xo2_hz),
                    position=(0.0, -2.0),
                ))
                slot_outputs.append(("xo2", "noise"))
            elif kind == "dds2":
                nodes.append(NodeInstance(
                    id="dds2", type="DDS",
                    params=_params(self.source2.dds2, carrier_hz=self.f_dds2_hz),
                    position=(0.0, -2.0),
                ))
                slot_outputs.append(("dds2", "noise"))
            # silence: nothing emitted, slot_outputs unchanged.

        # ----- depth pruning (M13.4)
        max_slot_idx = (
            self.argmax_depth_idx() if self.alpha_depth is not None
            else len(self.slots) - 1
        )

        x = 2.0
        for i, slot in enumerate(self.slots):
            if i > max_slot_idx:
                break
            idx_op = slot.argmax_op_idx()
            op = slot.ops[idx_op]
            node = op.export_node(f"slot_{i}", (x, 0.0))
            if node is None:
                continue
            nodes.append(node)
            prev_id, prev_port = slot_outputs[-1]
            chain_prev = (prev_id, prev_port)
            slot_id = f"slot_{i}"
            edges.append(Edge(prev_id, prev_port, slot_id, op.input_port))
            n_in = int(getattr(op, "n_inputs", 1))
            used_ports: set[tuple[str, str]] = {chain_prev}
            if n_in >= 2:
                src2 = _resolve_slot_input_source(
                    slot_outputs, slot.argmax_pred_idx(),
                    chain_prev=chain_prev, already_used=used_ports,
                )
                used_ports.add(src2)
                edges.append(Edge(
                    src2[0], src2[1], slot_id, op.second_input_port,
                ))
            if n_in >= 3:
                src3 = _resolve_slot_input_source(
                    slot_outputs, slot.argmax_pred2_idx(),
                    chain_prev=chain_prev, already_used=used_ports,
                )
                edges.append(Edge(
                    src3[0], src3[1], slot_id, op.third_input_port,
                ))
            slot_outputs.append((slot_id, op.output_port))
            x += 2.0

        nodes.append(NodeInstance(
            id="amp_out", type="RFAmplifier",
            params=_params(self.out_amp), position=(x, 0.0),
        ))
        prev_id, prev_port = slot_outputs[-1]
        edges.append(Edge(prev_id, prev_port, "amp_out", "rf_in"))

        carrier = self.argmax_carrier_hz()
        meta = {
            "source":             "m13_open_dag",
            "template":           "open_dag_supernet",
            "default_carrier_hz": float(carrier),
            "output_node_id":     "amp_out",
            "f_xo_hz":            float(self.f_xo_hz),
            "n_slots":            int(len(self.slots)),
            "offsets":            {"f_min": 10.0, "f_max": 1.0e8,
                                   "resolution": 256},
        }
        if self.source2 is not None:
            meta["second_source"] = self.source2.argmax_kind()
        if self.alpha_depth is not None:
            meta["chosen_depth"] = int(max_slot_idx + 1)
        return FlowGraph(nodes=nodes, edges=edges, meta=meta)

    def chosen_summary(self) -> dict[str, str]:
        out: dict[str, str] = {
            "f_xo_hz":      f"{self.f_xo_hz:.3e}",
            "f_carrier_hz": f"{self.argmax_carrier_hz():.3e}",
        }
        if self.source2 is not None:
            out["source2"] = self.source2.argmax_kind()
        if self.alpha_depth is not None:
            out["depth"] = str(self.argmax_depth_idx() + 1)
        max_slot_idx = (
            self.argmax_depth_idx() if self.alpha_depth is not None
            else len(self.slots) - 1
        )
        for i, slot in enumerate(self.slots):
            if i > max_slot_idx:
                break
            kind = slot.chosen_kind()
            out[f"slot_{i}"] = kind
            op = slot.ops[slot.argmax_op_idx()]
            n_in = int(getattr(op, "n_inputs", 1))
            if n_in >= 2:
                out[f"slot_{i}_pred"] = str(slot.argmax_pred_idx())
            if n_in >= 3:
                out[f"slot_{i}_pred2"] = str(slot.argmax_pred2_idx())
        return out

    def novelty_signature(self) -> str:
        """Compact label of the discretised topology (op kinds + 2-in edges)."""
        parts: list[str] = []
        if self.source2 is not None:
            kind = self.source2.argmax_kind()
            if kind != "silence":
                parts.append(f"src2={kind}")
        max_slot_idx = (
            self.argmax_depth_idx() if self.alpha_depth is not None
            else len(self.slots) - 1
        )
        for i, slot in enumerate(self.slots):
            if i > max_slot_idx:
                break
            kind = slot.chosen_kind()
            if kind == "identity":
                continue
            op = slot.ops[slot.argmax_op_idx()]
            n_in = int(getattr(op, "n_inputs", 1))
            if n_in >= 3:
                parts.append(
                    f"{kind}<-{slot.argmax_pred_idx()},{slot.argmax_pred2_idx()}"
                )
            elif n_in == 2:
                parts.append(f"{kind}<-{slot.argmax_pred_idx()}")
            else:
                parts.append(kind)
        sig = "->".join(parts) if parts else "empty"
        if self.alpha_depth is not None:
            sig = f"d{self.argmax_depth_idx()+1}|{sig}"
        return sig


# ============================================================ training


@dataclass
class OpenDAGTrainHistory:
    losses:           list[float]
    taus:             list[float]
    expected_carrier: list[float]
    final_summary:    dict[str, str]
    final_loss:       float
    novelty:          str


def _spec_loss(
    spec_obj: SpectrumObject,
    *,
    spec: DesignSpec,
    f_actual_hz: torch.Tensor,
) -> torch.Tensor:
    """Same formulation as ``cell_supernet._spec_loss_for_cell``."""
    import math
    f_low, f_high = spec.jitter_band_hz
    in_band = (spec_obj.offsets >= float(f_low)) & (spec_obj.offsets <= float(f_high))
    f = spec_obj.offsets[in_band]
    L = spec_obj.L_lin[..., in_band]
    # A Nyquist-illegal DDS can overflow the PSD to +inf. Replace that
    # with a 0 dBc/Hz floor so the architecture step still receives a
    # finite gradient instead of a cleared backward pass.
    L = torch.nan_to_num(L, nan=1.0, posinf=1.0, neginf=0.0)
    df = f[1:] - f[:-1]
    integ = 0.5 * (L[..., 1:] + L[..., :-1])
    sigma_phi2 = 2.0 * (integ * df).sum(dim=-1)
    omega0 = 2.0 * math.pi * f_actual_hz
    sigma_t = (sigma_phi2 / (omega0 ** 2 + 1e-30)).clamp_min(0.0).sqrt()
    sigma_t = torch.nan_to_num(sigma_t, nan=1.0e-6, posinf=1.0e-6, neginf=1.0e-6)
    jitter_loss = torch.log10(
        sigma_t.clamp_min(1e-30) / float(spec.jitter_seconds_target),
    ).clamp_min(0.0).mean()

    f_target = float(spec.f_carrier_hz)
    f_actual_safe = f_actual_hz.clamp_min(1.0)
    log_ratio = torch.log10(f_actual_safe / f_target)
    rel_err = (f_actual_hz - f_target) / f_target
    # M14.13-fix-redux2: pre-fix the carrier_loss above was tiny when
    # the actual carrier was within ~50 % of target (e.g. 2.04 GHz vs
    # 2.4 GHz target → log_ratio² = 0.005), so the bilevel optimizer
    # had no incentive to push the last 15 % home -- it would happily
    # settle on a multi-stage hybrid that landed near-target with low
    # jitter rather than the obvious single integer-N PLL hitting the
    # target exactly.  We add a TOLERANCE HINGE: anything outside the
    # user's stated tolerance pays an additional penalty proportional
    # to ``|rel_err|`` (linear, not log), so a 15 % miss costs 0.15
    # vs the tolerance and an extra ``carrier_weight × 0.10`` of
    # composite loss, giving the optimizer a real gradient toward
    # exact match.
    tol_frac = float(getattr(spec, "f_carrier_tolerance", 0.0)) or 0.05
    abs_err = rel_err.abs()
    tol_hinge = (abs_err - tol_frac).clamp_min(0.0)
    carrier_loss = (
        (log_ratio ** 2).mean()
        + 0.1 * (rel_err ** 2).clamp_max(1.0).mean()
        + tol_hinge.mean()
    )

    mask_loss = jitter_loss.new_zeros(())
    if spec.pn_mask_dbc_hz:
        L_dbc = 10.0 * torch.log10(spec_obj.L_lin.clamp_min(1e-30))
        for off_hz, target_dbc in spec.pn_mask_dbc_hz.items():
            idx = int(torch.argmin((spec_obj.offsets - float(off_hz)).abs()))
            actual = L_dbc[..., idx].mean()
            excess = (actual - float(target_dbc)).clamp_min(0.0)
            mask_loss = mask_loss + excess / 10.0

    # Table II ceiling S_0. Same normalization as scoring._spur_hinge:
    # one loss unit is 10 dB over the ceiling, then weighted by w_S.
    # An empty spur grid is −300 dBc and pays nothing. A non-finite
    # spur is stood in at 0 dBc so the architecture step still gets a
    # finite gradient instead of a cleared backward.
    spur_dbc = 10.0 * torch.log10(spec_obj.spurs.clamp_min(1e-30))
    spur_dbc = torch.nan_to_num(spur_dbc, nan=-300.0, posinf=0.0, neginf=-300.0)
    worst_spur = spur_dbc.amax(dim=-1)
    spur_loss = (
        (worst_spur - float(spec.max_spur_dbc_target)) / 10.0
    ).clamp_min(0.0).mean()

    w = spec.weights
    return (
        float(w.get("jitter", 1.0))   * jitter_loss
        + float(w.get("mask", 0.5))   * mask_loss
        + float(w.get("carrier", 2.0)) * carrier_loss
        + float(w.get("spur", 0.8))    * spur_loss
    )


def train_open_dag_supernet(
    supernet: OpenDAGCellSuperNet,
    *,
    offsets_hz: torch.Tensor | None = None,
    n_steps: int = 300,
    lr_theta: float = 5.0e-3,
    lr_alpha: float = 5.0e-2,
    tau_start: float = OPEN_DAG_TAU_START,
    tau_end: float = OPEN_DAG_TAU_END,
    seed: int | None = None,
    verbose: bool = False,
    log_every: int = 25,
    mu_violation: float | None = None,
    checkpoint_callback=None,
    checkpoint_every: int = 25,
) -> OpenDAGTrainHistory:
    """Bilevel θ/α Adam training for the open-DAG cell super-net.

    ``mu_violation`` (M14.12 / FRDS-PC ``lambda_phys``) scales the
    aggregated leaf-node ``physical_loss`` term added to ``_spec_loss``.
    When omitted, reads ``DesignSpec.lambda_phys`` (default 0.5).
    Set to 0.0 to recover pre-M14.12 behaviour for ablation experiments.

    ``checkpoint_callback`` (TA1, research plan §4.1): optional callable
    invoked every ``checkpoint_every`` steps (and on the final step) with
    ``{"step", "tau", "soft_loss", "soft_carrier_hz", "supernet"}``.
    Callbacks must restore any temporary state before returning (see
    ``train_stage_hybrid_supernet``).
    """
    from rfnn.search.gumbel import anneal_tau_cosine
    from rfnn.search.physics_consistency import resolve_lambda_phys

    if mu_violation is None:
        mu_violation = resolve_lambda_phys(supernet.design_spec, default=0.5)
    else:
        mu_violation = float(mu_violation)

    if offsets_hz is None:
        offsets_hz = torch.logspace(1.0, 8.0, 256)

    alpha_params: list[nn.Parameter] = []
    for slot in supernet.slots:
        alpha_params.append(slot.alpha_op)
        alpha_params.append(slot.alpha_pred)
        alpha_params.append(slot.alpha_pred2)
    alpha_set = {id(p) for p in alpha_params}
    theta_params = [p for p in supernet.parameters() if id(p) not in alpha_set]

    opt_theta = torch.optim.Adam(theta_params, lr=lr_theta) if theta_params else None
    opt_alpha = torch.optim.Adam(alpha_params, lr=lr_alpha)

    gen: torch.Generator | None = None
    if seed is not None:
        gen = torch.Generator(device=offsets_hz.device).manual_seed(int(seed))

    hist = OpenDAGTrainHistory(
        losses=[], taus=[], expected_carrier=[],
        final_summary={}, final_loss=float("inf"), novelty="",
    )

    for step in range(int(n_steps)):
        tau = anneal_tau_cosine(
            step, epochs=int(n_steps), tau_start=tau_start, tau_end=tau_end,
        )

        # ----- θ step
        if opt_theta is not None:
            opt_theta.zero_grad(set_to_none=True)
            spec_out, _ = supernet(offsets_hz, tau=tau, generator=gen)
            loss = _spec_loss(
                spec_out, spec=supernet.design_spec,
                f_actual_hz=spec_out.f_center.mean(),
            )
            if mu_violation > 0:
                loss = loss + float(mu_violation) * (
                    supernet.physical_loss() + supernet.wired_constraint_loss()
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(theta_params, max_norm=10.0)
            opt_theta.step()
        else:
            spec_out, _ = supernet(offsets_hz, tau=tau, generator=gen)
            loss = _spec_loss(
                spec_out, spec=supernet.design_spec,
                f_actual_hz=spec_out.f_center.mean(),
            )

        # ----- α step (fresh sample). Leaf-parameter ``physical_loss``
        # stays on the θ step. The wired-clock hinge is included here:
        # it is the only term that tells α a selected DDS violates
        # f_out ≤ nyquist_ratio · f_clk of the clock actually attached.
        opt_alpha.zero_grad(set_to_none=True)
        spec_out_a, _ = supernet(offsets_hz, tau=tau, generator=gen)
        loss_a = _spec_loss(
            spec_out_a, spec=supernet.design_spec,
            f_actual_hz=spec_out_a.f_center.mean(),
        )
        if mu_violation > 0:
            loss_a = loss_a + float(mu_violation) * supernet.wired_constraint_loss()
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(alpha_params, max_norm=5.0)
        opt_alpha.step()

        hist.losses.append(float(loss.detach()))
        hist.taus.append(float(tau))
        hist.expected_carrier.append(float(spec_out.f_center.mean().detach()))

        if verbose and (step % log_every == 0 or step == n_steps - 1):
            print(
                f"  step {step:4d}  τ={tau:.2f}  loss={float(loss):.4f}  "
                f"E[fc]={float(spec_out.f_center.mean()):.3e}  "
                f"slots=[{','.join(s.chosen_kind() for s in supernet.slots)}]"
            )

        if checkpoint_callback is not None and (
            step % max(int(checkpoint_every), 1) == 0
            or step == int(n_steps) - 1
        ):
            checkpoint_callback({
                "step": int(step),
                "tau": float(tau),
                "soft_loss": hist.losses[-1],
                "soft_carrier_hz": hist.expected_carrier[-1],
                "supernet": supernet,
            })

    hist.final_summary = supernet.chosen_summary()
    hist.final_loss = hist.losses[-1] if hist.losses else float("inf")
    hist.novelty = supernet.novelty_signature()
    return hist


# ============================================================ helpers


def _pick_f_xo(f_carrier_hz: float) -> float:
    """Choose XO so a *single* Mult/PLL step in the rich ladder can reach
    the target whenever possible.

    The rich-pool Mult ladder tops out at ×24 and the PllLoop ladder at
    ×256, but a long multi-step Mult chain is much harder for the bilevel
    optimiser to converge than a single step (gradients dilute through
    successive softmixes, and noise blows up by ``20·log10(N_total)``).
    We therefore bias toward the smallest standard XO whose ratio to the
    target is ≤ 24 (covered in one Mult step) — and fall back to PLL
    territory only when even 2 GHz can't get the ratio under 24.
    """
    for f_xo in (10.0e6, 100.0e6, 200.0e6, 250.0e6, 500.0e6, 1.0e9, 2.0e9):
        if f_carrier_hz / f_xo <= 24.0:
            return f_xo
    return 2.0e9


_DDS_MAX_REALISTIC_HZ: float = 1.5e9
"""Maximum DDS output frequency that is physically reasonable for current
commercial parts (high-end DDS top out near 1.5–2 GHz output). Anything
above this should be reached by a Mult / PLL ladder downstream of the DDS,
not by a single direct-synthesis DDS at the target frequency.
"""


def _pick_dds_targets(f_target_hz: float) -> tuple[float, ...]:
    """Spec-aware DDS retiming pool, capped at realistic DDS output frequencies.

    Always include 100 MHz / 250 MHz / 1 GHz as generic "clean reference"
    rungs for hybrid designs. If the *target* itself is below the realistic
    DDS ceiling, also include direct-synthesis options at f/2 and f/1 so the
    search can land on the carrier in a single step. Values above the
    ``_DDS_MAX_REALISTIC_HZ`` ceiling are dropped — high-frequency carriers
    must be reached via Mult / PLL / Mixer ladders that the rich op pool
    already exposes.
    """
    near = float(f_target_hz)
    options: set[float] = {100.0e6, 250.0e6, 1.0e9}
    for f in (near * 0.5, near, near * 2.0):
        if f <= _DDS_MAX_REALISTIC_HZ:
            options.add(max(f, 50.0e6))
    return tuple(sorted(options))
