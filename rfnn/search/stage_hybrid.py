"""Stage-wise hybrid super-net (M13.3).

Stack three independently-Gumbel-selected mini open-DAG cells in
series:

    XO -> [REFERENCE STAGE] -> [SYNTHESIS STAGE] -> [OUTPUT STAGE] -> OutAmp

Each stage owns its own slots (with its own op pool tailored to the
stage's role in a typical frequency-synthesis chain). Concretely:

* ``reference`` stage -- short (1-2 slots), op pool emphasises
  *clean-up* operations (Identity / Amp / Filter / low-N PLL / low-rate
  DDS retiming) that improve a noisy XO without large carrier swings.
* ``synthesis`` stage -- the carrier-translation backbone (3-4 slots),
  op pool offers the full Mult / DDS / Mixer / PLL ladder so the
  network can land on the requested target carrier.
* ``output`` stage -- conditioning (1-2 slots), op pool is
  Identity / Amp / Filter / PhaseShifter for the final delivery.

Compared to :class:`rfnn.search.open_dag_supernet.OpenDAGCellSuperNet`:

* OpenDAG searches **one** flat sequence of cells with the *same* op
  pool everywhere; cross-stage transitions (e.g. "DDS clean reference
  -> PLL synthesis -> filter") are reachable but every slot must
  consider every op every step, which dilutes the alpha gradients.
* StageHybrid bakes the macroscopic structure -- "reference grade",
  "synthesis grade", "output grade" -- into the topology and lets
  Gumbel pick within each stage independently. This makes it much
  easier to find clean cross-family hybrids like
  ``DDS-cleaned XO -> PLL synthesis -> output filter`` or
  ``XO -> DDS direct -> distribution`` without the search getting
  stuck in a single-family local optimum.

The exported :class:`FlowGraph` is a flat DAG: nodes are emitted
stage-by-stage with stable IDs ``ref0``, ``ref1``, ``syn0``, ...,
``out0``, ``out1``, ``amp_out`` and the chain is wired by single
edges between adjacent surviving nodes (Identity slots are dropped).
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
    AmpOp,
    CellOp,
    DDSOp,
    FilterOp,
    IdentityOp,
    MixerOp,
    MultOp,
    OffsetPllLoopOp,
    PllLoopOp,
    PSOp,
    default_loop_motif_pool,
    op_pool_kinds,
)
from rfnn.search.family_sim import _empty_spectrum, _params
from rfnn.search.open_dag_supernet import (
    OpenDAGTrainHistory,
    Slot,
    _pick_distinct_pred_carrier,
    _pick_dds_targets,
    _pick_f_xo,
    _resolve_slot_input_source,
    _spec_loss,
)

if TYPE_CHECKING:
    from rfnn.components.library_loader import ComponentLibrary
    from rfnn.search.spec import DesignSpec


# ============================================================ stage op pools


def _reference_op_pool(batch: int = 1, *, f_xo_hz: float = 100.0e6) -> list[CellOp]:
    """Clean-up oriented op pool for the reference stage.

    The filter cutoff tracks ``f_xo_hz`` (M14.11-fix Bug B) so a
    reference-cleanup filter on a 100 MHz XO has its ~100 MHz passband,
    not the legacy hard-coded 100 MHz that silently became out-of-band
    when callers ran XO at 250 MHz / 1 GHz.

    M14.14-fix Bug F: the previous DDS clean-up options were hard-coded
    at 100 MHz / 250 MHz regardless of XO frequency.  When the search
    picked a 1 GHz XO (e.g. for a 15 GHz target) and the ref stage
    sampled DDS@100M, the carrier chain *collapsed* from 1 GHz down to
    100 MHz before the synthesis stage even got to multiply.  The
    synthesis ``N=15`` injection (correct for 1 GHz × 15) then landed
    on a 100 MHz reference, yielding 1.5 GHz instead of 15 GHz.
    Fix: DDS clean-up f_out tracks the XO and is only enabled when
    XO ≤ 200 MHz (the regime where DDS is genuinely useful).  At higher
    XOs we substitute carrier-preserving filter variants of the same
    pool size so alpha-dimensionality stays constant.
    """
    f_xo = float(f_xo_hz)
    pool: list[CellOp] = [
        IdentityOp(),
        AmpOp(batch=batch),
        FilterOp(batch=batch, target_carrier_hz=f_xo),
    ]
    if f_xo <= 200.0e6:
        # DDS clean-up: f_out kept just below XO Nyquist (DDS f_clk is
        # the wired XO; a generous 0.4 × XO factor leaves headroom for
        # phase-truncation spurs without crowding the alias band).
        f_dds_lo = max(1.0e6, min(100.0e6, f_xo * 0.4))
        f_dds_hi = max(1.0e6, min(250.0e6, f_xo * 0.45))
        pool.append(DDSOp(f_dds_lo, batch=batch))
        pool.append(DDSOp(f_dds_hi, batch=batch))
    else:
        # XO too high for DDS clean-up to be meaningful.  Replace the
        # two DDS slots with carrier-preserving filter variants so the
        # ref stage can never accidentally collapse the carrier chain.
        pool.append(FilterOp(batch=batch, target_carrier_hz=f_xo * 0.7))
        pool.append(FilterOp(batch=batch, target_carrier_hz=f_xo * 1.5))
    pool.append(PllLoopOp(8,  batch=batch))   # low-N XO clean-up loop
    pool.append(PllLoopOp(16, batch=batch))
    return pool


def _synthesis_op_pool(
    batch: int = 1, f_target_hz: float = 1.0e9,
    f_xo_hz: float = 100.0e6,
    real_ops: list[CellOp] | None = None,
) -> list[CellOp]:
    """Carrier-translation op pool for the synthesis stage.

    DDS targets adapt to ``f_target_hz`` (capped at the realistic DDS
    ceiling, see :func:`_pick_dds_targets`) so the search has a chance to
    land near the requested carrier without going through a long
    multiplier ladder. PllLoop ops get a per-spec ``f_ref_hint_hz`` so
    the internal Leeson VCO model is biased to a physically meaningful
    operating point near ``f_target_hz`` (instead of the generic 1 GHz
    default that under-reports PN at multi-GHz outputs).

    M14.8 (sub-GHz emergence fix): the LoopMotif divide / mult-divide
    ladders are picked by ``f_target_hz`` band.  The original ladder
    ``(16, 32, 64, 96, 128, 192, 256)`` was tuned for multi-GHz targets
    (100 MHz XO × N → 1.6-25.6 GHz output); applying it unchanged at a
    250 MHz target overshoots the carrier by 6-100×, the search drops
    every LoopMotif candidate as out-of-tolerance and collapses onto a
    pure DDS chain.  Switching to a low-N ladder
    ``(2, 3, 4, 5, 6, 8, 10, 16, 32)`` for ``f_target_hz < 1.5 GHz``
    re-opens the door to integer-N PLL, mult-feedback and offset-mixer
    recipes that are physically meaningful at sub-GHz outputs.
    """
    pll_f_ref = max(50.0e6, float(f_target_hz) / 32.0)
    pool: list[CellOp] = [
        IdentityOp(),
        # An in-band lowpass for the synthesis stage (M14.11-fix Bug B).
        # Without this the search would never have a filter sized for
        # the synthesis band.
        FilterOp(batch=batch, target_carrier_hz=float(f_target_hz)),
    ]
    # M14.14-fix Bug G3: inject the target-derived N into the *base*
    # MultOp ladder too (not just the LoopMotif feedback ladder), so a
    # single direct ``×N`` recipe is reachable when the user's XO/target
    # ratio is unusually high.  Otherwise a 100 MHz XO + 20 GHz target
    # (ratio 200) had ``MultOp`` capped at ×24 and only LoopMotif
    # ``div:200`` could land the carrier -- and LoopMotif ratios above
    # ~64 are dominated by N² noise multiplication, so the search would
    # silently abandon the ratio and converge onto a degenerate config.
    mult_n_set = {2, 3, 4, 6, 8, 12, 16, 24}
    n_direct_pre = int(round(float(f_target_hz) / float(f_xo_hz)))
    if 4 <= n_direct_pre <= 256:
        mult_n_set.add(n_direct_pre)
    for n in sorted(mult_n_set):
        pool.append(MultOp(int(n), batch=batch))
    for f in _pick_dds_targets(f_target_hz):
        pool.append(DDSOp(float(f), batch=batch))
    pool.append(MixerOp(batch=batch))
    # M14.7: replace the hand-rolled PllLoopOp / OffsetPllLoopOp ladders
    # with the unified LoopMotif pool.  The ladder covers the same PLL
    # divide ratios *and* additionally surfaces feedback-multiplier,
    # DDS-as-fractional-divider and mixed offset+DDS recipes (≈15 new
    # configurations) so the search can discover those topologies on
    # its own.  PllLoopOp / OffsetPllLoopOp remain importable but are
    # no longer added to the synthesis pool by default.
    if float(f_target_hz) < 1.5e9:
        # Sub-GHz / low-GHz target: use a low-N ladder so a
        # 100 MHz XO × N (or DDS-clean reference × N) actually lands
        # near the target.  Without this, every recipe overshoots by
        # 5-100× and the search prunes them all on carrier_mismatch.
        div_ladder = (2, 3, 4, 5, 6, 8, 10, 16, 32)
        offset_div_ladder = (2, 4, 8, 16)
        mult_div_ladder = ((2, 4), (2, 6), (3, 6), (4, 8))
        dds_ratios = (2.5, 4.5, 8.5, 16.5)
    else:
        # Multi-GHz target: keep the original M14.7 ladder.
        div_ladder = (16, 32, 64, 96, 128, 192, 256)
        offset_div_ladder = (16, 32, 64)
        mult_div_ladder = ((2, 32), (4, 16), (8, 8))
        dds_ratios = (16.5, 32.5, 64.25, 128.5)
    # M14.13-fix (search): inject target-derived N values so a SIMPLE
    # integer-N PLL @ ``f_target = N × f_xo`` is always available in
    # the search space.  Without this the user's 2.4 GHz target with a
    # 100 MHz XO had NO ``×24`` recipe in the ladder (16 and 32 are
    # there but not 24), so the search could never propose the obvious
    # answer "single PLL @ N=24".
    #
    # M14.14-fix: previously this used a HARD-CODED 100 MHz reference
    # assumption.  When the search picked a different XO (e.g. 1 GHz
    # for a 15 GHz target via ``_pick_f_xo``), the injected N was
    # off by 10× and the ladder still lacked the right ratio
    # (15 GHz / 1 GHz = 15, not 150) -- so the search would converge
    # on the closest available divider (e.g. 16 -> 16 GHz output)
    # and miss the spec by 1 GHz.  Now ``f_xo_hz`` is plumbed in
    # from the SuperNet.
    n_direct = int(round(float(f_target_hz) / float(f_xo_hz)))
    if 4 <= n_direct <= 256:
        div_ladder = tuple(sorted(set(div_ladder) | {n_direct}))
        offset_div_ladder = tuple(sorted(set(offset_div_ladder) | {n_direct}))
    # Same idea for multipliers: ensure the chain can reach the target
    # via a single big multiplier when one fits the available ladder.
    # MultOp is added at the call site (line ~134); we inject the
    # missing N here through the loop_motif pool's mult_div_ladder.
    if 4 <= n_direct <= 64:
        mult_div_ladder = tuple(set(mult_div_ladder) | {(1, n_direct)})
    pool.extend(default_loop_motif_pool(
        batch=batch,
        f_target_hz=float(f_target_hz),
        f_ref_hint_hz=pll_f_ref,
        div_ladder=div_ladder,
        offset_div_ladder=offset_div_ladder,
        mult_div_ladder=mult_div_ladder,
        dds_ratios=dds_ratios,
    ))
    if real_ops:
        _SYN_REAL_KINDS = frozenset({
            "real_pll", "real_mult", "real_mixer", "real_dds",
            "real_div", "real_pfd", "real_wb_synth",
        })
        pool.extend(op for op in real_ops if getattr(op, "kind", "") in _SYN_REAL_KINDS)
    return pool


def _output_op_pool(
    batch: int = 1, *, f_target_hz: float = 1.0e9,
    real_ops: list[CellOp] | None = None,
) -> list[CellOp]:
    """Output-conditioning op pool.

    Filter cutoff tracks ``f_target_hz`` (M14.11-fix Bug B) so the
    output filter sits in the actual output band instead of the legacy
    hard-coded 100 MHz LPF (which used to nuke any GHz-band signal in
    physical export).
    """
    pool: list[CellOp] = [
        IdentityOp(),
        AmpOp(batch=batch),
        FilterOp(batch=batch, target_carrier_hz=f_target_hz),
        PSOp(batch=batch),
    ]
    if real_ops:
        _OUT_REAL_KINDS = frozenset({"real_amp", "real_filter"})
        pool.extend(op for op in real_ops if getattr(op, "kind", "") in _OUT_REAL_KINDS)
    return pool


# ============================================================ stage


@dataclass
class _StageSpec:
    name:       str
    n_slots:    int
    pool_factory: callable        # () -> list[CellOp]
    id_prefix:  str


class _Stage(nn.Module):
    """A short chain of :class:`Slot`s with stage-specific ops.

    Conceptually identical to OpenDAGCellSuperNet's slot region but
    without the XO/OutAmp endpoints (this stage is meant to be sandwiched
    between an upstream spec and a downstream stage). All slots are
    1-input-only here (no 2-input mixer wiring across stage boundaries
    is expressed at the stage level -- if a stage's pool offers a Mixer,
    the second input is taken from the immediate predecessor inside the
    stage just like in OpenDAG).
    """

    def __init__(
        self,
        stage_spec: _StageSpec,
        batch: int = 1,
        *,
        mask_multi_input_first_slot: bool = False,
    ) -> None:
        super().__init__()
        self.name      = stage_spec.name
        self.id_prefix = stage_spec.id_prefix
        self.batch     = int(batch)
        # M14.14-fix Bug G2: when this stage's first slot has only ONE
        # available predecessor (the upstream spec carried over from the
        # previous stage), every multi-input op (Mixer, LoopMotif with
        # ``mix:lo`` / ``ddsdiv``) is structurally degenerate -- both of
        # its inputs end up wired to the same source, so a Mixer outputs
        # ``|f - f| = 0`` and the carrier collapses for the rest of the
        # chain.  We saw this in the 100 MHz-XO / 20 GHz-target run
        # where all 4 seeds converged onto ``syn_0=mixer`` with
        # ``f_carrier=0``.  Fix: filter the first-slot op pool down to
        # 1-input ops only when the caller asks for it -- this lets
        # ``Mixer`` / ``LoopMotif:mix:lo`` still appear in *later* slots
        # (where they have a genuine independent secondary source) but
        # bans them from the first slot of the stage.
        slots: list[Slot] = []
        for i in range(int(stage_spec.n_slots)):
            if i == 0 and mask_multi_input_first_slot:
                base_factory = stage_spec.pool_factory
                def _filtered_factory(_bf=base_factory):
                    return [op for op in _bf()
                            if int(getattr(op, "n_inputs", 1)) == 1]
                pool_factory = _filtered_factory
            else:
                pool_factory = stage_spec.pool_factory
            slots.append(Slot(
                slot_idx=i,
                n_predecessors=i + 1,
                batch=batch,
                op_pool_factory=pool_factory,
            ))
        self.slots = nn.ModuleList(slots)

    def forward(
        self,
        spec_in: SpectrumObject,
        *,
        tau: float,
        generator: torch.Generator | None = None,
        hard: bool = False,
    ) -> tuple[SpectrumObject, list[dict[str, torch.Tensor]]]:
        prev_outputs = [spec_in]
        weight_logs: list[dict[str, torch.Tensor]] = []
        for slot in self.slots:
            out, w = slot(
                prev_outputs, tau=tau, generator=generator, hard=hard,
            )
            prev_outputs.append(out)
            weight_logs.append({**w, "stage": self.name})
        return prev_outputs[-1], weight_logs

    def chosen_kinds(self) -> list[str]:
        kinds: list[str] = []
        for slot in self.slots:
            kinds.append(slot.chosen_kind())
        return kinds


# ============================================================ super-net


class StageHybridSuperNet(nn.Module):
    """3-stage hybrid super-net (M13.3).

    Default sizes: ``ref=2, syn=4, out=2`` slots. Stage op pools are
    role-tailored (see :func:`_reference_op_pool`,
    :func:`_synthesis_op_pool`, :func:`_output_op_pool`).
    """

    def __init__(
        self,
        design_spec: DesignSpec,
        *,
        f_xo_hz: float | None = None,
        n_slots_ref: int = 2,
        n_slots_syn: int = 4,
        n_slots_out: int = 2,
        batch: int = 1,
        use_real_parts: bool = False,
        component_library: ComponentLibrary | None = None,
    ) -> None:
        super().__init__()
        self.design_spec = design_spec
        self.batch = int(batch)
        if f_xo_hz is None:
            # M14.14: honour an explicit ``f_xo_hz`` on the DesignSpec so
            # the user can pin the search to a specific reference (e.g.
            # 100 MHz TCXO on hand).  Fall back to the legacy heuristic
            # only when no explicit value was provided.
            spec_xo = getattr(design_spec, "f_xo_hz", None)
            f_xo_hz = float(spec_xo) if spec_xo else _pick_f_xo(design_spec.f_carrier_hz)
        self.f_xo_hz = float(f_xo_hz)

        f_target = float(design_spec.f_carrier_hz)

        real_ops: list[CellOp] = []
        if use_real_parts:
            from rfnn.components import load_library
            from rfnn.search.real_cell_ops import build_real_op_pool

            lib = component_library if component_library is not None else load_library()
            n_direct = int(round(f_target / max(float(self.f_xo_hz), 1.0)))
            pll_n_divs = {32, 75, 96, 128, 192}
            if 2 <= n_direct <= 512:
                # Real PLL chips must see the same target-derived divider
                # ratios as the abstract LoopMotif ladder.  Otherwise a
                # 15 GHz / 100 MHz request has an abstract div:150 candidate
                # but no real PLL candidate, so "real parts" mode silently
                # falls back to BOM-free graphs.
                pll_n_divs.add(n_direct)
            real_ops = build_real_op_pool(
                target_hz=f_target, library=lib, batch=batch,
                pll_ref_hz=float(self.f_xo_hz),
                pll_n_divs=tuple(sorted(pll_n_divs)),
            )
        self.use_real_parts = bool(use_real_parts)

        def _ref_pool(_b=batch, _xo=self.f_xo_hz):
            return _reference_op_pool(batch=_b, f_xo_hz=_xo)

        def _syn_pool(_b=batch, _f=f_target, _xo=self.f_xo_hz, _r=real_ops):
            return _synthesis_op_pool(
                batch=_b, f_target_hz=_f, f_xo_hz=_xo, real_ops=_r,
            )

        def _out_pool(_b=batch, _f=f_target, _r=real_ops):
            return _output_op_pool(batch=_b, f_target_hz=_f, real_ops=_r)

        # M14.14-fix: pin the XO's f_carrier_hz to the SuperNet's chosen
        # ``self.f_xo_hz`` so the exported flow_graph is self-consistent.
        # Pre-fix the constructor used the bare default (100 MHz) and the
        # exported JSON had ``f_carrier_hz=100M`` while ``meta.f_xo_hz=1G``
        # plus the GUI metadata ``_carrier_hz=1G`` -- three different
        # numbers for the same physical signal, leading to confusing
        # downstream evaluation.
        self.xo = ReferenceOscillator(
            batch=batch, floor_dbc_hz=-170.0, flicker_dbc_hz=-130.0,
            f_corner_hz=100.0, f_carrier_hz=float(self.f_xo_hz),
        )
        self.stage_ref = _Stage(_StageSpec(
            name="ref", n_slots=int(n_slots_ref),
            pool_factory=_ref_pool, id_prefix="ref",
        ), batch=batch)
        self.stage_syn = _Stage(_StageSpec(
            name="syn", n_slots=int(n_slots_syn),
            pool_factory=_syn_pool, id_prefix="syn",
        ), batch=batch, mask_multi_input_first_slot=True)
        self.stage_out = _Stage(_StageSpec(
            name="out", n_slots=int(n_slots_out),
            pool_factory=_out_pool, id_prefix="out",
        ), batch=batch)

        self.out_amp = RFAmplifier(
            batch=batch, gain_db=10.0, nf_db=3.5,
            iip3_dbm=25.0, p1db_dbm=12.0, p_sig_in_dbm=-10.0,
        )

        # M14.8 warm-start: bias α toward Identity in every slot and
        # boost ops in syn[0] whose carrier transform of f_xo lands
        # near f_target.  Without this prior, every syn slot
        # independently picks a non-Identity op (because Identity has
        # only 1/24 ≈ 4 % of the uniform softmax mass while DDS / Mult
        # / Mixer collectively own ~96 %), producing the "5×DDS
        # candy-stick" pathology even when 1×DDS already meets spec.
        self._warm_start_alpha_op(target_hz=f_target)

    def _warm_start_alpha_op(self, target_hz: float) -> None:
        """Bias α so the *simplest spec-meeting* design wins by default.

        Three biases are layered in:

        1. **Identity bias** (every slot, every stage) — Identity gets a
           +0.7 logit so it's the natural tie-breaker.  This pushes the
           argmax toward "do nothing extra" unless an op proves it
           helps; the search can still override the bias whenever
           bilevel training pushes another op above ``baseline + 0.7``.
        2. **Carrier-match bias** (syn[0] only) — for every 1-input op
           in the synthesis stage's first slot, score how close
           ``op.transform_carrier(f_xo)`` lands to ``target_hz`` (in
           decades) and add up to +2.0 logit for an exact match.  This
           gives the search a viable "single-step landing" basin.
        3. **Identity boost in middle / late syn slots** (syn[1+]) —
           extra +0.5 logit so once syn[0] has landed near the target,
           subsequent slots default to identity instead of stacking
           more DDSes / mults / loops.
        """
        # Bias 1: tiny Identity bonus everywhere.
        for stage in (self.stage_ref, self.stage_syn, self.stage_out):
            for slot in stage.slots:
                for i, op in enumerate(slot.ops):
                    if op.__class__.__name__ == "IdentityOp":
                        with torch.no_grad():
                            slot.alpha_op[i] += 0.7

        # Bias 2: carrier-match nudge on syn[0].
        # M14.13-fix-redux: previously this loop SKIPPED every op with
        # ``n_inputs > 1`` -- which excluded ALL the LoopMotif recipes
        # that need a LO or DDS-clock peer (``mix:lo|div:N``,
        # ``ddsdiv:R``, ``mix:lo|ddsdiv:R``).  Result: for a 2.4 GHz /
        # 100 MHz XO target the obvious "single integer-N PLL @ N=24"
        # answer (``LoopMotif div:24``, n_inputs=1) DID get the bonus
        # but its 2-input cousins (``mix:lo|div:24`` etc) didn't, AND
        # the ``MultOp(24)`` it competes with had to share its bonus
        # with 35 other un-biased ops.  The bias was therefore too
        # weak to dominate during 200-step training and the search
        # collapsed onto whichever recipe gave the lowest jitter
        # (``mix:lo|div:16`` → 1.7 GHz, 29 % off-target).
        #
        # Fix: always estimate the op's output carrier by feeding the
        # XO into EVERY input slot.  The estimate is approximate (a
        # real heterodyne loop's LO is whatever the upstream slot
        # produces, not f_xo) but it's good enough to surface the
        # OBVIOUS recipes -- ``div:24`` lands at 2.4 GHz, ``mix:lo|
        # div:24`` lands near 100M+24·100M=2.5 GHz, both within ~5 %
        # → both get the strong bonus and the carrier-correct PLLs
        # finally compete with the low-jitter mixer recipes.  We also
        # sharpen the bias from ``2.0 - 2.0 * log_miss`` to
        # ``3.0 - 6.0 * log_miss`` so an exact match is +3.0 and a
        # ~2× miss falls to 0 (was: ~1.4) -- this widens the gap
        # between ``div:24`` and ``div:16`` so the optimizer doesn't
        # trade away carrier accuracy for ~3 dB of jitter.
        if self.stage_syn.slots:
            first_syn = self.stage_syn.slots[0]
            f_xo = torch.tensor([float(self.f_xo_hz)])
            tgt = max(float(target_hz), 1.0)
            for i, op in enumerate(first_syn.ops):
                n_in = max(int(getattr(op, "n_inputs", 1)), 1)
                f_inputs = [f_xo] * n_in
                try:
                    with torch.no_grad():
                        f_out = float(op.transform_carrier(f_inputs).mean())
                except Exception:  # noqa: BLE001
                    continue
                if f_out <= 0:
                    continue
                log_miss = abs(math.log10(max(f_out, 1.0) / tgt))
                # Sharpened formula: 0 decade miss → +3.0;
                # 0.5 decade miss → 0; clamp at -1.
                bonus = max(-1.0, 3.0 - 6.0 * log_miss)
                with torch.no_grad():
                    first_syn.alpha_op[i] += bonus

        # Bias 3: extra Identity boost on syn[1+] so the chain naturally
        # collapses once a viable signal exists at syn[0].
        for slot in list(self.stage_syn.slots)[1:]:
            for i, op in enumerate(slot.ops):
                if op.__class__.__name__ == "IdentityOp":
                    with torch.no_grad():
                        slot.alpha_op[i] += 0.5

    # --------------------------------------------------------- forward

    def forward(
        self,
        offsets_hz: torch.Tensor,
        *,
        tau: float = 1.0,
        generator: torch.Generator | None = None,
        hard: bool = False,
    ) -> tuple[SpectrumObject, list[dict[str, torch.Tensor]]]:
        spec = _empty_spectrum(offsets_hz, self.f_xo_hz, self.batch)
        spec = self.xo(spec)
        weight_logs: list[dict[str, torch.Tensor]] = []
        for stage in (self.stage_ref, self.stage_syn, self.stage_out):
            spec, w = stage(spec, tau=tau, generator=generator, hard=hard)
            weight_logs.extend(w)
        out = self.out_amp(spec)
        return out, weight_logs

    def _device_dtype(self) -> tuple[torch.device, torch.dtype]:
        p = next(self.parameters(), None)
        if p is None:
            return torch.device("cpu"), torch.float32
        return p.device, p.dtype

    @property
    def expected_carrier_hz(self) -> float:
        with torch.no_grad():
            device, dtype = self._device_dtype()
            offsets = torch.logspace(2.0, 7.0, 32, device=device, dtype=dtype)
            spec, _ = self.forward(offsets, tau=0.2)
            return float(spec.f_center.mean())

    # ----------------------------------------------------- physical_loss
    # (M14.12) Aggregate constraint penalties across every leaf RFNode
    # in the supernet so the bilevel trainer can push leaf parameters
    # toward physically realisable values (e.g. DDS f_out < f_clk/2).
    # See :meth:`OpenDAGCellSuperNet.physical_loss` for the rationale.
    def physical_loss(self) -> torch.Tensor:
        device, dtype = self._device_dtype()
        loss = torch.zeros((), device=device, dtype=dtype)
        for mod in (self.xo, self.out_amp):
            fn = getattr(mod, "physical_loss", None)
            if callable(fn):
                term = fn()
                if term is not None and torch.is_tensor(term):
                    loss = loss + term.to(device=device, dtype=dtype).mean()
        for stage in (self.stage_ref, self.stage_syn, self.stage_out):
            for slot in stage.slots:
                for op in slot.ops:
                    term = op.physical_loss()
                    if term is not None and torch.is_tensor(term):
                        loss = loss + term.to(device=device, dtype=dtype).mean()
        return loss

    # --------------------------------------------------------- argmax / export

    def _argmax_carrier(self) -> float:
        with torch.no_grad():
            device, dtype = self._device_dtype()
            f = torch.full((self.batch,), self.f_xo_hz, device=device, dtype=dtype)
            for stage in (self.stage_ref, self.stage_syn, self.stage_out):
                prev_f = [f]
                for slot in stage.slots:
                    op = slot.ops[slot.argmax_op_idx()]
                    f_in = [prev_f[-1]]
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
                    prev_f.append(op.transform_carrier(f_in))
                f = prev_f[-1]
            return float(f.mean())

    def export_flow_graph(self) -> FlowGraph:
        nodes: list[NodeInstance] = []
        edges: list[Edge] = []
        nodes.append(NodeInstance(
            id="xo", type="ReferenceOscillator",
            params=_params(self.xo, carrier_hz=self.f_xo_hz),
            position=(0.0, 0.0),
        ))
        slot_outputs: list[tuple[str, str]] = [("xo", "noise")]

        # Track every emitted (node_id, port) across ALL stages so the
        # second-input wiring of a 2-input op can always reach a
        # *distinct* source — otherwise mix:lo / DDS-clk LoopMotifs end
        # up with both ports tied to the same upstream node which
        # renders as a fat duplicate edge AND breaks the offset-loop
        # noise math (S_lo = S_ref makes the cancellation degenerate).
        all_sources: list[tuple[str, str]] = list(slot_outputs)
        x = 2.0
        for stage in (self.stage_ref, self.stage_syn, self.stage_out):
            stage_outputs: list[tuple[str, str]] = [slot_outputs[-1]]
            for i, slot in enumerate(stage.slots):
                op = slot.ops[slot.argmax_op_idx()]
                node = op.export_node(f"{stage.id_prefix}{i}", (x, 0.0))
                if node is None:
                    continue
                nodes.append(node)
                prev_id, prev_port = stage_outputs[-1]
                chain_prev = (prev_id, prev_port)
                node_id = f"{stage.id_prefix}{i}"
                edges.append(Edge(prev_id, prev_port, node_id, op.input_port))
                n_in = int(getattr(op, "n_inputs", 1))
                used_ports: set[tuple[str, str]] = {chain_prev}
                if n_in >= 2:
                    src2 = _resolve_slot_input_source(
                        all_sources, slot.argmax_pred_idx(),
                        chain_prev=chain_prev, already_used=used_ports,
                    )
                    used_ports.add(src2)
                    edges.append(Edge(
                        src2[0], src2[1], node_id, op.second_input_port,
                    ))
                if n_in >= 3:
                    src3 = _resolve_slot_input_source(
                        all_sources, slot.argmax_pred2_idx(),
                        chain_prev=chain_prev, already_used=used_ports,
                    )
                    edges.append(Edge(
                        src3[0], src3[1], node_id, op.third_input_port,
                    ))
                stage_outputs.append((node_id, op.output_port))
                all_sources.append((f"{stage.id_prefix}{i}", op.output_port))
                x += 2.0
            slot_outputs.append(stage_outputs[-1])

        nodes.append(NodeInstance(
            id="amp_out", type="RFAmplifier",
            params=_params(self.out_amp), position=(x, 0.0),
        ))
        edges.append(Edge(slot_outputs[-1][0], slot_outputs[-1][1], "amp_out", "rf_in"))

        return FlowGraph(
            nodes=nodes, edges=edges,
            meta={
                "source":             "m13_stage_hybrid",
                "template":           "stage_hybrid_supernet",
                "default_carrier_hz": float(self._argmax_carrier()),
                "output_node_id":     "amp_out",
                "f_xo_hz":            float(self.f_xo_hz),
                "stages":             {
                    "ref": int(len(self.stage_ref.slots)),
                    "syn": int(len(self.stage_syn.slots)),
                    "out": int(len(self.stage_out.slots)),
                },
                "offsets":            {"f_min": 10.0, "f_max": 1.0e8,
                                       "resolution": 256},
            },
        )

    def chosen_summary(self) -> dict[str, str]:
        out = {
            "f_xo_hz":      f"{self.f_xo_hz:.3e}",
            "f_carrier_hz": f"{self._argmax_carrier():.3e}",
        }
        for stage in (self.stage_ref, self.stage_syn, self.stage_out):
            for i, kind in enumerate(stage.chosen_kinds()):
                out[f"{stage.name}_{i}"] = kind
        return out

    # ------------------------------------------------------------------
    # M14.7-fix Bug 3: sampling-based multi-candidate export.  A single
    # argmax export only surfaces the single highest-probability config
    # of each slot; when several ops have comparable α (e.g. ``mult_4``
    # vs ``loop_mix_lo_div_32`` vs ``dds_1000M``) this hides a wealth
    # of competitive topologies from the scoring / diverse-top-K layer.
    # ``sample_and_export`` draws a categorical config from the trained
    # α distributions and exports the corresponding FlowGraph.

    def _all_slots(self):
        for stage in (self.stage_ref, self.stage_syn, self.stage_out):
            for slot in stage.slots:
                yield slot

    def export_carrier_injected_topk(
        self,
        *,
        k: int = 4,
        target_hz: float | None = None,
    ) -> list[FlowGraph]:
        """Export ``k`` graphs by FORCING the syn[0] op to be each of the
        top-``k`` carrier-matching ops in the trained pool.

        M14.14-fix Bug G4: even with the +3 carrier-match warm-start
        bonus, the bilevel optimizer running on top of Gumbel-softmax
        with cosine-annealed τ tends to redistribute α back toward
        Identity over 200 steps -- because the carrier-match ops live
        on the *flat* part of the carrier_loss landscape (loss = 0)
        and therefore receive zero gradient, while every other op gets
        nudged on every step.  The argmax export then misses the
        obvious "single integer-N PLL @ ``f_target = N × f_xo``"
        answer entirely.  This method side-steps the issue: instead
        of trusting the converged α, we directly enumerate the top-K
        carrier-matching ops in syn[0] and inject each as a forced
        argmax for export.  These graphs still go through the full
        scoring pipeline, so jitter / spur / cost still gate them --
        we just guarantee the carrier-correct candidates are *seen*.

        Returns at most ``k`` graphs (deduplicated by op index).
        """
        if target_hz is None:
            target_hz = float(self.design_spec.f_carrier_hz)
        target_hz = float(target_hz)
        if target_hz <= 0 or not self.stage_syn.slots:
            return []
        first_syn = self.stage_syn.slots[0]
        device, dtype = self._device_dtype()
        f_xo = torch.tensor([float(self.f_xo_hz)], device=device, dtype=dtype)
        scores: list[tuple[float, int]] = []
        for i, op in enumerate(first_syn.ops):
            if int(getattr(op, "n_inputs", 1)) != 1:
                continue
            try:
                with torch.no_grad():
                    f_out = float(op.transform_carrier([f_xo]).mean())
            except Exception:  # noqa: BLE001
                continue
            if f_out <= 0:
                continue
            log_miss = abs(math.log10(max(f_out, 1.0) / target_hz))
            scores.append((log_miss, i))
        scores.sort(key=lambda r: r[0])
        seen_idx: set[int] = set()
        graphs: list[FlowGraph] = []
        for log_miss, op_i in scores:
            if op_i in seen_idx or len(graphs) >= int(k):
                continue
            # Drop ops that miss target by more than ~1 decade -- those
            # are not "carrier candidates", they're just the best
            # available *given* the pool.
            if log_miss > 1.0:
                break
            seen_idx.add(op_i)
            try:
                # Force only syn[0]; let argmax carry every other slot.
                first_syn.push_sampled_choice(op_i, first_syn.argmax_pred_idx())
                graphs.append(self.export_flow_graph())
            finally:
                first_syn.pop_sampled_choice()
        return graphs

    def sample_and_export(
        self,
        generator: torch.Generator | None = None,
        *,
        temperature: float = 1.0,
    ) -> FlowGraph:
        """Export a FlowGraph by *sampling* each slot's op / predecessor
        from the trained α distributions instead of taking the argmax.

        ``temperature`` reshapes the distribution before sampling:
        ``<1`` sharpens towards argmax, ``>1`` flattens for more
        diversity.  The method is idempotent: after returning the slot
        state is restored so subsequent argmax calls still see the
        original trained logits.
        """
        picks = []
        for slot in self._all_slots():
            picks.append(slot.sample_discrete_indices(
                generator=generator, temperature=temperature,
            ))
        try:
            for slot, (op_i, pred_i, pred2_i) in zip(self._all_slots(), picks):
                slot.push_sampled_choice(op_i, pred_i, pred2_i)
            return self.export_flow_graph()
        finally:
            for slot in self._all_slots():
                slot.pop_sampled_choice()

    def novelty_signature(self) -> str:
        parts = []
        for stage in (self.stage_ref, self.stage_syn, self.stage_out):
            seg = []
            for slot in stage.slots:
                kind = slot.chosen_kind()
                if kind == "identity":
                    continue
                op = slot.ops[slot.argmax_op_idx()]
                n_in = int(getattr(op, "n_inputs", 1))
                if n_in >= 3:
                    seg.append(
                        f"{kind}<-{slot.argmax_pred_idx()},"
                        f"{slot.argmax_pred2_idx()}"
                    )
                elif n_in == 2:
                    seg.append(f"{kind}<-{slot.argmax_pred_idx()}")
                else:
                    seg.append(kind)
            parts.append(f"{stage.name}:" + ("->".join(seg) if seg else "()"))
        return "|".join(parts)


# ============================================================ training


def train_stage_hybrid_supernet(
    supernet: StageHybridSuperNet,
    *,
    offsets_hz: torch.Tensor | None = None,
    n_steps: int = 300,
    lr_theta: float = 5.0e-3,
    lr_alpha: float = 5.0e-2,
    tau_start: float = 5.0,
    tau_end: float = 0.2,
    seed: int | None = None,
    verbose: bool = False,
    mu_violation: float | None = None,
    checkpoint_callback=None,
    checkpoint_every: int = 25,
    lambda_entropy: float = 0.0,
    single_path_gumbel: bool = False,
    lambda_carrier_consistency: float = 0.0,
    primal_dual=None,
) -> OpenDAGTrainHistory:
    """Bilevel θ/α Adam with cosine τ anneal — same recipe as OpenDAG.

    ``mu_violation`` (M14.12 / FRDS-PC ``lambda_phys``) scales the
    aggregated leaf-node ``physical_loss`` term added on the θ step.
    When omitted, reads ``DesignSpec.lambda_phys`` (default 0.5).
    Set to 0.0 for the A1-phys-off ablation.

    ``lambda_entropy`` (TA4 mechanism #1, research plan §4.4) adds an
    entropy regulariser over all slot α distributions on the *α step
    only*, with a linear 0→``lambda_entropy`` ramp across training so
    early exploration is preserved and commitment pressure arrives with
    the τ anneal.  The default 0.0 keeps the historical behaviour
    bit-for-bit (the term is skipped entirely).

    ``single_path_gumbel`` (TA4 mechanism #2) switches every slot's
    Gumbel weights to straight-through one-hot samples: each forward
    pass evaluates one *bona fide* discrete architecture instead of an
    α-mixture, removing the mixture-expectation artefact that lets the
    soft proxy drift orders of magnitude away from any real export.
    Default False keeps the historical soft-mixture behaviour.

    ``lambda_carrier_consistency`` (TA4 mechanism #3) adds, on the α
    step only, a squared log-ratio penalty between the soft mixture
    carrier and the analytically propagated carrier of the *current
    argmax discretisation*.  It supplies exactly the gradient the
    carrier-matching ops are missing (they sit on the flat part of
    ``carrier_loss``) and pulls the relaxation toward configurations
    whose mixture agrees with their own export -- the definition of a
    small soft-to-hard gap.  The argmax carrier is a cheap analytic
    propagation, so this consumes no hard-evaluation budget.  Ramped in
    linearly like ``lambda_entropy``; default 0.0 = off.

    ``primal_dual`` (TB3, plan S5.3) is an optional
    :class:`rfnn.search.primal_dual.PrimalDualController`.  When set it
    REPLACES the fixed ``mu_violation * physical_loss()`` term on the
    θ step with the augmented Lagrangian over the named training
    constraints (:func:`rfnn.search.primal_dual
    .named_supernet_constraints`) and feeds the controller one
    observation per training step.  The constraint terms carry no α
    gradient (leaf-parameter hinges), so applying them on the θ step
    only is mathematically equivalent to applying them on both steps
    (plan principle 1) while preserving the M14.12 design.  Default
    None keeps the historical fixed-λ behaviour bit-for-bit.

    ``checkpoint_callback`` (TA1, research plan §4.1) is an optional
    callable invoked every ``checkpoint_every`` steps (and on the final
    step) with a payload dict::

        {"step": int, "tau": float, "soft_loss": float,
         "soft_carrier_hz": float, "supernet": StageHybridSuperNet}

    Callbacks MUST NOT permanently mutate the supernet parameters or
    consume the trainer's RNG stream (use an independent generator and
    restore any temporary state before returning) so a run with the
    callback attached stays step-for-step identical to one without.
    """
    import math

    from rfnn.search.physics_consistency import resolve_lambda_phys

    device, dtype = supernet._device_dtype()
    if offsets_hz is None:
        offsets_hz = torch.logspace(1.0, 7.0, 256, device=device, dtype=dtype)
    else:
        offsets_hz = offsets_hz.to(device=device, dtype=dtype)

    spec = supernet.design_spec
    if mu_violation is None:
        mu_violation = resolve_lambda_phys(spec, default=0.5)
    else:
        mu_violation = float(mu_violation)

    alpha_params = []
    for stage in (supernet.stage_ref, supernet.stage_syn, supernet.stage_out):
        for slot in stage.slots:
            alpha_params.append(slot.alpha_op)
            alpha_params.append(slot.alpha_pred)
            alpha_params.append(slot.alpha_pred2)
    alpha_ids = {id(p) for p in alpha_params}
    theta_params = [p for p in supernet.parameters() if id(p) not in alpha_ids]

    opt_theta = torch.optim.Adam(theta_params, lr=lr_theta)
    opt_alpha = torch.optim.Adam(alpha_params, lr=lr_alpha)

    lambda_entropy = float(lambda_entropy)

    def _alpha_entropy_mean() -> torch.Tensor:
        """Differentiable mean entropy over every slot α distribution."""
        ents = []
        for p in alpha_params:
            if p.numel() > 1:
                prob = torch.softmax(p, dim=-1)
                ents.append(-(prob * torch.log(prob + 1.0e-12)).sum())
        return torch.stack(ents).mean()

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(int(seed))
        torch.manual_seed(int(seed))

    losses: list[float] = []
    taus:   list[float] = []
    expected_carrier: list[float] = []

    for step in range(int(n_steps)):
        frac = step / max(int(n_steps) - 1, 1)
        tau = tau_end + 0.5 * (tau_start - tau_end) * (1.0 + math.cos(math.pi * frac))
        taus.append(tau)

        for opt, freeze_alphas in (
            (opt_theta, True), (opt_alpha, False),
        ):
            opt.zero_grad(set_to_none=True)
            for p in alpha_params:
                p.requires_grad_(not freeze_alphas)

            out, _ = supernet(
                offsets_hz, tau=tau, generator=gen,
                hard=bool(single_path_gumbel),
            )
            f_actual = out.f_center.detach() if freeze_alphas else out.f_center
            loss = _spec_loss(out, spec=spec, f_actual_hz=f_actual)
            # M14.12: only the θ step gets the physical_loss term.  α
            # is a topology selector and shouldn't be biased by leaf
            # realism (the θ step already cleans those up).
            if freeze_alphas and primal_dual is not None:
                from rfnn.search.primal_dual import (
                    named_supernet_constraints,
                )
                named_c = named_supernet_constraints(supernet)
                loss = loss + primal_dual.augmented(named_c)
                primal_dual.step({
                    k: float(v.detach()) for k, v in named_c.items()
                })
            elif freeze_alphas and mu_violation > 0:
                loss = loss + float(mu_violation) * supernet.physical_loss()
            # TA4 mechanism #1: entropy pressure on the α step only,
            # ramped in linearly so the exploration phase is untouched.
            if not freeze_alphas and lambda_entropy > 0.0:
                loss = loss + (lambda_entropy * frac) * _alpha_entropy_mean()
            # TA4 mechanism #3: pull the soft mixture carrier toward the
            # carrier of the current argmax discretisation (α step only).
            if (
                not freeze_alphas
                and float(lambda_carrier_consistency) > 0.0
            ):
                f_soft = out.f_center.mean().clamp_min(1.0)
                f_hard = max(float(supernet._argmax_carrier()), 1.0)
                log_ratio = torch.log(f_soft) - math.log(f_hard)
                loss = loss + (
                    float(lambda_carrier_consistency) * frac
                ) * log_ratio.pow(2)
            loss.backward()
            opt.step()

        for p in alpha_params:
            p.requires_grad_(True)

        losses.append(float(loss.detach()))
        expected_carrier.append(supernet.expected_carrier_hz)
        if verbose and (step % 25 == 0 or step == int(n_steps) - 1):
            print(f"[stage_hybrid] step {step:4d}  tau={tau:.3f}  "
                  f"loss={losses[-1]:.4f}  fc≈{expected_carrier[-1]:.3e}")

        if checkpoint_callback is not None and (
            step % max(int(checkpoint_every), 1) == 0
            or step == int(n_steps) - 1
        ):
            checkpoint_callback({
                "step": int(step),
                "tau": float(tau),
                "soft_loss": losses[-1],
                "soft_carrier_hz": expected_carrier[-1],
                "supernet": supernet,
            })

    return OpenDAGTrainHistory(
        losses=losses, taus=taus, expected_carrier=expected_carrier,
        final_summary=supernet.chosen_summary(),
        final_loss=losses[-1] if losses else float("nan"),
        novelty=supernet.novelty_signature(),
    )


# Re-export op pool inspector for convenience.
__all__ = [
    "StageHybridSuperNet",
    "train_stage_hybrid_supernet",
    "op_pool_kinds",
]
