"""L1 spectral algebra: noise-source identity (TD2, plan S7.4;
normative semantics in docs/SPECTRAL_ALGEBRA_RFC.md section 3).

An L1 value keeps every physical noise generator as a separate term

    terms = { source_id: NoiseTerm(transfer H(f), source PSD S(f)) }

so that re-converging paths carrying the SAME generator combine
coherently, ``|H_1 + H_2|^2 S``, while distinct generators stay
independent, ``|H_1|^2 S_1 + |H_2|^2 S_2``.  Lowering to L0 sums the
terms into a total PSD; the L0 semantics is recovered exactly when no
two combined paths share a ``source_id``.

Conventions
-----------
* ``transfer`` is a complex tensor ``[B, F]`` acting on PHASE: an
  ideal xM multiplier contributes a factor ``M``, a /N divider
  ``1/N``, the difference port of a mixer ``-1`` on the subtracted
  operand, a closed loop ``N_eff * H(f)`` (reference channel) or
  ``1 - H(f)`` (VCO channel).
* ``psd`` is the SOURCE PSD (linear, 1/Hz), never pre-multiplied by
  the transfer.  Branching shares the term; it never clones the
  generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch

from rfnn.core.spectrum import SpectrumObject

_CDTYPE = {torch.float32: torch.complex64, torch.float64: torch.complex128}


@dataclass(frozen=True)
class NoiseTerm:
    """One physical generator: complex phase transfer x source PSD."""

    transfer: torch.Tensor      # complex [B, F]
    psd: torch.Tensor           # real [B, F], >= 0

    def contribution(self) -> torch.Tensor:
        """|H|^2 S -- this term's share of the total output PSD."""
        return self.transfer.abs() ** 2 * self.psd

    def scaled(self, factor: complex | float | torch.Tensor) -> NoiseTerm:
        return NoiseTerm(self.transfer * factor, self.psd)


@dataclass
class SpectrumL1:
    """L1 spectrum value (RFC section 3)."""

    f_center: torch.Tensor                    # [B]
    offsets: torch.Tensor                     # [F]
    terms: dict[str, NoiseTerm] = field(default_factory=dict)
    spurs: torch.Tensor | None = None         # [B, F] linear, optional

    @property
    def batch(self) -> int:
        return int(self.f_center.shape[0])

    @property
    def resolution(self) -> int:
        return int(self.offsets.numel())

    def total_psd(self) -> torch.Tensor:
        """Sum of per-source contributions ``[B, F]`` (>= 0 by law)."""
        if not self.terms:
            return torch.zeros(
                (self.batch, self.resolution),
                device=self.offsets.device,
                dtype=self.offsets.dtype,
            )
        out = None
        for t in self.terms.values():
            c = t.contribution()
            out = c if out is None else out + c
        return out


# ------------------------------------------------------------ validation


def validate_l1(s: SpectrumL1) -> list[str]:
    errors: list[str] = []
    B, F = s.batch, s.resolution
    for sid, t in s.terms.items():
        if not t.transfer.is_complex():
            errors.append(f"term {sid!r}: transfer must be complex")
        if t.transfer.shape != (B, F):
            errors.append(
                f"term {sid!r}: transfer shape {tuple(t.transfer.shape)}"
                f" != ({B}, {F})"
            )
        if t.psd.shape != (B, F):
            errors.append(
                f"term {sid!r}: psd shape {tuple(t.psd.shape)}"
                f" != ({B}, {F})"
            )
        elif bool((t.psd < 0).any()):
            errors.append(f"term {sid!r}: source PSD must be non-negative")
    return errors


# ------------------------------------------------------------ constructors


def source_l1(
    source_id: str,
    f_center: torch.Tensor,
    offsets: torch.Tensor,
    psd: torch.Tensor,
) -> SpectrumL1:
    """A fresh generator with unit transfer (RFC 3: identity is born
    at the physical source, nowhere else)."""
    cdtype = _CDTYPE[psd.dtype]
    H = torch.ones_like(psd, dtype=cdtype)
    return SpectrumL1(
        f_center=f_center,
        offsets=offsets,
        terms={source_id: NoiseTerm(H, psd)},
    )


def from_l0(s: SpectrumObject, source_id: str) -> SpectrumL1:
    """Wrap an L0 total PSD as a single opaque generator (interop)."""
    out = source_l1(source_id, s.f_center, s.offsets, s.L_lin)
    out.spurs = s.spurs
    return out


def lower(s: SpectrumL1) -> SpectrumObject:
    """Forgetful map L1 -> L0 (RFC 3): drop identity, keep the total."""
    total = s.total_psd()
    spurs = (s.spurs if s.spurs is not None
             else torch.zeros_like(total))
    return SpectrumObject(
        f_center=s.f_center,
        offsets=s.offsets,
        L_lin=total,
        spurs=spurs,
    )


# ------------------------------------------------------------ operations


def scale_phase(s: SpectrumL1, a: float, b: float = 0.0) -> SpectrumL1:
    """L1 ``freq_map``: carrier ``a f + b``, every transfer x ``a``.

    Total PSD scales by ``a^2`` exactly as at L0.
    """
    if a <= 0:
        raise ValueError(f"scale_phase needs a > 0, got {a}")
    return replace(
        s,
        f_center=s.f_center * float(a) + float(b),
        terms={sid: t.scaled(float(a)) for sid, t in s.terms.items()},
        spurs=None if s.spurs is None else s.spurs * float(a) ** 2,
    )


def add_source(
    s: SpectrumL1,
    source_id: str,
    psd: torch.Tensor,
    transfer: torch.Tensor | complex | float = 1.0,
) -> SpectrumL1:
    """Inject a NEW independent generator (a block's own noise).

    ``source_id`` must be fresh: two generators are the same physical
    object only if they entered through ``branch`` / re-convergence,
    never by name collision.
    """
    if source_id in s.terms:
        raise ValueError(
            f"source_id {source_id!r} already present; own-noise ids"
            " must be unique per physical generator"
        )
    cdtype = _CDTYPE[psd.dtype]
    if isinstance(transfer, torch.Tensor):
        H = transfer.to(cdtype)
    else:
        H = torch.full_like(psd, 0.0, dtype=cdtype) + transfer
    terms = dict(s.terms)
    terms[source_id] = NoiseTerm(H, psd)
    return replace(s, terms=terms)


def branch_l1(s: SpectrumL1) -> tuple[SpectrumL1, SpectrumL1]:
    """Duplicate a value; both branches carry the SAME source ids.

    This is the whole point of L1: branching does not create new
    generators, so later re-convergence combines coherently.
    """
    return s, replace(s, terms=dict(s.terms))


def _merge_terms(
    t1: dict[str, NoiseTerm],
    t2: dict[str, NoiseTerm],
    sign2: float = 1.0,
) -> dict[str, NoiseTerm]:
    """Coherent-aware union (RFC 3 recombination law).

    Shared ``source_id``: transfers add (``H_1 + sign2 H_2``) over the
    common source PSD.  Distinct ids: independent union.
    """
    out = dict(t1)
    for sid, t in t2.items():
        if sid in out:
            base = out[sid]
            if base.psd is not t.psd and not torch.allclose(
                    base.psd, t.psd, rtol=1e-6, atol=0.0):
                raise ValueError(
                    f"source_id {sid!r} carries two different source PSDs;"
                    " same identity must mean same physical generator"
                )
            out[sid] = NoiseTerm(
                base.transfer + sign2 * t.transfer, base.psd,
            )
        else:
            out[sid] = t.scaled(sign2) if sign2 != 1.0 else t
    return out


def combine_mix_l1(
    s_rf: SpectrumL1,
    s_lo: SpectrumL1,
    *,
    sideband: str = "+",
) -> SpectrumL1:
    """L1 mixer: carrier as L0 ``combine_mix``; phase algebra is signed.

    Sum port (``+``, ``f_rf + f_lo``): ``phi_out = phi_rf + phi_lo``.
    Difference port (``-``, ``f_rf - f_lo``): ``phi_out = phi_rf -
    phi_lo`` -- the subtracted operand's transfers flip sign, which is
    exactly the mechanism of common-mode cancellation in offset /
    clean-up loops.
    """
    if sideband not in ("+", "-"):
        raise ValueError(f"sideband must be '+' or '-', got {sideband!r}")
    sign = 1.0 if sideband == "+" else -1.0
    f_out = (s_rf.f_center + s_lo.f_center if sideband == "+"
             else s_rf.f_center - s_lo.f_center)
    spurs = None
    if s_rf.spurs is not None or s_lo.spurs is not None:
        z = torch.zeros(
            (s_rf.batch, s_rf.resolution),
            device=s_rf.offsets.device, dtype=s_rf.offsets.dtype,
        )
        spurs = ((s_rf.spurs if s_rf.spurs is not None else z)
                 + (s_lo.spurs if s_lo.spurs is not None else z))
    return SpectrumL1(
        f_center=f_out,
        offsets=s_rf.offsets,
        terms=_merge_terms(s_rf.terms, s_lo.terms, sign2=sign),
        spurs=spurs,
    )


def pll_macro_l1(
    s_ref: SpectrumL1,
    *,
    H_loop: torch.Tensor,
    n_eff: torch.Tensor | float,
    vco_id: str,
    S_vco: torch.Tensor,
    f_out: torch.Tensor | None = None,
) -> SpectrumL1:
    """L1 closed loop (RFC 4.5): complex channel transfers.

    Reference-side terms are multiplied by ``N_eff H(f)`` (they keep
    their identities -- this is what lets downstream re-convergence
    with another XO path cancel).  The VCO enters as a new generator
    through ``1 - H(f)``.
    """
    if not H_loop.is_complex():
        raise ValueError("H_loop must be the COMPLEX closed-loop H(f)")
    n = (n_eff if isinstance(n_eff, torch.Tensor)
         else torch.tensor(float(n_eff), dtype=s_ref.offsets.dtype))
    chan = n.reshape(-1, 1).to(H_loop.dtype) * H_loop
    terms = {sid: NoiseTerm(t.transfer * chan, t.psd)
             for sid, t in s_ref.terms.items()}
    one_minus_H = 1.0 - H_loop
    out = SpectrumL1(
        f_center=(f_out if f_out is not None else s_ref.f_center * n),
        offsets=s_ref.offsets,
        terms=terms,
        spurs=s_ref.spurs,
    )
    return add_source(out, vco_id, S_vco, transfer=one_minus_H)


__all__ = [
    "NoiseTerm", "SpectrumL1", "validate_l1",
    "source_l1", "from_l0", "lower",
    "scale_phase", "add_source", "branch_l1",
    "combine_mix_l1", "pll_macro_l1",
]
