"""L0 spectral algebra: primitive operations over SpectrumObject
(TD1, plan S7.3; normative semantics in docs/SPECTRAL_ALGEBRA_RFC.md).

L0 formalises the codebase's EXISTING behaviour: a spectrum value is
``(f_c, Omega, L, U, meta)`` with everything in the linear domain,
independent noise combines by addition, and carrier maps are affine.
Nothing here changes any numeric path -- the regression tests in
``tests/test_spectral_algebra_l0.py`` pin the primitives to the live
node implementations.

All primitives are pure: they never mutate their argument and return
a fresh ``SpectrumObject`` (tensors may be shared where unchanged,
matching ``dataclasses.replace`` semantics used across the codebase).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

import torch

from rfnn.core.spectrum import SpectrumObject

#: An L0 operation: a morphism between spectrum values.
SpectralOp = Callable[..., SpectrumObject]


# ------------------------------------------------------------ validation


def validate(s: SpectrumObject) -> list[str]:
    """Closure check (RFC section 2.1 contracts); [] means well-formed."""
    errors: list[str] = []
    B, F = s.L_lin.shape if s.L_lin.ndim == 2 else (-1, -1)
    if s.L_lin.ndim != 2:
        errors.append(f"L must be [B, F], got {tuple(s.L_lin.shape)}")
    if s.spurs.shape != s.L_lin.shape:
        errors.append(
            f"U shape {tuple(s.spurs.shape)} != L shape "
            f"{tuple(s.L_lin.shape)}"
        )
    if s.offsets.ndim != 1 or (F >= 0 and s.offsets.numel() != F):
        errors.append(
            f"Omega must be [F={F}], got {tuple(s.offsets.shape)}"
        )
    if s.f_center.shape != (B,) and B >= 0:
        errors.append(
            f"f_c must be [B={B}], got {tuple(s.f_center.shape)}"
        )
    if s.offsets.numel() and not bool((s.offsets > 0).all()):
        errors.append("Omega must be strictly positive")
    for name, t in (("L", s.L_lin), ("U", s.spurs)):
        if not bool(torch.isfinite(t).all()):
            errors.append(f"{name} contains non-finite values")
        elif bool((t < 0).any()):
            errors.append(f"{name} must be non-negative (PSD)")
    return errors


def assert_closed(s: SpectrumObject) -> SpectrumObject:
    errs = validate(s)
    if errs:
        raise ValueError("L0 closure violated: " + "; ".join(errs))
    return s


# ------------------------------------------------------------ primitives


def source(
    batch: int,
    f_center: float | torch.Tensor,
    *,
    L_lin: torch.Tensor | None = None,
    resolution: int = 256,
    f_min: float = 10.0,
    f_max: float = 1.0e8,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SpectrumObject:
    """``source`` primitive: a fresh value at ``f_center`` (RFC 4)."""
    s = SpectrumObject.empty(
        batch, f_center, f_min=f_min, f_max=f_max,
        resolution=resolution, device=device, dtype=dtype,
    )
    if L_lin is not None:
        s = s.add_noise(L_lin)
    return s


def identity_op(s: SpectrumObject) -> SpectrumObject:
    """The two-sided unit of ``cascade``."""
    return s


def gain(s: SpectrumObject, floor_lin: torch.Tensor | float = 0.0,
         ) -> SpectrumObject:
    """``gain`` primitive: carrier unchanged, optional additive floor.

    Matches the amplifier convention: power gain cancels in the SSB
    ratio, so only the added noise floor is visible in ``L``.
    """
    if isinstance(floor_lin, (int, float)) and float(floor_lin) == 0.0:
        return s
    extra = torch.as_tensor(
        floor_lin, device=s.L_lin.device, dtype=s.L_lin.dtype,
    )
    if extra.ndim == 0:
        extra = extra.expand(1, s.resolution)
    return s.add_noise(extra)


def freq_map(s: SpectrumObject, a: float, b: float = 0.0,
             ) -> SpectrumObject:
    """``freq_map`` primitive: affine carrier map ``f_c -> a f_c + b``.

    Static multiply/divide phase-gain rules (RFC 2.3): ``L -> a^2 L``
    and ``U -> a^2 U``.  ``a=M`` is an ideal multiplier, ``a=1/N`` an
    ideal divider, ``a=1, b=+/-f_lo`` the carrier part of a mixer.
    Carrier translation (``a=1``) leaves the PSDs untouched.
    """
    if a <= 0:
        raise ValueError(f"freq_map needs a > 0, got {a}")
    a2 = float(a) * float(a)
    return replace(
        s,
        f_center=s.f_center * float(a) + float(b),
        L_lin=s.L_lin * a2 if a2 != 1.0 else s.L_lin,
        spurs=s.spurs * a2 if a2 != 1.0 else s.spurs,
    )


def noise_add(s: SpectrumObject, L_extra_lin: torch.Tensor,
              ) -> SpectrumObject:
    """``noise_add`` primitive: independent additive noise (linear)."""
    return s.add_noise(L_extra_lin)


def add_spurs(
    s: SpectrumObject,
    freqs: torch.Tensor,
    powers_lin: torch.Tensor,
    sigma: float | torch.Tensor = 1.0,
) -> SpectrumObject:
    """Deterministic spur merge (Gaussian-kernel materialisation)."""
    return s.add_spurs_kernel(freqs, powers_lin, sigma=sigma)


def cascade(*ops: SpectralOp) -> SpectralOp:
    """``cascade`` primitive: left-to-right composition ``(A ; B)``."""
    def composed(s: SpectrumObject) -> SpectrumObject:
        for op in ops:
            s = op(s)
        return s
    return composed


def branch(s: SpectrumObject) -> tuple[SpectrumObject, SpectrumObject]:
    """``branch`` primitive: duplicate a value.

    L0 caveat (RFC 3): the branches are treated as INDEPENDENT by any
    later combine -- correct only when they never re-converge.  L1
    keeps the shared source identity instead.
    """
    return s, s.clone()


def combine_mix(
    s_rf: SpectrumObject,
    s_lo: SpectrumObject,
    *,
    sideband: str = "+",
    floor_lin: torch.Tensor | float = 0.0,
) -> SpectrumObject:
    """Simplified L0 mixer (RFC 4.4).

    Carrier: ``f_rf + f_lo`` (sum) or ``f_rf - f_lo`` (difference; the
    sign is preserved -- a non-positive result is an illegal plan
    caught by the legality layer, never abs()ed here).  Phase noise
    and spurs of both ports add with unity gain, plus an optional
    mixer floor.  No image folding before L3.
    """
    if sideband not in ("+", "-"):
        raise ValueError(f"sideband must be '+' or '-', got {sideband!r}")
    if s_rf.resolution != s_lo.resolution:
        raise ValueError(
            "combine_mix requires a shared offset grid, got "
            f"{s_rf.resolution} vs {s_lo.resolution}"
        )
    f_out = (s_rf.f_center + s_lo.f_center if sideband == "+"
             else s_rf.f_center - s_lo.f_center)
    out = replace(
        s_rf,
        f_center=f_out,
        L_lin=s_rf.L_lin + s_lo.L_lin,
        spurs=s_rf.spurs + s_lo.spurs,
    )
    return gain(out, floor_lin)


def pll_macro(
    s_ref: SpectrumObject,
    *,
    H_mag2: torch.Tensor,
    one_minus_H_mag2: torch.Tensor,
    n_eff: torch.Tensor,
    S_vco: torch.Tensor,
    S_lf_phi: torch.Tensor,
    in_band_extra: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    f_out: torch.Tensor | None = None,
) -> SpectrumObject:
    """``pll_macro`` primitive: closed-loop noise combine (RFC 4/4.5).

    Thin, explicitly-parameterised wrapper over the established
    combiner ``combine_pll_noise_generic``: in-band sources (the
    reference plus ``in_band_extra`` as ``(S, G_to_pfd)`` pairs) are
    weighted by ``N_eff^2 |H|^2``, the VCO by ``|1-H|^2``.  Feedback
    is legal only through this closed form -- the DAG stays acyclic.
    """
    from rfnn.physics.noise_combine import combine_pll_noise_generic

    ones = torch.ones(
        (s_ref.batch,), device=s_ref.L_lin.device, dtype=s_ref.L_lin.dtype,
    )
    in_band = [(s_ref.L_lin, ones)]
    in_band.extend(in_band_extra or [])
    L_out = combine_pll_noise_generic(
        H_jw_mag2=H_mag2,
        one_minus_H_mag2=one_minus_H_mag2,
        N_eff=n_eff,
        in_band_sources=in_band,
        S_vco=S_vco,
        S_lf_phi=S_lf_phi,
    )
    fc = f_out if f_out is not None else s_ref.f_center * n_eff
    return replace(s_ref, L_lin=L_out, f_center=fc)


# ------------------------------------------------------------ views


def total_dbc_hz(s: SpectrumObject) -> torch.Tensor:
    """dB VIEW of ``L`` (RFC law 4: dB is never a computation domain)."""
    return s.to_dBcHz()


def integrated_phase_var(s: SpectrumObject) -> torch.Tensor:
    """Integrated phase variance ``2 * int L df`` over the grid [rad^2].

    A convenience reduction used by tests; the production jitter path
    lives in ``rfnn.physics.jitter``.
    """
    return 2.0 * torch.trapz(s.L_lin, s.offsets, dim=-1)


__all__ = [
    "SpectralOp", "validate", "assert_closed",
    "source", "identity_op", "gain", "freq_map", "noise_add",
    "add_spurs", "cascade", "branch", "combine_mix", "pll_macro",
    "total_dbc_hz", "integrated_phase_var",
]
