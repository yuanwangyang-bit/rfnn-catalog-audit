"""PLL noise combination (Guide v2 section 4.1).

Implements the *complete* 5-source phase-noise budget that v1 was missing:

    S_out(f) = ( S_ref + S_pfd + S_cp / K_phi^2 ) * N^2 * |H(f)|^2     [reference channel]
             + S_vco                              * |1 - H(f)|^2       [VCO channel]
             + S_div                              * N^2 * |H(f)|^2     [feedback divider]
             + S_LF_phi                           * |1 - H(f)|^2       [loop-filter R thermal]
             + S_sigma_delta                      * N^2 * |H(f)|^2     [Frac-N MASH, M3+]

* All ``S_*`` quantities are linear single-sideband ``L(f) [1/Hz]``.
* ``H(f)`` is the closed-loop transfer function from reference phase to output
  phase. ``|H|^2`` is low-pass (in-band), ``|1 - H|^2`` is high-pass (out-of-band).
* Loop-filter resistor noise enters at the VCO control node and therefore shares
  the high-pass shape of the VCO channel - that is why ``S_LF_phi`` already
  includes the ``(K_vco / (2 pi f))^2`` voltage-to-phase conversion (see
  :func:`lf_thermal_psd_lin`) and is weighted by ``|1 - H|^2``.

Units / shapes throughout:
    offsets       : [F]
    H_jw_mag2     : [B, F]      (= |H(f)|^2, linear)
    one_minus_H_2 : [B, F]      (= |1 - H(f)|^2, linear)
    N_div         : [B]
    every S_*     : [B, F]      (linear, 1/Hz)
"""

from __future__ import annotations

import math

import torch

from rfnn.utils.constants import FOUR_KT_J


def combine_pll_noise(
    *,
    H_jw_mag2: torch.Tensor,
    one_minus_H_mag2: torch.Tensor,
    N_div: torch.Tensor,
    S_ref: torch.Tensor,
    S_pfd: torch.Tensor,
    S_cp: torch.Tensor,
    K_phi: torch.Tensor,
    S_vco: torch.Tensor,
    S_div: torch.Tensor,
    S_lf_phi: torch.Tensor,
    S_sigma_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine the five (or six, with Sigma-Delta) PLL noise sources.

    All ``S_*`` are in **linear** domain and shape ``[B, F]``. ``K_phi`` is the
    charge-pump gain in A/rad with shape ``[B]``. ``N_div`` is the loop divide
    ratio with shape ``[B]``.

    Returns the closed-loop output phase-noise PSD ``L_out [B, F]`` in linear
    1/Hz, ready to be wrapped into a SpectrumObject.
    """
    n2 = (N_div ** 2).unsqueeze(-1)             # [B, 1]
    inv_kphi2 = (1.0 / (K_phi ** 2)).unsqueeze(-1)  # [B, 1]

    # In-band (reference + PFD + CP) channel
    in_band = (S_ref + S_pfd + S_cp * inv_kphi2) * n2 * H_jw_mag2

    # Out-of-band (VCO + LF thermal) channel
    out_of_band = (S_vco + S_lf_phi) * one_minus_H_mag2

    # Feedback divider noise (shows up at output multiplied by N)
    div_term = S_div * n2 * H_jw_mag2

    total = in_band + out_of_band + div_term

    if S_sigma_delta is not None:
        # MASH quantization noise enters at the PFD (it dithers the divide
        # ratio), so it shares the same N^2 |H|^2 weighting as reference noise.
        # See Riley/Banerjee; the supplied PSD is rad^2/Hz at the PFD input.
        total = total + S_sigma_delta * n2 * H_jw_mag2

    return total


# ----------------------------------------------------------------------------
# M14.7: Generic feedback-chain noise combiner
# ----------------------------------------------------------------------------
#
# The standard PLL has a single integer divider in its feedback path so the
# closed-loop gain from VCO output phase to PFD input phase is simply 1/N and
# every reference-side noise source weights by ``N^2 |H|^2``.  An "emergent
# loop motif" is a more general feedback path consisting of an arbitrary
# sequence of stages drawn from {``div:N``, ``mix:lo``, ``mult:M``,
# ``ddsdiv:R``}.  For each such stage we tabulate two small-signal quantities:
#
#     * ``g_stage`` -- gain from the stage's RF-side input phase to its
#       PFD-side output phase.  ``div:N -> 1/N``, ``mix:lo -> 1`` (high-side),
#       ``mult:M -> M``, ``ddsdiv:R -> 1/R``.
#     * ``S_stage_own`` -- additive noise the stage injects at its OWN output
#       (in rad^2/Hz at that stage's PFD-side port).
#
# Walking from the VCO output through the chain to the PFD compare point, the
# *total* small-signal phase gain is ``Π g_stage`` so the effective divide
# ratio is ``N_eff = 1 / Π g_stage``.  Concretely:
#
#     div:N                : N_eff = N                 (classic ÷N PLL)
#     mix:lo|div:N         : N_eff = N                 (mixer is unity-gain)
#     mult:M|div:N         : N_eff = N / M             (feedback ×M ÷N)
#     ddsdiv:R             : N_eff = R                 (DDS as 1/R divider)
#     mix:lo|ddsdiv:R      : N_eff = R                 (offset + DDS-divider)
#
# A noise source ``S_i`` injected at stage ``i``'s output reaches the PFD
# input with gain ``G_i = Π_{j>i} g_j`` (product of all DOWNSTREAM stage
# gains).  At the closed-loop output it is then weighted by
# ``N_eff^2 |H|^2``, identical to the classic combiner.  Reference / PFD /
# CP sources are treated as if injected at the PFD itself, i.e. ``G = 1``.
# Free-running VCO noise still rides the ``|1-H|^2`` high-pass channel.
#
# Sanity check vs the legacy ``div:N`` formula (one divider, gain 1/N):
#     N_eff = N
#     ref/PFD/CP : G = 1            -> S * 1 * N^2 * |H|^2  = S * N^2 |H|^2 ✓
#     div noise  : G = 1 (last stg) -> S * 1 * N^2 * |H|^2  = S * N^2 |H|^2 ✓
#     vco noise  : N/A              -> S * |1 - H|^2                       ✓
#     LF thermal : N/A              -> S * |1 - H|^2                       ✓
#
# Sanity check vs offset-PLL ``mix:lo|div:N`` for the OFFSET LO PN (which is
# injected externally at the mixer's IF-side output):
#     N_eff = N
#     LO PN      : G = 1/N (passes through ÷N) -> S_lo * (1/N)^2 * N^2 * |H|^2
#                                              =  S_lo * |H|^2              ✓
#
# i.e. the LO phase noise lands at the output with **unity in-band gain**,
# which is exactly the canonical offset-PLL signature documented in
# :class:`rfnn.nodes.offset_loop_pll.OffsetLoopPLL`.
# ----------------------------------------------------------------------------


def combine_pll_noise_generic(
    *,
    H_jw_mag2: torch.Tensor,
    one_minus_H_mag2: torch.Tensor,
    N_eff: torch.Tensor,
    in_band_sources: list[tuple[torch.Tensor, torch.Tensor]],
    S_vco: torch.Tensor,
    S_lf_phi: torch.Tensor,
    S_sigma_delta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generic feedback-chain noise combiner.

    Parameters
    ----------
    H_jw_mag2:
        ``[B, F]`` linear ``|H(f)|^2`` of the closed-loop reference channel.
    one_minus_H_mag2:
        ``[B, F]`` linear ``|1 - H(f)|^2`` of the VCO / LF channel.
    N_eff:
        ``[B]`` effective divide ratio ``N_eff = 1 / Π g_stage`` where
        ``g_stage`` is the small-signal phase gain of each feedback stage.
    in_band_sources:
        List of ``(S_source, G_to_pfd)`` pairs describing every noise
        source that enters the loop at or upstream of the PFD compare
        point.  Each ``S_source`` is ``[B, F]`` linear PSD;
        ``G_to_pfd`` is ``[B]`` (or ``[B, 1]`` / ``[B, F]``) and equals
        the product of stage phase-gains BETWEEN the source's injection
        point and the PFD input.  Reference / PFD / CP sources should
        pass ``G_to_pfd = 1``; downstream stages pass smaller gains.
    S_vco, S_lf_phi:
        ``[B, F]`` open-loop VCO PN and LF resistor thermal PN
        (already converted to phase via :func:`lf_thermal_psd_lin`).
    S_sigma_delta:
        Optional MASH dither PSD; treated like a reference-side source
        with ``G_to_pfd = 1``.

    Returns
    -------
    torch.Tensor
        Closed-loop output PN ``L_out [B, F]`` in linear 1/Hz.
    """
    n2 = (N_eff ** 2).unsqueeze(-1)                                  # [B, 1]
    in_band = torch.zeros_like(S_vco)
    for S, G in in_band_sources:
        if G.ndim == 1:
            G_b = G.unsqueeze(-1)                                    # [B, 1]
        else:
            G_b = G
        in_band = in_band + S * (G_b ** 2) * n2 * H_jw_mag2

    if S_sigma_delta is not None:
        # MASH dither enters at the PFD with unity gain (same as a ref source).
        in_band = in_band + S_sigma_delta * n2 * H_jw_mag2

    out_of_band = (S_vco + S_lf_phi) * one_minus_H_mag2
    return in_band + out_of_band


def lf_thermal_psd_lin(
    offsets: torch.Tensor,
    r_eff: torch.Tensor,
    k_vco: torch.Tensor,
) -> torch.Tensor:
    """Loop-filter resistor thermal noise referred to **output phase**.

    The dominant resistor (``R_eff``) injects voltage noise ``v_n^2 = 4 k T R``
    at the VCO control input. The VCO converts that voltage to phase with gain
    ``K_vco / (j omega)``, so the equivalent phase PSD before loop weighting is

        S_phi(f) = 4 k T R * (K_vco / (2 pi f))^2     [rad^2 / Hz]

    The caller multiplies this by ``|1 - H(f)|^2`` (which :func:`combine_pll_noise`
    does internally).

    Parameters
    ----------
    offsets:
        Offset frequencies ``[F]`` in Hz.
    r_eff:
        Effective LF resistance ``[B]`` in Ohm.
    k_vco:
        VCO tuning sensitivity ``[B]`` in Hz/V.

    Returns
    -------
    torch.Tensor
        ``[B, F]`` linear PSD in 1/Hz (interpreted as rad^2/Hz / 1 carrier ~ 1/Hz
        for our SSB convention; the conversion to L(f) is just division by 2,
        which cancels in the dB-anchor regression we'll do in M2).
    """
    f = offsets.unsqueeze(0)                                          # [1, F]
    r = r_eff.unsqueeze(-1)                                           # [B, 1]
    kv = k_vco.unsqueeze(-1)                                          # [B, 1]
    vn2 = FOUR_KT_J * r                                               # [B, 1]
    vco_gain_phi = (kv / (2.0 * math.pi * f)) ** 2                    # [B, F]
    return vn2 * vco_gain_phi
