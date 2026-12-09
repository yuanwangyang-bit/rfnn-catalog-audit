"""Parametric joint maximum-likelihood estimation from dual-channel spectra.

Per frequency band ``i`` the two phase channels

    Theta_1 = D - A + n_1,     Theta_2 = D - B + n_2

are zero-mean complex Gaussian with covariance (in SSB-L units)

    C_i = [[L_D + L_A + N_1,  L_D            ],
           [L_D,              L_D + L_B + N_2]]

and the band's sample covariance (``K_i`` independent bins x segments) is
complex Wishart.  Instead of reading ``Re S12`` point by point, all bands are
fitted at once with the parametric source models of
:mod:`rfnn.measure.pll_pn_model`, minimising

    NLL = sum_i K_i [ ln det C_i + tr(C_i^{-1} S_hat_i) ].

See docs/low_cost_phase_noise/04_RESEARCH_DIRECTIONS.md section 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

LN10_10 = math.log(10.0) / 10.0

# theta layout: DUT (7) | ref A (6) | ref B (6) | N1 (2) | N2 (2)
N_SRC_FLOOR = 7
N_SRC = 6
N_CH = 2
N_THETA = N_SRC_FLOOR + 2 * N_SRC + 2 * N_CH


def _db(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x * LN10_10)


def pll_L_torch(f: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    """2nd-order-loop version of :func:`pll_L_lin`; ``th`` has 6 or 7 entries.

    ``[L_ib_db, log10 f_flk, L_c3_db, L_vco_db, log10 f_n, ln zeta, (L_floor_db)]``
    """
    f_flk = 10.0 ** th[1]
    f_n = 10.0 ** th[4]
    zeta = torch.exp(th[5])
    x = f / f_n
    den = (1.0 - x**2) ** 2 + (2.0 * zeta * x) ** 2
    h2 = (1.0 + (2.0 * zeta * x) ** 2) / den
    e2 = x**4 / den
    in_band = _db(th[0]) * (1.0 + f_flk / f) + _db(th[2]) * (1e3 / f) ** 3
    L = h2 * in_band + e2 * _db(th[3]) * (1e6 / f) ** 2
    if th.numel() == N_SRC_FLOOR:
        L = L + _db(th[6])
    return L


def split_theta(theta: torch.Tensor) -> tuple[torch.Tensor, ...]:
    i = 0
    d = theta[i : i + N_SRC_FLOOR]
    i += N_SRC_FLOOR
    a = theta[i : i + N_SRC]
    i += N_SRC
    b = theta[i : i + N_SRC]
    i += N_SRC
    n1 = theta[i : i + N_CH]
    i += N_CH
    n2 = theta[i : i + N_CH]
    return d, a, b, n1, n2


def model_cov(f: torch.Tensor, theta: torch.Tensor) -> tuple[torch.Tensor, ...]:
    d, a, b, n1, n2 = split_theta(theta)
    Ld = pll_L_torch(f, d)
    N1 = _db(n1[0]) * (1.0 + 10.0 ** n1[1] / f)
    N2 = _db(n2[0]) * (1.0 + 10.0 ** n2[1] / f)
    c11 = Ld + pll_L_torch(f, a) + N1
    c22 = Ld + pll_L_torch(f, b) + N2
    return Ld, c11, c22


def wishart_nll(
    theta: torch.Tensor,
    f: torch.Tensor,
    K: torch.Tensor,
    s11: torch.Tensor,
    s22: torch.Tensor,
    r12: torch.Tensor,
) -> torch.Tensor:
    """Normalised NLL; ``r12`` is ``Re S12`` (the model cross term is real)."""
    Ld, c11, c22 = model_cov(f, theta)
    det = c11 * c22 - Ld**2
    tr = (c22 * s11 + c11 * s22 - 2.0 * Ld * r12) / det
    return torch.sum(K * (torch.log(det) + tr)) / torch.sum(K)


def default_theta0() -> np.ndarray:
    """Generic starting point; deliberately not the simulation truth."""
    src = [-110.0, 3.0, -130.0, -135.0, 5.0, math.log(0.7)]
    return np.array(
        src + [-155.0] + src + src + [-150.0, 3.0] + [-150.0, 3.0], dtype=float
    )


_SRC_BOUNDS = [
    (-180.0, -60.0),  # L_ib_db
    (0.0, 5.0),  # log10 f_flk
    (-200.0, -60.0),  # L_c3_db
    (-200.0, -80.0),  # L_vco_db
    (3.5, 6.5),  # log10 f_n: 3 kHz .. 3 MHz loop bandwidth
    (math.log(0.3), math.log(3.0)),  # ln zeta
]
_FLOOR_BOUNDS = (-200.0, -100.0)
_CH_BOUNDS = [(-200.0, -100.0), (0.0, 6.0)]
BOUNDS = np.array(
    _SRC_BOUNDS + [_FLOOR_BOUNDS] + _SRC_BOUNDS + _SRC_BOUNDS + _CH_BOUNDS + _CH_BOUNDS
)


def to_unbounded(theta: np.ndarray) -> np.ndarray:
    lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
    x = np.clip((theta - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def to_bounded(u: torch.Tensor) -> torch.Tensor:
    lo = torch.as_tensor(BOUNDS[:, 0], dtype=u.dtype)
    hi = torch.as_tensor(BOUNDS[:, 1], dtype=u.dtype)
    return lo + (hi - lo) * torch.sigmoid(u)


def _band_db(f: np.ndarray, y: np.ndarray, lo: float, hi: float, fallback: float) -> float:
    sel = (f >= lo) & (f <= hi) & (y > 0)
    return float(10 * np.log10(np.median(y[sel]))) if np.any(sel) else fallback


def data_theta0(f: np.ndarray, s11: np.ndarray, s22: np.ndarray, r12: np.ndarray) -> np.ndarray:
    """Coarse starting point read off the measured spectra only.

    DUT levels from ``Re S12``; reference levels from ``S_kk - Re S12``
    (reference + channel noise); channel white level from the far end of the
    auto-spectra.  Loop shape parameters start at generic values.
    """
    th = default_theta0()
    d_ib = _band_db(f, r12, 2e3, 20e3, -110.0)
    d_vco = _band_db(f, r12, 0.7e6, 1.5e6, -135.0)
    d_floor = _band_db(f, r12, 5e6, 1e7, -155.0)
    th[0:7] = [d_ib, 2.5, d_ib - 15.0, d_vco, 5.0, math.log(0.7), d_floor - 1.0]
    for off, skk in ((7, s11), (13, s22)):
        res = skk - r12
        r_ib = _band_db(f, res, 2e3, 20e3, -110.0)
        r_vco = _band_db(f, res, 0.7e6, 1.5e6, -135.0)
        th[off : off + 6] = [r_ib, 3.0, r_ib - 5.0, r_vco, 5.0, math.log(0.7)]
    th[19] = _band_db(f, s11 - r12, 5e6, 1e7, -150.0) - 1.0
    th[21] = _band_db(f, s22 - r12, 5e6, 1e7, -150.0) - 1.0
    th[20] = th[22] = 3.0
    lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
    return np.clip(th, lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))


@dataclass
class FitResult:
    theta: np.ndarray
    nll: float
    L_dut: np.ndarray


def fit_joint_ml(
    f: np.ndarray,
    K: np.ndarray,
    s11: np.ndarray,
    s22: np.ndarray,
    r12: np.ndarray,
    *,
    rng: np.random.Generator,
    restarts: int = 4,
    max_iter: int = 300,
    theta0: np.ndarray | None = None,
) -> FitResult:
    """Best of ``restarts`` bounded L-BFGS fits.

    The first start is read off the data (:func:`data_theta0`) unless
    ``theta0`` is given; the others perturb it (+-6 dB on levels, +-0.4 dec on
    corners, +-0.3 dec on the loop bandwidth).  Parameters are kept inside
    :data:`BOUNDS` via a sigmoid map, which stops L-BFGS from wandering into
    degenerate corners (e.g. a 100 Hz loop with zeta = 1000).
    """
    ft = torch.as_tensor(f, dtype=torch.float64)
    args = [torch.as_tensor(v, dtype=torch.float64) for v in (K, s11, s22, r12)]
    base = data_theta0(f, s11, s22, r12) if theta0 is None else np.asarray(theta0, dtype=float)
    scale = np.zeros(N_THETA)
    for off, n in ((0, 7), (7, 6), (13, 6)):
        scale[off : off + n] = [6.0, 0.4, 6.0, 6.0, 0.3, 0.3, 6.0][:n]
    scale[19:23] = [6.0, 0.4, 6.0, 0.4]

    best: FitResult | None = None
    for r in range(restarts):
        th0 = base if r == 0 else base + scale * rng.uniform(-1.0, 1.0, N_THETA)
        u = torch.tensor(to_unbounded(th0), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [u], lr=1.0, max_iter=max_iter, tolerance_grad=1e-10,
            tolerance_change=1e-14, history_size=50, line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            loss = wishart_nll(to_bounded(u), ft, *args)
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except RuntimeError:
            continue
        with torch.no_grad():
            theta = to_bounded(u)
            nll = float(wishart_nll(theta, ft, *args))
            if not math.isfinite(nll):
                continue
            Ld = pll_L_torch(ft, theta[:N_SRC_FLOOR]).numpy()
        if best is None or nll < best.nll:
            best = FitResult(theta.numpy().copy(), nll, Ld)
    if best is None:
        raise RuntimeError("all joint-ML restarts failed")
    return best


def cross_gof(
    f: np.ndarray, K: np.ndarray, r12: np.ndarray, theta: np.ndarray
) -> tuple[float, np.ndarray]:
    """Goodness of fit of the fitted DUT model against ``Re S12``.

    ``Var(Re S12_hat) = (c11 c22 + c12^2) / (2K)`` for a complex Wishart, so
    ``z_i = (Re S12_i - L_D,i) / sigma_i`` is ~N(0, 1) per band when the model
    family is right.  Returns ``(mean z^2, z)``; values well above 1 flag a
    model mismatch that would otherwise go unnoticed as a smooth, wrong curve.
    """
    with torch.no_grad():
        Ld, c11, c22 = model_cov(
            torch.as_tensor(f, dtype=torch.float64), torch.as_tensor(theta, dtype=torch.float64)
        )
        Ld, c11, c22 = Ld.numpy(), c11.numpy(), c22.numpy()
    sigma = np.sqrt((c11 * c22 + Ld**2) / (2.0 * np.asarray(K, dtype=float)))
    z = (np.asarray(r12) - Ld) / sigma
    return float(np.mean(z**2)), z


def sample_band_spectra(
    K: np.ndarray,
    c11: np.ndarray,
    c22: np.ndarray,
    c12: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw band-averaged ``(S11, S22, S12)`` from a 2x2 complex Wishart.

    Bartlett decomposition: ``W = M M^H`` with ``M = L A``, ``L`` the Cholesky
    factor of ``C`` and ``A`` lower triangular with ``|A11|^2 ~ Gamma(K)``,
    ``|A22|^2 ~ Gamma(K-1)``, ``A21 ~ CN(0, 1)``.  Exact for any ``K >= 2``,
    so bands holding 10^8 bins x segments cost nothing to simulate.
    """
    K = np.asarray(K, dtype=float)
    l11 = np.sqrt(c11)
    l21 = c12 / l11
    l22 = np.sqrt(c22 - l21**2)
    a11 = np.sqrt(rng.gamma(K))
    a22 = np.sqrt(rng.gamma(np.maximum(K - 1.0, 1e-9)))
    a21 = (rng.standard_normal(K.shape) + 1j * rng.standard_normal(K.shape)) / math.sqrt(2.0)
    m11 = l11 * a11
    m21 = l21 * a11 + l22 * a21
    m22 = l22 * a22
    s11 = np.abs(m11) ** 2 / K
    s22 = (np.abs(m21) ** 2 + np.abs(m22) ** 2) / K
    s12 = m11 * np.conj(m21) / K
    return s11, s22, s12
