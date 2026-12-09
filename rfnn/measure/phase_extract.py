"""Phase-noise synthesis and low-IF digital phase detection."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import signal


def synth_phase(
    L_of_f: Callable[[np.ndarray], np.ndarray],
    fs: float,
    n: int,
    rng: np.random.Generator,
    *,
    f_flat_hz: float = 10.0,
) -> np.ndarray:
    """Real phase sequence [rad] whose SSB phase noise is ``L_of_f`` (linear 1/Hz).

    White noise of unit variance has a two-sided PSD of ``1/fs``; shaping it by
    ``sqrt(L * fs)`` gives a two-sided phase PSD of ``L``, i.e. a one-sided
    ``S_phi = 2 L``.  The spectrum is held flat below ``f_flat_hz`` so that
    1/f^3 terms do not dominate the record with a random walk.
    """
    f = np.fft.rfftfreq(n, 1.0 / fs)
    L = np.asarray(L_of_f(np.maximum(f, f_flat_hz)), dtype=float)
    L[0] = 0.0
    W = np.fft.rfft(rng.standard_normal(n))
    return np.fft.irfft(W * np.sqrt(L * fs), n)


def iq_downconvert(
    x: np.ndarray, fs: float, f_if: float, *, cutoff_hz: float, numtaps: int = 2047
) -> np.ndarray:
    """Real IF samples -> complex baseband, image at ``-2 f_if`` removed.

    Returns the valid part only (``numtaps`` samples trimmed at each end).
    """
    t = np.arange(x.size) / fs
    z = 2.0 * x * np.exp(-2j * np.pi * f_if * t)
    h = signal.firwin(numtaps, cutoff_hz, fs=fs, window=("kaiser", 10.0))
    y = signal.fftconvolve(z, h, mode="same")
    return y[numtaps:-numtaps]


def extract_phase(z: np.ndarray, fs: float) -> tuple[np.ndarray, float]:
    """Unwrapped phase with the residual beat frequency removed.

    The beat is estimated by a least-squares fit of the phase slope over the
    whole record (not an FFT peak); returns ``(theta, f_beat_hz)``.
    """
    theta = np.unwrap(np.angle(z))
    t = np.arange(theta.size) / fs
    slope, intercept = np.polyfit(t, theta, 1)
    return theta - (slope * t + intercept), slope / (2.0 * np.pi)
