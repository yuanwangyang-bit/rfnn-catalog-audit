"""Welch-style auto/cross-spectrum accumulation for two phase channels."""

from __future__ import annotations

import numpy as np
from scipy import signal


class CrossSpectrumAccumulator:
    """Accumulates ``S11``, ``S22`` and ``S12`` over non-overlapping segments.

    Spectra are one-sided phase PSDs in rad^2/Hz; SSB phase noise is
    ``L = S / 2``.  Use ``Re(S12)``: ``|S12|`` is biased upward by the
    uncorrelated residual, the real part is unbiased but may be negative
    until the residual has averaged down.
    """

    def __init__(self, nperseg: int, fs: float, window: str = "hann") -> None:
        self.nperseg = nperseg
        self.fs = fs
        self.win = signal.get_window(window, nperseg)
        self.scale = 2.0 / (fs * np.sum(self.win**2))
        self.f = np.fft.rfftfreq(nperseg, 1.0 / fs)
        self.m = 0
        self._s11 = np.zeros(self.f.size)
        self._s22 = np.zeros(self.f.size)
        self._s12 = np.zeros(self.f.size, dtype=complex)

    def update_many(self, th1: np.ndarray, th2: np.ndarray) -> None:
        """Add every complete segment of ``th1``/``th2`` (same length)."""
        nseg = min(th1.size, th2.size) // self.nperseg
        if nseg == 0:
            return
        n = nseg * self.nperseg
        a = signal.detrend(th1[:n].reshape(nseg, self.nperseg), axis=-1) * self.win
        b = signal.detrend(th2[:n].reshape(nseg, self.nperseg), axis=-1) * self.win
        A = np.fft.rfft(a, axis=-1)
        B = np.fft.rfft(b, axis=-1)
        self._s11 += np.sum(np.abs(A) ** 2, axis=0)
        self._s22 += np.sum(np.abs(B) ** 2, axis=0)
        self._s12 += np.sum(A * np.conj(B), axis=0)
        self.m += nseg

    def estimates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(f, S11, S22, S12)`` averaged over the segments so far."""
        k = self.scale / max(self.m, 1)
        return self.f, self._s11 * k, self._s22 * k, self._s12 * k


def log_band_average(
    f: np.ndarray, S: np.ndarray, centres: np.ndarray, ratio: float
) -> np.ndarray:
    """Mean of ``S`` in bands ``[c/sqrt(r), c*sqrt(r))`` around each centre."""
    out = np.full(centres.size, np.nan, dtype=S.dtype)
    lo = centres / np.sqrt(ratio)
    hi = centres * np.sqrt(ratio)
    for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
        sel = (f >= a) & (f < b)
        if np.any(sel):
            out[i] = S[sel].mean()
    return out
