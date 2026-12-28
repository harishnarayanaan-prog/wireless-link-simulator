"""Frequency-domain Zero-Forcing (ZF) and MMSE equalisers for multipath channels."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def equalize_zf(
    rx_freq: NDArray[np.complex128],
    h_freq: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Zero-forcing frequency-domain equalizer: Y / H."""
    return (rx_freq / h_freq).astype(np.complex128)


def equalize_mmse(
    rx_freq: NDArray[np.complex128],
    h_freq: NDArray[np.complex128],
    noise_variance: float,
    signal_power: float = 1.0,
) -> NDArray[np.complex128]:
    """MMSE frequency-domain equalizer: H* / (|H|^2 + N0 / Es) * Y."""
    if noise_variance < 0.0:
        raise ValueError("noise_variance must be >= 0")
    if signal_power <= 0.0:
        raise ValueError("signal_power must be > 0")
    reg = noise_variance / signal_power
    weights = np.conj(h_freq) / (np.abs(h_freq) ** 2 + reg)
    return (weights * rx_freq).astype(np.complex128)
