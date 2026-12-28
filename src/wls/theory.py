"""Closed-form theoretical BER, capacity, and inverse-BER formulas."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import erfc

from wls.channels import ChannelType
from wls.modulation import ModulationScheme


def q_func(x: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Gaussian Q-function: Q(x) = 0.5 * erfc(x / sqrt(2))."""
    res = 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2.0))
    if np.ndim(x) == 0:
        return float(res)
    return res


def ber_bpsk_awgn(eb_n0_db: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Exact coherent BPSK/QPSK BER in AWGN: Q(sqrt(2 * Eb/N0))."""
    eb_n0_lin = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    return q_func(np.sqrt(2.0 * eb_n0_lin))


def ber_bpsk_rayleigh(eb_n0_db: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Exact coherent BPSK BER in flat Rayleigh fading: 0.5 * (1 - sqrt(g / (1 + g)))."""
    g = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    res = 0.5 * (1.0 - np.sqrt(g / (1.0 + g)))
    if np.ndim(eb_n0_db) == 0:
        return float(res)
    return res


def ber_mqam_awgn_approx(
    eb_n0_db: float | NDArray[np.float64],
    m_order: int,
) -> float | NDArray[np.float64]:
    """Nearest-neighbor Gray-coded square M-QAM BER approximation in AWGN.

    Formula (approximation, accurate at moderate-to-high Eb/N0):
        P_b ≈ (4 / k) * (1 - 1 / sqrt(M)) * Q(sqrt(3 * k * (Eb/N0) / (M - 1)))
    where k = log2(M) and M in {4, 16, 64, ...} is an even power of 2.
    """
    if m_order < 4 or (m_order & (m_order - 1)) != 0:
        raise ValueError(f"M must be a power of 2 >= 4, got {m_order}")
    k = int(round(np.log2(m_order)))
    if k % 2 != 0:
        raise ValueError(f"Square M-QAM requires even log2(M), got M={m_order}")
    eb_n0_lin = 10.0 ** (np.asarray(eb_n0_db, dtype=np.float64) / 10.0)
    sqrt_m = np.sqrt(m_order)
    prefactor = (4.0 / k) * (1.0 - 1.0 / sqrt_m)
    arg = np.sqrt(3.0 * k * eb_n0_lin / (m_order - 1.0))
    res = prefactor * np.asarray(q_func(arg), dtype=np.float64)
    if np.ndim(eb_n0_db) == 0:
        return float(res)
    return res


def theoretical_ber(
    eb_n0_db: float | NDArray[np.float64],
    scheme: ModulationScheme | str,
    channel: ChannelType | str = ChannelType.AWGN,
) -> float | NDArray[np.float64]:
    """Return theoretical BER for supported (modulation, channel) pairs."""
    mod = ModulationScheme(scheme)
    ch = ChannelType(channel)
    if ch == ChannelType.AWGN:
        if mod in (ModulationScheme.BPSK, ModulationScheme.QPSK):
            return ber_bpsk_awgn(eb_n0_db)
        return ber_mqam_awgn_approx(eb_n0_db, mod.order)
    if ch == ChannelType.RAYLEIGH and mod == ModulationScheme.BPSK:
        return ber_bpsk_rayleigh(eb_n0_db)
    raise ValueError(
        f"Closed-form BER not registered for ({mod.value}, {ch.value})"
    )


def required_eb_n0_db(
    target_ber: float,
    scheme: ModulationScheme | str = ModulationScheme.BPSK,
    channel: ChannelType | str = ChannelType.AWGN,
) -> float:
    """Invert theoretical_ber(eb_n0_db) numerically to find required Eb/N0 [dB]."""
    if not (0.0 < target_ber < 0.5):
        raise ValueError(f"target_ber must be in (0, 0.5), got {target_ber}")

    def _residual(eb_n0_db: float) -> float:
        return float(theoretical_ber(eb_n0_db, scheme=scheme, channel=channel)) - target_ber

    return float(brentq(_residual, -20.0, 60.0))


def shannon_capacity_bps(
    bandwidth_hz: float, snr_db: float | NDArray[np.float64]
) -> float | NDArray[np.float64]:
    """Shannon-Hartley AWGN channel capacity: C = B * log2(1 + SNR_linear) [bits/s]."""
    if bandwidth_hz <= 0.0:
        raise ValueError(f"bandwidth_hz must be positive, got {bandwidth_hz}")
    snr_lin = 10.0 ** (np.asarray(snr_db, dtype=np.float64) / 10.0)
    res = bandwidth_hz * np.log2(1.0 + snr_lin)
    if np.ndim(snr_db) == 0:
        return float(res)
    return res
