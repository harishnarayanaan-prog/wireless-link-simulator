"""Channel models and Eb/N0 <-> Es/N0 <-> SNR conversions."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray


class ChannelType(StrEnum):
    """Supported flat-fading / AWGN channel models."""

    AWGN = "awgn"
    RAYLEIGH = "rayleigh"
    RICIAN = "rician"


def eb_n0_db_to_es_n0_db(eb_n0_db: float, bits_per_symbol: float) -> float:
    """Convert Eb/N0 [dB] to Es/N0 [dB]: Es/N0 = Eb/N0 + 10*log10(k)."""
    if bits_per_symbol <= 0:
        raise ValueError(f"bits_per_symbol must be positive, got {bits_per_symbol}")
    return float(eb_n0_db + 10.0 * np.log10(bits_per_symbol))


def eb_n0_db_to_snr_db(
    eb_n0_db: float,
    bits_per_symbol: float,
    oversampling: int = 1,
    code_rate: float = 1.0,
) -> float:
    """Convert Eb/N0 [dB] to complex-baseband sample SNR [dB].

    SNR_dB = Eb/N0_dB + 10*log10(k * code_rate) - 10*log10(oversampling)
    where k is bits per modulated symbol, code_rate <= 1 is the FEC rate
    (1.0 for uncoded), and oversampling >= 1 is samples per symbol.
    """
    if bits_per_symbol <= 0:
        raise ValueError(f"bits_per_symbol must be positive, got {bits_per_symbol}")
    if oversampling < 1:
        raise ValueError(f"oversampling must be >= 1, got {oversampling}")
    if not (0.0 < code_rate <= 1.0):
        raise ValueError(f"code_rate must be in (0, 1], got {code_rate}")
    return float(
        eb_n0_db
        + 10.0 * np.log10(bits_per_symbol * code_rate)
        - 10.0 * np.log10(oversampling)
    )


def noise_variance_from_eb_n0(
    eb_n0_db: float,
    bits_per_symbol: float,
    symbol_energy: float = 1.0,
    oversampling: int = 1,
    code_rate: float = 1.0,
) -> float:
    """Compute complex AWGN noise variance N0 per sample for a given Eb/N0 [dB].

    For unit-energy symbols (Es = 1.0), uncoded (code_rate = 1.0), and 1 sample/symbol:
        N0 = Es / (k * 10^(Eb/N0_dB / 10))
    Each real/imaginary component has variance N0 / 2.
    """
    if symbol_energy <= 0:
        raise ValueError(f"symbol_energy must be positive, got {symbol_energy}")
    snr_db = eb_n0_db_to_snr_db(
        eb_n0_db,
        bits_per_symbol=bits_per_symbol,
        oversampling=oversampling,
        code_rate=code_rate,
    )
    snr_lin = 10.0 ** (snr_db / 10.0)
    return float(symbol_energy / snr_lin)


def apply_awgn(
    symbols: NDArray[np.complex128],
    noise_variance: float,
    rng: np.random.Generator,
) -> NDArray[np.complex128]:
    """Add circularly symmetric complex Gaussian noise CN(0, noise_variance)."""
    if noise_variance < 0.0:
        raise ValueError(f"noise_variance must be >= 0, got {noise_variance}")
    if noise_variance == 0.0:
        return symbols.copy()
    sigma = np.sqrt(noise_variance / 2.0)
    noise = sigma * (rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape))
    return (symbols + noise).astype(np.complex128)


def generate_flat_fading_gains(
    n_symbols: int,
    channel: ChannelType | str,
    rng: np.random.Generator,
    rician_k_db: float = 0.0,
) -> NDArray[np.complex128]:
    """Generate unit-mean-power flat-fading channel coefficients h with E[|h|^2] = 1."""
    ch = ChannelType(channel)
    if ch == ChannelType.AWGN:
        return np.ones(n_symbols, dtype=np.complex128)

    nlos = (rng.standard_normal(n_symbols) + 1j * rng.standard_normal(n_symbols)) / np.sqrt(2.0)
    if ch == ChannelType.RAYLEIGH:
        return nlos.astype(np.complex128)

    # Rician fading: h = sqrt(K/(K+1)) * los + sqrt(1/(K+1)) * nlos
    k_lin = 10.0 ** (rician_k_db / 10.0)
    los_amp = np.sqrt(k_lin / (k_lin + 1.0))
    nlos_amp = np.sqrt(1.0 / (k_lin + 1.0))
    return (los_amp + nlos_amp * nlos).astype(np.complex128)


def apply_channel(
    symbols: NDArray[np.complex128],
    channel: ChannelType | str,
    noise_variance: float,
    rng: np.random.Generator,
    rician_k_db: float = 0.0,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Pass symbols through AWGN, flat Rayleigh, or flat Rician channel.

    Returns:
        (equalized_rx, h) where equalized_rx = (h * symbols + noise) / h
        assuming perfect channel state information (CSI) and coherent detection.
    """
    h = generate_flat_fading_gains(symbols.size, channel=channel, rng=rng, rician_k_db=rician_k_db)
    faded = h * symbols
    rx = apply_awgn(faded, noise_variance=noise_variance, rng=rng)
    equalized = (rx / h).astype(np.complex128)
    return equalized, h
