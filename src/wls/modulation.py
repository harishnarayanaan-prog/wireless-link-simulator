"""Digital modulation and hard-decision demodulation with Gray mapping."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray


class ModulationScheme(StrEnum):
    """Supported digital modulation schemes."""

    BPSK = "BPSK"
    QPSK = "QPSK"
    QAM16 = "16-QAM"
    QAM64 = "64-QAM"

    @property
    def bits_per_symbol(self) -> int:
        """Number of bits carried per modulated symbol."""
        return {
            ModulationScheme.BPSK: 1,
            ModulationScheme.QPSK: 2,
            ModulationScheme.QAM16: 4,
            ModulationScheme.QAM64: 6,
        }[self]

    @property
    def order(self) -> int:
        """Constellation size M."""
        return 1 << self.bits_per_symbol


def _gray_to_binary(gray: NDArray[np.int64]) -> NDArray[np.int64]:
    """Convert Gray-coded integers to standard binary integers."""
    binary = gray.copy()
    shift = 1
    while np.any(gray >> shift):
        binary ^= gray >> shift
        shift += 1
    return binary


def _binary_to_gray(binary: NDArray[np.int64]) -> NDArray[np.int64]:
    """Convert standard binary integers to Gray-coded integers."""
    return binary ^ (binary >> 1)


def _pam_levels(bits_per_axis: int) -> tuple[NDArray[np.float64], float]:
    """Return unnormalized L-PAM levels and the unit-energy normalization factor."""
    num_levels = 1 << bits_per_axis
    # Unnormalized levels: -(L-1), -(L-3), ..., +(L-1)
    levels = 2 * np.arange(num_levels, dtype=np.float64) - (num_levels - 1)
    return levels, float(num_levels)


def constellation(
    scheme: ModulationScheme | str,
) -> tuple[NDArray[np.complex128], NDArray[np.uint8]]:
    """Return (symbols, bit_labels) for the given modulation scheme.

    Symbols are normalized to unit average energy: mean(|s|^2) == 1.0.
    bit_labels has shape (M, k) where k = bits_per_symbol.
    """
    mod = ModulationScheme(scheme)
    k = mod.bits_per_symbol
    m = mod.order

    idx = np.arange(m, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)

    if mod == ModulationScheme.BPSK:
        # 0 -> +1, 1 -> -1
        symbols = (1.0 - 2.0 * bits[:, 0]).astype(np.complex128)
        return symbols, bits

    k_axis = k // 2
    l_axis = 1 << k_axis
    scale = 1.0 / np.sqrt(2.0 * (l_axis**2 - 1) / 3.0)

    i_gray = idx >> k_axis
    q_gray = idx & (l_axis - 1)
    i_idx = _gray_to_binary(i_gray)
    q_idx = _gray_to_binary(q_gray)

    i_val = (2 * i_idx - (l_axis - 1)).astype(np.float64)
    q_val = (2 * q_idx - (l_axis - 1)).astype(np.float64)
    symbols = (i_val + 1j * q_val) * scale
    return symbols.astype(np.complex128), bits


def modulate(
    bits: NDArray[np.uint8] | NDArray[np.int_], scheme: ModulationScheme | str
) -> NDArray[np.complex128]:
    """Map a 1-D bit array (length divisible by bits_per_symbol) to unit-energy symbols."""
    mod = ModulationScheme(scheme)
    k = mod.bits_per_symbol
    bits_arr = np.asarray(bits, dtype=np.uint8)
    if bits_arr.ndim != 1:
        raise ValueError(f"Expected 1-D bit array, got shape {bits_arr.shape}")
    if bits_arr.size % k != 0:
        raise ValueError(f"Bit length {bits_arr.size} must be a multiple of {k} for {mod.value}")
    if bits_arr.size == 0:
        return np.empty(0, dtype=np.complex128)

    if mod == ModulationScheme.BPSK:
        return (1.0 - 2.0 * bits_arr).astype(np.complex128)

    k_axis = k // 2
    l_axis = 1 << k_axis
    scale = 1.0 / np.sqrt(2.0 * (l_axis**2 - 1) / 3.0)

    grouped = bits_arr.reshape(-1, k)
    weights = (1 << np.arange(k_axis - 1, -1, -1, dtype=np.int64))
    i_gray = (grouped[:, :k_axis] @ weights).astype(np.int64)
    q_gray = (grouped[:, k_axis:] @ weights).astype(np.int64)

    i_idx = _gray_to_binary(i_gray)
    q_idx = _gray_to_binary(q_gray)

    i_val = (2 * i_idx - (l_axis - 1)).astype(np.float64)
    q_val = (2 * q_idx - (l_axis - 1)).astype(np.float64)
    return ((i_val + 1j * q_val) * scale).astype(np.complex128)


def demodulate_hard(
    symbols: NDArray[np.complex128], scheme: ModulationScheme | str
) -> NDArray[np.uint8]:
    """Hard-decision minimum-Euclidean-distance demapper returning a 1-D bit array."""
    mod = ModulationScheme(scheme)
    sym_arr = np.asarray(symbols, dtype=np.complex128)
    if sym_arr.ndim != 1:
        raise ValueError(f"Expected 1-D symbol array, got shape {sym_arr.shape}")
    if sym_arr.size == 0:
        return np.empty(0, dtype=np.uint8)

    if mod == ModulationScheme.BPSK:
        return (sym_arr.real < 0.0).astype(np.uint8)

    k = mod.bits_per_symbol
    k_axis = k // 2
    l_axis = 1 << k_axis
    scale = 1.0 / np.sqrt(2.0 * (l_axis**2 - 1) / 3.0)

    unnorm_i = sym_arr.real / scale
    unnorm_q = sym_arr.imag / scale

    i_idx = np.clip(np.rint((unnorm_i + (l_axis - 1)) / 2.0), 0, l_axis - 1).astype(np.int64)
    q_idx = np.clip(np.rint((unnorm_q + (l_axis - 1)) / 2.0), 0, l_axis - 1).astype(np.int64)

    i_gray = _binary_to_gray(i_idx)
    q_gray = _binary_to_gray(q_idx)

    shifts = np.arange(k_axis - 1, -1, -1, dtype=np.int64)
    i_bits = ((i_gray[:, None] >> shifts) & 1).astype(np.uint8)
    q_bits = ((q_gray[:, None] >> shifts) & 1).astype(np.uint8)
    return np.hstack([i_bits, q_bits]).reshape(-1)
