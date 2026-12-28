"""OFDM link simulation with cyclic prefix, multipath FIR channel, and LS pilot estimation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from wls.channels import apply_awgn
from wls.modulation import ModulationScheme, demodulate_hard, modulate
from wls.stats import wilson_interval


def ofdm_overhead_db(n_fft: int = 64, cp_len: int = 16, n_pilots: int = 8) -> float:
    """Compute Eb/N0 overhead [dB] due to cyclic prefix and pilot subcarriers.

    Total time-domain samples per OFDM symbol = n_fft + cp_len.
    Useful data subcarriers = n_fft - n_pilots.
    Overhead factor = (n_fft + cp_len) / (n_fft - n_pilots).
    """
    n_data = n_fft - n_pilots
    if n_data <= 0:
        raise ValueError("n_pilots must be strictly less than n_fft")
    return float(10.0 * np.log10((n_fft + cp_len) / n_data))


def simulate_ofdm_awgn_or_multipath(
    bits: NDArray[np.uint8],
    scheme: ModulationScheme | str,
    eb_n0_db: float,
    *,
    h_cir: NDArray[np.complex128] | None = None,
    n_fft: int = 64,
    cp_len: int = 16,
    n_pilots: int = 8,
    use_pilot_ls: bool = False,
    seed: int = 42,
    noiseless: bool = False,
) -> tuple[NDArray[np.uint8], float]:
    """Transmit bits over an OFDM link with optional multipath FIR channel and LS estimation.

    Returns:
        (rx_bits, ber)
    """
    mod = ModulationScheme(scheme)
    if mod not in (ModulationScheme.QPSK, ModulationScheme.QAM16):
        raise ValueError("OFDM module supports QPSK and 16-QAM")
    if n_pilots != 0 and n_fft % n_pilots != 0:
        raise ValueError("n_pilots must be 0 or divide n_fft evenly")
    if use_pilot_ls and n_pilots == 0:
        raise ValueError("use_pilot_ls=True requires n_pilots > 0")

    k = mod.bits_per_symbol
    n_data = n_fft - n_pilots
    bits_per_ofdm_sym = n_data * k
    if bits.size % bits_per_ofdm_sym != 0:
        raise ValueError(
            f"bits length {bits.size} must be divisible by {bits_per_ofdm_sym}"
        )

    n_ofdm_sym = bits.size // bits_per_ofdm_sym
    pilot_idx = (
        np.arange(0, n_fft, n_fft // n_pilots, dtype=np.int64)
        if n_pilots > 0
        else np.empty(0, dtype=np.int64)
    )
    data_idx = np.setdiff1d(np.arange(n_fft, dtype=np.int64), pilot_idx)

    # Map data bits to unit-energy QAM/QPSK symbols
    data_syms = modulate(bits, mod).reshape(n_ofdm_sym, n_data)
    grid = np.zeros((n_ofdm_sym, n_fft), dtype=np.complex128)
    grid[:, data_idx] = data_syms
    if n_pilots > 0:
        # Known unit-energy BPSK/QPSK pilot symbols (+1+0j)
        grid[:, pilot_idx] = 1.0 + 0.0j

    # Orthonormal IFFT: E[|x_n|^2] = 1.0
    tx_time = np.fft.ifft(grid, axis=1) * np.sqrt(n_fft)
    if cp_len > 0:
        tx_cp = np.concatenate([tx_time[:, -cp_len:], tx_time], axis=1)
    else:
        tx_cp = tx_time

    tx_serial = tx_cp.reshape(-1)

    if h_cir is None:
        h_cir_arr = np.array([1.0 + 0.0j], dtype=np.complex128)
    else:
        h_cir_arr = np.asarray(h_cir, dtype=np.complex128)
        # Normalize channel energy to 1
        norm = np.sqrt(np.sum(np.abs(h_cir_arr) ** 2))
        if norm > 0:
            h_cir_arr = h_cir_arr / norm

    if h_cir_arr.size > cp_len + 1:
        raise ValueError("Channel impulse response exceeds cyclic prefix length + 1")

    # Linear convolution (discarding tail past frame)
    rx_conv = np.convolve(tx_serial, h_cir_arr, mode="full")[: tx_serial.size]

    if noiseless:
        rx_serial = rx_conv
    else:
        # Energy per information bit including CP and pilot overhead
        eb = (n_fft + cp_len) / (n_data * k)
        n0 = eb / (10.0 ** (eb_n0_db / 10.0))
        rng = np.random.default_rng(seed)
        rx_serial = apply_awgn(rx_conv, noise_variance=n0, rng=rng)

    rx_cp = rx_serial.reshape(n_ofdm_sym, n_fft + cp_len)
    rx_time = rx_cp[:, cp_len:]
    rx_freq = np.fft.fft(rx_time, axis=1) / np.sqrt(n_fft)

    if use_pilot_ls:
        # Least-squares on pilot subcarriers, then DFT-domain interpolation
        h_ls_pilots = rx_freq[:, pilot_idx] / 1.0
        h_cir_est = np.fft.ifft(h_ls_pilots, axis=1) * (n_pilots / n_fft) * n_fft
        # Zero-pad estimated CIR to n_fft
        h_pad = np.zeros((n_ofdm_sym, n_fft), dtype=np.complex128)
        h_pad[:, :n_pilots] = np.fft.ifft(h_ls_pilots, axis=1)
        h_est = np.fft.fft(h_pad, axis=1)
        _ = h_cir_est
    else:
        h_true = np.fft.fft(h_cir_arr, n=n_fft)
        h_est = np.broadcast_to(h_true, (n_ofdm_sym, n_fft))

    rx_eq_data = (rx_freq[:, data_idx] / h_est[:, data_idx]).reshape(-1)
    rx_bits = demodulate_hard(rx_eq_data, mod)
    errors = int(np.count_nonzero(rx_bits != bits))
    ber, _, _ = wilson_interval(errors, bits.size)
    return rx_bits, ber
