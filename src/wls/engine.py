"""Batched, seeded Monte-Carlo BER/SER simulation engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wls.channels import ChannelType, apply_channel, noise_variance_from_eb_n0
from wls.modulation import ModulationScheme, demodulate_hard, modulate
from wls.stats import wilson_interval


@dataclass(frozen=True)
class SimulationResult:
    """Result of a single-point Monte-Carlo BER/SER simulation."""

    scheme: str
    channel: str
    eb_n0_db: float
    total_bits: int
    bit_errors: int
    total_symbols: int
    symbol_errors: int
    ber: float
    ber_ci_low: float
    ber_ci_high: float
    ser: float
    ser_ci_low: float
    ser_ci_high: float
    seed: int
    rician_k_db: float = 0.0


def simulate_ber_point(
    scheme: ModulationScheme | str,
    channel: ChannelType | str,
    eb_n0_db: float,
    *,
    min_errors: int = 100,
    max_bits: int = 2_000_000,
    batch_symbols: int = 50_000,
    seed: int = 42,
    rician_k_db: float = 0.0,
) -> SimulationResult:
    """Run batched Monte-Carlo simulation until min_errors bit errors or max_bits.

    Memory stays bounded by batch_symbols per iteration.
    """
    if min_errors < 1:
        raise ValueError(f"min_errors must be >= 1, got {min_errors}")
    if max_bits < 1:
        raise ValueError(f"max_bits must be >= 1, got {max_bits}")
    if batch_symbols < 1:
        raise ValueError(f"batch_symbols must be >= 1, got {batch_symbols}")

    mod = ModulationScheme(scheme)
    ch = ChannelType(channel)
    k = mod.bits_per_symbol
    rng = np.random.default_rng(seed)

    noise_var = noise_variance_from_eb_n0(eb_n0_db, bits_per_symbol=k)

    total_bits = 0
    bit_errors = 0
    total_symbols = 0
    symbol_errors = 0

    while total_bits < max_bits and bit_errors < min_errors:
        remaining_bits = max_bits - total_bits
        max_sym_left = max(1, remaining_bits // k)
        n_sym = min(batch_symbols, max_sym_left)
        if n_sym * k > remaining_bits and total_bits > 0:
            break

        n_bits = n_sym * k
        tx_bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
        tx_sym = modulate(tx_bits, mod)
        rx_eq, _ = apply_channel(
            tx_sym,
            channel=ch,
            noise_variance=noise_var,
            rng=rng,
            rician_k_db=rician_k_db,
        )
        rx_bits = demodulate_hard(rx_eq, mod)

        bit_diff = tx_bits != rx_bits
        bit_errors += int(np.count_nonzero(bit_diff))
        symbol_errors += int(np.count_nonzero(bit_diff.reshape(n_sym, k).any(axis=1)))
        total_bits += n_bits
        total_symbols += n_sym

    ber, ber_low, ber_high = wilson_interval(bit_errors, total_bits)
    ser, ser_low, ser_high = wilson_interval(symbol_errors, total_symbols)

    return SimulationResult(
        scheme=mod.value,
        channel=ch.value,
        eb_n0_db=float(eb_n0_db),
        total_bits=total_bits,
        bit_errors=bit_errors,
        total_symbols=total_symbols,
        symbol_errors=symbol_errors,
        ber=ber,
        ber_ci_low=ber_low,
        ber_ci_high=ber_high,
        ser=ser,
        ser_ci_low=ser_low,
        ser_ci_high=ser_high,
        seed=seed,
        rician_k_db=float(rician_k_db),
    )


def simulate_ber_curve(
    scheme: ModulationScheme | str,
    channel: ChannelType | str,
    eb_n0_db_grid: list[float] | np.ndarray,
    *,
    min_errors: int = 100,
    max_bits: int = 2_000_000,
    batch_symbols: int = 50_000,
    seed: int = 42,
    rician_k_db: float = 0.0,
) -> list[SimulationResult]:
    """Simulate BER/SER across a grid of Eb/N0 [dB] values."""
    results: list[SimulationResult] = []
    for idx, eb_n0 in enumerate(eb_n0_db_grid):
        results.append(
            simulate_ber_point(
                scheme=scheme,
                channel=channel,
                eb_n0_db=float(eb_n0),
                min_errors=min_errors,
                max_bits=max_bits,
                batch_symbols=batch_symbols,
                seed=seed + idx,
                rician_k_db=rician_k_db,
            )
        )
    return results
