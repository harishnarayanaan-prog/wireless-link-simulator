"""Tests for digital modulation and hard-decision demodulation."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wls.modulation import ModulationScheme, constellation, demodulate_hard, modulate

ALL_SCHEMES = [
    ModulationScheme.BPSK,
    ModulationScheme.QPSK,
    ModulationScheme.QAM16,
    ModulationScheme.QAM64,
]


@pytest.mark.parametrize("scheme", ALL_SCHEMES, ids=lambda s: s.value)
def test_constellation_unit_average_energy(scheme: ModulationScheme) -> None:
    symbols, bits = constellation(scheme)
    assert symbols.shape == (scheme.order,)
    assert bits.shape == (scheme.order, scheme.bits_per_symbol)
    avg_energy = float(np.mean(np.abs(symbols) ** 2))
    assert avg_energy == pytest.approx(1.0, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("scheme", ALL_SCHEMES, ids=lambda s: s.value)
def test_gray_neighbors_differ_by_one_bit(scheme: ModulationScheme) -> None:
    symbols, bits = constellation(scheme)
    if scheme == ModulationScheme.BPSK:
        assert int(np.sum(bits[0] != bits[1])) == 1
        return

    dists = np.abs(symbols[:, None] - symbols[None, :])
    np.fill_diagonal(dists, np.inf)
    d_min = float(np.min(dists))

    for i in range(scheme.order):
        neighbors = np.where(np.isclose(dists[i], d_min, rtol=1e-6, atol=1e-9))[0]
        assert len(neighbors) >= 2
        for j in neighbors:
            hamming = int(np.sum(bits[i] != bits[j]))
            assert hamming == 1, f"{scheme.value}: neighbors {i},{j} differ by {hamming} bits"


@pytest.mark.parametrize("scheme", ALL_SCHEMES, ids=lambda s: s.value)
@given(seed=st.integers(min_value=0, max_value=10_000))
@settings(max_examples=20)
def test_noiseless_modulate_demodulate_identity(scheme: ModulationScheme, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_bits = 240 * scheme.bits_per_symbol
    tx_bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    sym = modulate(tx_bits, scheme)
    rx_bits = demodulate_hard(sym, scheme)
    np.testing.assert_array_equal(rx_bits, tx_bits)


def test_modulate_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="multiple of 2"):
        modulate(np.array([0, 1, 0], dtype=np.uint8), ModulationScheme.QPSK)
    with pytest.raises(ValueError, match="1-D"):
        modulate(np.zeros((2, 2), dtype=np.uint8), ModulationScheme.BPSK)
    assert modulate(np.empty(0, dtype=np.uint8), ModulationScheme.QPSK).size == 0
    assert demodulate_hard(np.empty(0, dtype=np.complex128), ModulationScheme.QPSK).size == 0
