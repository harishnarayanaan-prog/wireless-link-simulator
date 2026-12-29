"""Tests for Wilson intervals and closed-form communication theory."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wls.channels import ChannelType
from wls.modulation import ModulationScheme, modulate
from wls.stats import wilson_interval
from wls.theory import (
    ber_bpsk_awgn,
    ber_bpsk_rayleigh,
    ber_bpsk_rician,
    ber_mqam_awgn_approx,
    ber_mqam_awgn_exact,
    q_func,
    required_eb_n0_db,
    shannon_capacity_bps,
    theoretical_ber,
)


@pytest.mark.parametrize(
    ("k", "n", "expected_p", "expected_low", "expected_high"),
    [
        (0, 100, 0.0, 0.0, 0.036993),
        (50, 100, 0.5, 0.403832, 0.596168),
        (100, 1000, 0.1, 0.082914, 0.120153),
    ],
    ids=["zero-errors", "half", "ten-percent"],
)
def test_wilson_interval_known_values(
    k: int, n: int, expected_p: float, expected_low: float, expected_high: float
) -> None:
    p_hat, low, high = wilson_interval(k, n)
    assert p_hat == pytest.approx(expected_p, abs=1e-12)
    assert low == pytest.approx(expected_low, abs=1e-5)
    assert high == pytest.approx(expected_high, abs=1e-5)
    assert low <= p_hat <= high


@given(x=st.floats(min_value=-6.0, max_value=6.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=50)
def test_q_func_symmetry(x: float) -> None:
    assert q_func(x) + q_func(-x) == pytest.approx(1.0, abs=1e-12)


@given(
    x1=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=0.01, max_value=3.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50)
def test_q_func_monotonic_decreasing(x1: float, delta: float) -> None:
    assert q_func(x1 + delta) <= q_func(x1)


def test_bpsk_awgn_known_point() -> None:
    # At Eb/N0 = 9.6 dB, BPSK BER is ~9.7e-6 (approx 1e-5)
    ber = float(ber_bpsk_awgn(9.6))
    assert 9.0e-6 < ber < 1.1e-5
    req = required_eb_n0_db(1e-5, ModulationScheme.BPSK, ChannelType.AWGN)
    assert req == pytest.approx(9.588, abs=0.02)


def test_rayleigh_and_mqam_theory() -> None:
    assert ber_bpsk_rayleigh(0.0) == pytest.approx(0.5 * (1.0 - np.sqrt(0.5)), rel=1e-12)
    assert theoretical_ber(10.0, ModulationScheme.QPSK, ChannelType.AWGN) == pytest.approx(
        ber_bpsk_awgn(10.0), rel=1e-12
    )
    qam16 = float(ber_mqam_awgn_approx(12.0, 16))
    qam64 = float(ber_mqam_awgn_approx(12.0, 64))
    assert 0.0 < qam16 < qam64 < 0.5


def test_shannon_capacity() -> None:
    # At SNR = 0 dB (linear = 1), C = B * log2(1 + 1) = B
    assert shannon_capacity_bps(20e6, 0.0) == pytest.approx(20e6, rel=1e-12)
    # At SNR = 10*log10(3) dB (linear = 3), C = 2 * B
    snr_3 = 10.0 * np.log10(3.0)
    assert shannon_capacity_bps(10e6, snr_3) == pytest.approx(20e6, rel=1e-12)


@pytest.mark.parametrize(
    ("k", "n", "z"),
    [(0, 0, 1.96), (-1, 10, 1.96), (11, 10, 1.96), (5, 10, 0.0)],
    ids=["n-zero", "k-negative", "k-gt-n", "z-nonpositive"],
)
def test_wilson_interval_invalid_args(k: int, n: int, z: float) -> None:
    with pytest.raises(ValueError):
        wilson_interval(k, n, z=z)


def _brute_force_pam_ber(scheme: ModulationScheme, eb_n0_db: float) -> float:
    """Exact BER by enumerating all symbols and integrating Gaussian decision regions."""
    k = scheme.bits_per_symbol
    m_order = scheme.order
    sqrt_m = int(round(np.sqrt(m_order)))
    m_bits = k // 2

    # Enumerate all M constellation points from modulate()
    all_bits = np.array(
        [[(idx >> b) & 1 for b in range(k - 1, -1, -1)] for idx in range(m_order)],
        dtype=np.uint8,
    )
    syms = modulate(all_bits.reshape(-1), scheme)
    # Extract unique I-axis PAM levels and their m_bits Gray labels
    i_vals = np.real(syms)
    # Group by I coordinate (first m_bits bits)
    pam_levels: dict[float, tuple[int, ...]] = {}
    for idx in range(m_order):
        lv = round(float(i_vals[idx]), 10)
        if lv not in pam_levels:
            pam_levels[lv] = tuple(int(b) for b in all_bits[idx, :m_bits])
    sorted_levels = sorted(pam_levels.keys())
    assert len(sorted_levels) == sqrt_m

    # Midpoint decision boundaries between adjacent PAM levels
    boundaries = [
        0.5 * (sorted_levels[i] + sorted_levels[i + 1]) for i in range(sqrt_m - 1)
    ]
    eb_n0_lin = 10.0 ** (eb_n0_db / 10.0)
    # N0 = 1 / (k * Eb/N0), sigma_I = sqrt(N0 / 2)
    sigma_i = np.sqrt(1.0 / (2.0 * k * eb_n0_lin))

    total_err = 0.0
    for tx_lv in sorted_levels:
        tx_bits = pam_levels[tx_lv]
        for rx_idx, rx_lv in enumerate(sorted_levels):
            rx_bits = pam_levels[rx_lv]
            bit_errs = sum(a != b for a, b in zip(tx_bits, rx_bits, strict=True))
            if bit_errs == 0:
                continue
            lo = -np.inf if rx_idx == 0 else boundaries[rx_idx - 1]
            hi = np.inf if rx_idx == sqrt_m - 1 else boundaries[rx_idx]
            p_lo = 1.0 if lo == -np.inf else float(q_func((lo - tx_lv) / sigma_i))
            p_hi = 0.0 if hi == np.inf else float(q_func((hi - tx_lv) / sigma_i))
            prob = p_lo - p_hi
            total_err += prob * bit_errs

    return total_err / (sqrt_m * m_bits)


@pytest.mark.parametrize(
    ("scheme", "eb_n0_db"),
    [
        (ModulationScheme.QAM16, 0.0),
        (ModulationScheme.QAM16, 4.0),
        (ModulationScheme.QAM16, 10.0),
        (ModulationScheme.QAM64, 0.0),
        (ModulationScheme.QAM64, 4.0),
        (ModulationScheme.QAM64, 12.0),
    ],
    ids=["16qam-0db", "16qam-4db", "16qam-10db", "64qam-0db", "64qam-4db", "64qam-12db"],
)
def test_exact_mqam_matches_brute_force_enumeration(
    scheme: ModulationScheme, eb_n0_db: float
) -> None:
    exact = float(ber_mqam_awgn_exact(eb_n0_db, scheme.order))
    bf = _brute_force_pam_ber(scheme, eb_n0_db)
    assert exact == pytest.approx(bf, rel=1e-8)


def test_exact_mqam_approaches_approx_at_high_snr() -> None:
    for m_order, eb_db in ((16, 16.0), (64, 22.0)):
        exact = float(ber_mqam_awgn_exact(eb_db, m_order))
        approx = float(ber_mqam_awgn_approx(eb_db, m_order))
        assert exact == pytest.approx(approx, rel=1e-3)


def test_rician_bpsk_limits() -> None:
    for eb_db in (0.0, 5.0, 10.0):
        k0 = float(ber_bpsk_rician(eb_db, rician_k_lin=0.0))
        ray = float(ber_bpsk_rayleigh(eb_db))
        assert k0 == pytest.approx(ray, rel=1e-9)

        k_high = float(ber_bpsk_rician(eb_db, rician_k_db=40.0))
        awgn = float(ber_bpsk_awgn(eb_db))
        assert k_high == pytest.approx(awgn, rel=2e-2)

    assert theoretical_ber(5.0, ModulationScheme.BPSK, ChannelType.RICIAN, rician_k_db=3.0) == (
        pytest.approx(ber_bpsk_rician(5.0, rician_k_db=3.0), rel=1e-12)
    )
    with pytest.raises(ValueError):
        ber_bpsk_rician(5.0, rician_k_lin=-0.1)
