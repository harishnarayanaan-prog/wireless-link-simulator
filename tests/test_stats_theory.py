"""Tests for Wilson intervals and closed-form communication theory."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wls.channels import ChannelType
from wls.modulation import ModulationScheme
from wls.stats import wilson_interval
from wls.theory import (
    ber_bpsk_awgn,
    ber_bpsk_rayleigh,
    ber_mqam_awgn_approx,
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
