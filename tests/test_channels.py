"""Tests for channel models and Eb/N0 <-> Es/N0 <-> SNR conversions."""

from __future__ import annotations

import numpy as np
import pytest

from wls.channels import (
    ChannelType,
    apply_awgn,
    apply_channel,
    eb_n0_db_to_es_n0_db,
    eb_n0_db_to_snr_db,
    generate_flat_fading_gains,
    noise_variance_from_eb_n0,
)


@pytest.mark.parametrize(
    ("eb_n0_db", "k", "expected_es_n0_db"),
    [
        (10.0, 1, 10.0),
        (10.0, 2, 13.010299956639813),
        (10.0, 4, 16.020599913279625),
        (10.0, 6, 17.781512503836435),
    ],
    ids=["bpsk", "qpsk", "16qam", "64qam"],
)
def test_eb_n0_to_es_n0_hand_computed(
    eb_n0_db: float, k: int, expected_es_n0_db: float
) -> None:
    assert eb_n0_db_to_es_n0_db(eb_n0_db, k) == pytest.approx(expected_es_n0_db, rel=1e-12)


def test_eb_n0_to_snr_with_oversampling_and_rate() -> None:
    # QPSK (k=2), rate 1/2, oversampling 4 -> 10 + 10*log10(2*0.5) - 10*log10(4) = 10 - 6.0206
    snr_db = eb_n0_db_to_snr_db(10.0, bits_per_symbol=2, oversampling=4, code_rate=0.5)
    assert snr_db == pytest.approx(10.0 - 10.0 * np.log10(4.0), rel=1e-12)


def test_awgn_noise_variance_matches_n0() -> None:
    eb_n0_db = 7.0
    k = 4
    expected_n0 = noise_variance_from_eb_n0(eb_n0_db, bits_per_symbol=k)
    rng = np.random.default_rng(123)
    zeros = np.zeros(200_000, dtype=np.complex128)
    noisy = apply_awgn(zeros, noise_variance=expected_n0, rng=rng)
    measured_var = float(np.mean(np.abs(noisy) ** 2))
    assert measured_var == pytest.approx(expected_n0, rel=0.02)


@pytest.mark.parametrize(
    ("channel", "k_db"),
    [
        (ChannelType.AWGN, 0.0),
        (ChannelType.RAYLEIGH, 0.0),
        (ChannelType.RICIAN, 6.0),
    ],
    ids=["awgn", "rayleigh", "rician-6dB"],
)
def test_fading_unit_mean_power(channel: ChannelType, k_db: float) -> None:
    rng = np.random.default_rng(99)
    h = generate_flat_fading_gains(100_000, channel=channel, rng=rng, rician_k_db=k_db)
    mean_power = float(np.mean(np.abs(h) ** 2))
    assert mean_power == pytest.approx(1.0, rel=0.03)


def test_apply_channel_noiseless_recovers_symbols() -> None:
    rng = np.random.default_rng(7)
    tx = np.array([1 + 0j, -1 + 0j, 0 + 1j, 0 - 1j], dtype=np.complex128)
    rx_eq, _ = apply_channel(tx, ChannelType.RAYLEIGH, noise_variance=0.0, rng=rng)
    np.testing.assert_allclose(rx_eq, tx, atol=1e-12)


def test_channels_invalid_args() -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        eb_n0_db_to_es_n0_db(10.0, 0)
    with pytest.raises(ValueError):
        eb_n0_db_to_snr_db(10.0, 0)
    with pytest.raises(ValueError):
        eb_n0_db_to_snr_db(10.0, 2, oversampling=0)
    with pytest.raises(ValueError):
        eb_n0_db_to_snr_db(10.0, 2, code_rate=1.5)
    with pytest.raises(ValueError):
        noise_variance_from_eb_n0(10.0, 2, symbol_energy=0.0)
    with pytest.raises(ValueError):
        apply_awgn(np.zeros(4, dtype=np.complex128), -1.0, rng)
