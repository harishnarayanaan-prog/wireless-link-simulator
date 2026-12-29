"""Tests for OFDM, convolutional coding / Viterbi, and ZF/MMSE equalizers."""

from __future__ import annotations

import numpy as np
import pytest

from wls.channels import apply_awgn, noise_variance_from_eb_n0
from wls.coding import conv_encode, viterbi_decode_hard
from wls.equalizer import equalize_mmse, equalize_zf
from wls.modulation import ModulationScheme, demodulate_hard, modulate
from wls.ofdm import ofdm_overhead_db, simulate_ofdm_awgn_or_multipath
from wls.stats import wilson_interval
from wls.theory import ber_bpsk_awgn


def test_ofdm_ifft_fft_roundtrip_and_noiseless_multipath() -> None:
    rng = np.random.default_rng(10)
    n_fft = 64
    cp_len = 16
    n_pilots = 8
    n_data = n_fft - n_pilots
    bits = rng.integers(0, 2, size=10 * n_data * 2, dtype=np.uint8)
    h_cir = np.array([0.8 + 0j, 0.4 + 0.2j, -0.2 + 0.1j], dtype=np.complex128)

    rx_perfect, ber_perfect = simulate_ofdm_awgn_or_multipath(
        bits,
        ModulationScheme.QPSK,
        eb_n0_db=10.0,
        h_cir=h_cir,
        n_fft=n_fft,
        cp_len=cp_len,
        n_pilots=n_pilots,
        use_pilot_ls=False,
        noiseless=True,
    )
    assert ber_perfect == 0.0
    np.testing.assert_array_equal(rx_perfect, bits)

    rx_ls, ber_ls = simulate_ofdm_awgn_or_multipath(
        bits,
        ModulationScheme.QPSK,
        eb_n0_db=10.0,
        h_cir=h_cir,
        n_fft=n_fft,
        cp_len=cp_len,
        n_pilots=n_pilots,
        use_pilot_ls=True,
        noiseless=True,
    )
    assert ber_ls == 0.0
    np.testing.assert_array_equal(rx_ls, bits)


def test_ofdm_awgn_matches_single_carrier_after_overhead() -> None:
    rng = np.random.default_rng(21)
    n_fft = 64
    cp_len = 16
    n_pilots = 8
    n_data = n_fft - n_pilots
    bits = rng.integers(0, 2, size=2000 * n_data * 2, dtype=np.uint8)
    eb_n0_db = 6.0
    _, sim_ber = simulate_ofdm_awgn_or_multipath(
        bits,
        ModulationScheme.QPSK,
        eb_n0_db=eb_n0_db,
        n_fft=n_fft,
        cp_len=cp_len,
        n_pilots=n_pilots,
        use_pilot_ls=False,
        seed=42,
    )
    overhead = ofdm_overhead_db(n_fft=n_fft, cp_len=cp_len, n_pilots=n_pilots)
    eff_eb_n0_db = eb_n0_db - overhead
    theory = float(ber_bpsk_awgn(eff_eb_n0_db))
    errors = int(round(sim_ber * bits.size))
    _, low, high = wilson_interval(errors, bits.size)
    assert low <= theory <= high


def test_viterbi_noiseless_and_error_correction() -> None:
    rng = np.random.default_rng(55)
    info = rng.integers(0, 2, size=100, dtype=np.uint8)
    coded = conv_encode(info, terminate=True)
    decoded = viterbi_decode_hard(coded, terminated=True)
    np.testing.assert_array_equal(decoded, info)

    # Flip 2 isolated bits well separated in time; K=7 free distance=10 corrects this easily
    corrupted = coded.copy()
    corrupted[10] ^= 1
    corrupted[80] ^= 1
    decoded_corr = viterbi_decode_hard(corrupted, terminated=True)
    np.testing.assert_array_equal(decoded_corr, info)


def test_viterbi_coding_gain_over_uncoded_bpsk() -> None:
    rng = np.random.default_rng(77)
    info = rng.integers(0, 2, size=20_000, dtype=np.uint8)
    coded = conv_encode(info, terminate=True)
    tx_sym = modulate(coded, ModulationScheme.BPSK)
    # Rate 1/2 -> code_rate = 0.5
    n0 = noise_variance_from_eb_n0(5.0, bits_per_symbol=1, code_rate=0.5)
    rx_sym = apply_awgn(tx_sym, noise_variance=n0, rng=rng)
    rx_coded = demodulate_hard(rx_sym, ModulationScheme.BPSK)
    decoded = viterbi_decode_hard(rx_coded, terminated=True)
    coded_ber = float(np.mean(decoded != info))
    uncoded_ber = float(ber_bpsk_awgn(5.0))
    assert coded_ber < uncoded_ber


def test_zf_and_mmse_equalizers() -> None:
    h_freq = np.array([1.0 + 0j, 0.1 + 0j, 0.8 + 0j, 0.5 + 0.2j], dtype=np.complex128)
    tx = np.array([1 + 0j, -1 + 0j, 1 + 0j, -1 + 0j], dtype=np.complex128)
    rx = h_freq * tx
    np.testing.assert_allclose(equalize_zf(rx, h_freq), tx, atol=1e-12)
    # MMSE with zero noise equals ZF
    np.testing.assert_allclose(equalize_mmse(rx, h_freq, noise_variance=0.0), tx, atol=1e-12)
    # MMSE with positive noise shrinks deep fade (index 1 where |H|=0.1) less than ZF amplifies
    mmse_out = equalize_mmse(rx, h_freq, noise_variance=0.1)
    assert np.abs(mmse_out[1]) < np.abs(tx[1])

    with pytest.raises(ValueError):
        equalize_mmse(rx, h_freq, noise_variance=-0.1)
    with pytest.raises(ValueError):
        equalize_mmse(rx, h_freq, noise_variance=0.1, signal_power=0.0)
