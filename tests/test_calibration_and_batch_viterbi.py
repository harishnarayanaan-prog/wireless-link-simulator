"""Tests for vectorised batch Viterbi decoder and seed-stream independence."""

from __future__ import annotations

import numpy as np

from wls.channels import ChannelType
from wls.coding import (
    conv_encode,
    conv_encode_batch,
    viterbi_decode_hard,
    viterbi_decode_hard_batch,
)
from wls.engine import simulate_ber_curve
from wls.modulation import ModulationScheme


def test_batch_viterbi_matches_scalar_exact_and_with_errors() -> None:
    rng = np.random.default_rng(12345)
    bits_batch = rng.integers(0, 2, size=(12, 80), dtype=np.uint8)
    coded_batch = conv_encode_batch(bits_batch, terminate=True)

    for i in range(bits_batch.shape[0]):
        np.testing.assert_array_equal(coded_batch[i], conv_encode(bits_batch[i], terminate=True))

    # Inject a few random bit flips (within K=7 free-distance correction capability)
    noisy = coded_batch.copy()
    for i in range(bits_batch.shape[0]):
        noisy[i, (i * 7) % noisy.shape[1]] ^= 1
        noisy[i, (i * 13 + 3) % noisy.shape[1]] ^= 1

    decoded_batch = viterbi_decode_hard_batch(noisy, terminated=True)
    for i in range(bits_batch.shape[0]):
        scalar_dec = viterbi_decode_hard(noisy[i], terminated=True)
        np.testing.assert_array_equal(decoded_batch[i], scalar_dec)
        np.testing.assert_array_equal(decoded_batch[i], bits_batch[i])


def test_simulate_ber_curve_uses_distinct_seeds_per_point() -> None:
    res = simulate_ber_curve(
        ModulationScheme.BPSK,
        ChannelType.AWGN,
        [0.0, 1.0, 2.0],
        min_errors=20,
        max_bits=50_000,
        batch_symbols=10_000,
        seed=9000,
    )
    seeds = [r.seed for r in res]
    assert len(set(seeds)) == 3
    assert seeds == [9000, 9001, 9002]
