"""Rate-1/2 constraint-length-7 convolutional encoder and hard-decision Viterbi decoder."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

CONSTRAINT_LEN = 7
NUM_STATES = 1 << (CONSTRAINT_LEN - 1)  # 64 states
GEN_1 = 0o171  # 1111001
GEN_2 = 0o133  # 1011011


def _parity(val: int) -> int:
    return val.bit_count() & 1


def _build_trellis() -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.uint8]]:
    """Precompute next_state[state, bit], prev_state[state, 2], and output[state, bit, 2]."""
    next_state = np.zeros((NUM_STATES, 2), dtype=np.int64)
    output_bits = np.zeros((NUM_STATES, 2, 2), dtype=np.uint8)
    for state in range(NUM_STATES):
        for bit in (0, 1):
            reg = (bit << (CONSTRAINT_LEN - 1)) | state
            n_state = reg >> 1
            next_state[state, bit] = n_state
            output_bits[state, bit, 0] = _parity(reg & GEN_1)
            output_bits[state, bit, 1] = _parity(reg & GEN_2)
    return next_state, np.zeros((NUM_STATES, 2), dtype=np.int64), output_bits


_NEXT_STATE, _, _OUTPUT_BITS = _build_trellis()


def conv_encode(bits: NDArray[np.uint8], terminate: bool = True) -> NDArray[np.uint8]:
    """Encode 1-D bit array with rate-1/2 K=7 (171, 133 octal) convolutional code."""
    bits_arr = np.asarray(bits, dtype=np.uint8)
    if bits_arr.ndim != 1:
        raise ValueError("bits must be 1-D")
    if terminate:
        tail = np.zeros(CONSTRAINT_LEN - 1, dtype=np.uint8)
        stream = np.concatenate([bits_arr, tail])
    else:
        stream = bits_arr

    out = np.empty(stream.size * 2, dtype=np.uint8)
    state = 0
    for idx, bit in enumerate(stream):
        b = int(bit) & 1
        out[2 * idx] = _OUTPUT_BITS[state, b, 0]
        out[2 * idx + 1] = _OUTPUT_BITS[state, b, 1]
        state = int(_NEXT_STATE[state, b])
    return out


def viterbi_decode_hard(
    coded_bits: NDArray[np.uint8], terminated: bool = True
) -> NDArray[np.uint8]:
    """Hard-decision Viterbi decoder for rate-1/2 K=7 (171, 133 octal) code."""
    rx = np.asarray(coded_bits, dtype=np.uint8)
    if rx.ndim != 1 or rx.size % 2 != 0:
        raise ValueError("coded_bits must be 1-D with even length")
    n_steps = rx.size // 2
    if n_steps == 0:
        return np.empty(0, dtype=np.uint8)

    rx_pairs = rx.reshape(n_steps, 2)
    inf = 10**9
    path_metric = np.full(NUM_STATES, inf, dtype=np.int64)
    path_metric[0] = 0

    survivor_prev = np.zeros((n_steps, NUM_STATES), dtype=np.int64)
    survivor_bit = np.zeros((n_steps, NUM_STATES), dtype=np.uint8)

    for t in range(n_steps):
        obs = rx_pairs[t]
        new_metric = np.full(NUM_STATES, inf, dtype=np.int64)
        for state in range(NUM_STATES):
            pm = path_metric[state]
            if pm >= inf:
                continue
            for bit in (0, 1):
                ns = int(_NEXT_STATE[state, bit])
                exp = _OUTPUT_BITS[state, bit]
                dist = int(exp[0] != obs[0]) + int(exp[1] != obs[1])
                cand = pm + dist
                if cand < new_metric[ns]:
                    new_metric[ns] = cand
                    survivor_prev[t, ns] = state
                    survivor_bit[t, ns] = bit
        path_metric = new_metric

    state = 0 if terminated else int(np.argmin(path_metric))
    decoded = np.empty(n_steps, dtype=np.uint8)
    for t in range(n_steps - 1, -1, -1):
        decoded[t] = survivor_bit[t, state]
        state = int(survivor_prev[t, state])

    if terminated:
        return decoded[: -(CONSTRAINT_LEN - 1)]
    return decoded
