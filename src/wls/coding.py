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


def _build_trellis() -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.uint8],
    NDArray[np.int64],
    NDArray[np.uint8],
]:
    """Precompute forward and backward trellis tables for K=7 rate-1/2 code."""
    next_state = np.zeros((NUM_STATES, 2), dtype=np.int64)
    output_bits = np.zeros((NUM_STATES, 2, 2), dtype=np.uint8)
    prev_state = np.zeros((NUM_STATES, 2), dtype=np.int64)
    prev_out = np.zeros((NUM_STATES, 2, 2), dtype=np.uint8)
    for state in range(NUM_STATES):
        for bit in (0, 1):
            reg = (bit << (CONSTRAINT_LEN - 1)) | state
            n_state = reg >> 1
            next_state[state, bit] = n_state
            b0 = _parity(reg & GEN_1)
            b1 = _parity(reg & GEN_2)
            output_bits[state, bit, 0] = b0
            output_bits[state, bit, 1] = b1
            prev_idx = state & 1
            prev_state[n_state, prev_idx] = state
            prev_out[n_state, prev_idx, 0] = b0
            prev_out[n_state, prev_idx, 1] = b1
    return next_state, prev_state, output_bits, prev_state, prev_out


_NEXT_STATE, _, _OUTPUT_BITS, _PREV_STATE, _PREV_OUT = _build_trellis()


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


def conv_encode_batch(bits_batch: NDArray[np.uint8], terminate: bool = True) -> NDArray[np.uint8]:
    """Encode a 2-D batch of bit frames (B, L) in parallel across frames."""
    arr = np.asarray(bits_batch, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("bits_batch must be 2-D (batch, frame_len)")
    batch_size = arr.shape[0]
    if terminate:
        tail = np.zeros((batch_size, CONSTRAINT_LEN - 1), dtype=np.uint8)
        stream = np.concatenate([arr, tail], axis=1)
    else:
        stream = arr

    n_steps = stream.shape[1]
    out = np.empty((batch_size, n_steps * 2), dtype=np.uint8)
    states = np.zeros(batch_size, dtype=np.int64)
    for t in range(n_steps):
        b = stream[:, t] & 1
        out[:, 2 * t] = _OUTPUT_BITS[states, b, 0]
        out[:, 2 * t + 1] = _OUTPUT_BITS[states, b, 1]
        states = _NEXT_STATE[states, b]
    return out


def viterbi_decode_hard_batch(
    coded_batch: NDArray[np.uint8], terminated: bool = True
) -> NDArray[np.uint8]:
    """Vectorised hard-decision Viterbi decoder across frames (B, 2*n_steps)."""
    rx = np.asarray(coded_batch, dtype=np.uint8)
    if rx.ndim != 2 or rx.shape[1] % 2 != 0:
        raise ValueError("coded_batch must be 2-D with even number of columns")
    batch_size = rx.shape[0]
    n_steps = rx.shape[1] // 2
    if n_steps == 0:
        return np.empty((batch_size, 0), dtype=np.uint8)

    rx_pairs = rx.reshape(batch_size, n_steps, 2)
    inf = 10**9
    path_metric = np.full((batch_size, NUM_STATES), inf, dtype=np.int32)
    path_metric[:, 0] = 0

    survivor_prev = np.empty((batch_size, n_steps, NUM_STATES), dtype=np.int16)
    state_idx = np.arange(NUM_STATES)[None, :]

    for t in range(n_steps):
        obs = rx_pairs[:, t, :]  # (B, 2)
        d0 = (obs[:, 0, None, None] != _PREV_OUT[None, :, :, 0]).astype(np.int32)
        d1 = (obs[:, 1, None, None] != _PREV_OUT[None, :, :, 1]).astype(np.int32)
        cand = path_metric[:, _PREV_STATE] + d0 + d1  # (B, 64, 2)
        choice = np.argmin(cand, axis=2)  # (B, 64)
        path_metric = np.take_along_axis(cand, choice[:, :, None], axis=2)[:, :, 0]
        survivor_prev[:, t, :] = _PREV_STATE[state_idx, choice]

    if terminated:
        states = np.zeros(batch_size, dtype=np.int64)
    else:
        states = np.argmin(path_metric, axis=1)

    decoded = np.empty((batch_size, n_steps), dtype=np.uint8)
    batch_idx = np.arange(batch_size)
    for t in range(n_steps - 1, -1, -1):
        decoded[:, t] = (states >> (CONSTRAINT_LEN - 2)).astype(np.uint8)
        states = survivor_prev[batch_idx, t, states]

    if terminated:
        return decoded[:, : -(CONSTRAINT_LEN - 1)]
    return decoded
