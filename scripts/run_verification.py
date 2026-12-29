"""Run the pre-registered Phase 2 verification protocol (exact M-QAM, Rician, OFDM, coding)."""

from __future__ import annotations

import numpy as np

from wls.channels import ChannelType, apply_awgn, noise_variance_from_eb_n0
from wls.coding import conv_encode, viterbi_decode_hard
from wls.engine import simulate_ber_curve
from wls.modulation import ModulationScheme, demodulate_hard, modulate
from wls.ofdm import ofdm_overhead_db, simulate_ofdm_awgn_or_multipath
from wls.stats import wilson_interval
from wls.theory import ber_bpsk_awgn, theoretical_ber


def run_ber_sweep() -> None:
    configs = [
        (ModulationScheme.BPSK, ChannelType.AWGN, np.arange(0, 15, 1), 0.0),
        (ModulationScheme.QPSK, ChannelType.AWGN, np.arange(0, 15, 1), 0.0),
        (ModulationScheme.BPSK, ChannelType.RAYLEIGH, np.arange(0, 15, 1), 0.0),
        (ModulationScheme.BPSK, ChannelType.RICIAN, np.arange(0, 15, 1), 3.0),
        (ModulationScheme.BPSK, ChannelType.RICIAN, np.arange(0, 15, 1), 10.0),
        (ModulationScheme.QAM16, ChannelType.AWGN, np.arange(0, 19, 1), 0.0),
        (ModulationScheme.QAM64, ChannelType.AWGN, np.arange(0, 23, 1), 0.0),
    ]

    total_points = 0
    covered_points = 0
    misses: list[str] = []

    print("### 1. Single-Carrier Exact-Theory Verification Sweep (seed=20261229)\n")
    print(
        "| Scheme | Channel | K (dB) | Eb/N0 (dB) | Bits | Errors | Sim BER | "
        "95% Wilson CI | Theory BER | In CI |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---|---:|---|")

    for cfg_idx, (scheme, channel, grid, k_db) in enumerate(configs):
        results = simulate_ber_curve(
            scheme=scheme,
            channel=channel,
            eb_n0_db_grid=grid,
            min_errors=100,
            max_bits=20_000_000,
            batch_symbols=100_000,
            seed=20261229 + cfg_idx * 100,
            rician_k_db=k_db,
        )
        for r in results:
            th = float(
                theoretical_ber(
                    r.eb_n0_db,
                    scheme=scheme,
                    channel=channel,
                    rician_k_db=k_db,
                )
            )
            in_ci = r.ber_ci_low <= th <= r.ber_ci_high
            total_points += 1
            if in_ci:
                covered_points += 1
            else:
                k_label = f" (K={k_db:.0f}dB)" if channel == ChannelType.RICIAN else ""
                misses.append(
                    f"{scheme.value} {channel.value}{k_label} @ {r.eb_n0_db:.0f} dB: "
                    f"sim={r.ber:.4e} [{r.ber_ci_low:.4e}, {r.ber_ci_high:.4e}], theory={th:.4e}"
                )
            k_str = f"{k_db:.0f}" if channel == ChannelType.RICIAN else "-"
            print(
                f"| {scheme.value} | {channel.value} | {k_str} | {r.eb_n0_db:.0f} | "
                f"{r.total_bits} | {r.bit_errors} | {r.ber:.3e} | "
                f"[{r.ber_ci_low:.3e}, {r.ber_ci_high:.3e}] | {th:.3e} | "
                f"{'PASS' if in_ci else 'MISS'} |"
            )

    pct = 100.0 * covered_points / total_points
    print(
        f"\nSummary: {covered_points}/{total_points} ({pct:.1f}%) "
        "grid points have exact theory inside 95% Wilson CI "
        "(expected ~95% by chance; criterion >= 90%)."
    )
    if misses:
        print("Misses:")
        for m in misses:
            print(f"  - {m}")


def run_ofdm_sweep() -> None:
    print("\n### 2. OFDM Verification Sweep (QPSK, N_fft=64, CP=16, Pilots=8)\n")
    overhead = ofdm_overhead_db(n_fft=64, cp_len=16, n_pilots=8)
    print(f"Documented CP + pilot overhead: {overhead:.4f} dB\n")
    n_data = 64 - 8
    n_bits = 4000 * n_data * 2  # 448,000 bits per point
    rng = np.random.default_rng(20261229)
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    h_cir = np.array([0.8 + 0j, 0.4 + 0.2j, -0.2 + 0.1j], dtype=np.complex128)

    print(
        "| Eb/N0 (dB) | AWGN OFDM BER (95% CI) | SC Theory (Eb/N0 - Overhead) | In CI | "
        "Multipath Perfect CSI (95% CI) | Multipath LS Pilot (95% CI) |"
    )
    print("|---:|---|---|---|---:|---:|")

    for idx, eb_db in enumerate(np.arange(0, 12, 2)):
        _, ber_awgn = simulate_ofdm_awgn_or_multipath(
            bits,
            ModulationScheme.QPSK,
            eb_n0_db=float(eb_db),
            n_fft=64,
            cp_len=16,
            n_pilots=8,
            use_pilot_ls=False,
            seed=3000 + idx,
        )
        err_awgn = int(round(ber_awgn * n_bits))
        _, awgn_lo, awgn_hi = wilson_interval(err_awgn, n_bits)
        th = float(ber_bpsk_awgn(float(eb_db) - overhead))
        in_ci = "PASS" if awgn_lo <= th <= awgn_hi else "MISS"

        _, ber_perf = simulate_ofdm_awgn_or_multipath(
            bits,
            ModulationScheme.QPSK,
            eb_n0_db=float(eb_db),
            h_cir=h_cir,
            n_fft=64,
            cp_len=16,
            n_pilots=8,
            use_pilot_ls=False,
            seed=4000 + idx,
        )
        _, p_lo, p_hi = wilson_interval(int(round(ber_perf * n_bits)), n_bits)

        _, ber_ls = simulate_ofdm_awgn_or_multipath(
            bits,
            ModulationScheme.QPSK,
            eb_n0_db=float(eb_db),
            h_cir=h_cir,
            n_fft=64,
            cp_len=16,
            n_pilots=8,
            use_pilot_ls=True,
            seed=5000 + idx,
        )
        _, ls_lo, ls_hi = wilson_interval(int(round(ber_ls * n_bits)), n_bits)

        print(
            f"| {eb_db:.0f} | {ber_awgn:.3e} [{awgn_lo:.3e}, {awgn_hi:.3e}] | {th:.3e} | "
            f"{in_ci} | {ber_perf:.3e} [{p_lo:.3e}, {p_hi:.3e}] | "
            f"{ber_ls:.3e} [{ls_lo:.3e}, {ls_hi:.3e}] |"
        )


def _interp_eb_n0(grid: np.ndarray, ber_vals: np.ndarray, target: float) -> float | None:
    log_b = np.log10(np.maximum(ber_vals, 1e-12))
    log_t = np.log10(target)
    for i in range(len(grid) - 1):
        if (log_b[i] >= log_t >= log_b[i + 1]) or (log_b[i] <= log_t <= log_b[i + 1]):
            frac = (log_t - log_b[i]) / (log_b[i + 1] - log_b[i])
            return float(grid[i] + frac * (grid[i + 1] - grid[i]))
    return None


def run_coding_sweep() -> None:
    print("\n### 3. Convolutional Code (Rate 1/2, K=7, Hard-Decision Viterbi) over BPSK/AWGN\n")
    print(
        "Eb/N0 is defined per **information bit** (noise variance accounts for code_rate = 0.5).\n"
    )
    grid = np.arange(0.0, 9.0, 1.0)
    n_info = 20_000
    rng = np.random.default_rng(777)

    coded_bers = []
    coded_los = []
    coded_his = []
    uncoded_bers = []

    print("| Eb/N0 (dB) | Uncoded Theory BER | Coded Sim BER | 95% Wilson CI |")
    print("|---:|---:|---:|---|")

    for idx, eb_db in enumerate(grid):
        block_size = 1000
        n_blocks = n_info // block_size
        errors = 0
        total = n_blocks * block_size
        n0 = noise_variance_from_eb_n0(float(eb_db), bits_per_symbol=1, code_rate=0.5)
        b_rng = np.random.default_rng(8000 + idx)
        for _ in range(n_blocks):
            info = rng.integers(0, 2, size=block_size, dtype=np.uint8)
            coded = conv_encode(info, terminate=True)
            tx = modulate(coded, ModulationScheme.BPSK)
            rx = apply_awgn(tx, noise_variance=n0, rng=b_rng)
            rx_hard = demodulate_hard(rx, ModulationScheme.BPSK)
            dec = viterbi_decode_hard(rx_hard, terminated=True)
            errors += int(np.count_nonzero(dec != info))

        ber_c, c_lo, c_hi = wilson_interval(errors, total)
        ber_u = float(ber_bpsk_awgn(float(eb_db)))
        coded_bers.append(ber_c)
        coded_los.append(c_lo)
        coded_his.append(c_hi)
        uncoded_bers.append(ber_u)
        print(f"| {eb_db:.0f} | {ber_u:.3e} | {ber_c:.3e} | [{c_lo:.3e}, {c_hi:.3e}] |")

    c_arr = np.array(coded_bers)
    lo_arr = np.array(coded_los)
    hi_arr = np.array(coded_his)
    u_arr = np.array(uncoded_bers)

    for target in (1e-3, 1e-4):
        eb_u = _interp_eb_n0(grid, u_arr, target)
        eb_c = _interp_eb_n0(grid, c_arr, target)
        eb_c_lo = _interp_eb_n0(grid, lo_arr, target)
        eb_c_hi = _interp_eb_n0(grid, hi_arr, target)
        if eb_u and eb_c and eb_c_lo and eb_c_hi:
            gain = eb_u - eb_c
            gain_lo = eb_u - eb_c_hi
            gain_hi = eb_u - eb_c_lo
            print(
                f"\nMeasured coding gain at BER={target:.0e}: "
                f"{gain:.2f} dB (95% CI [{gain_lo:.2f}, {gain_hi:.2f}] dB; "
                f"uncoded={eb_u:.2f} dB, coded={eb_c:.2f} dB)."
            )


def main() -> None:
    run_ber_sweep()
    run_ofdm_sweep()
    run_coding_sweep()


if __name__ == "__main__":
    main()
