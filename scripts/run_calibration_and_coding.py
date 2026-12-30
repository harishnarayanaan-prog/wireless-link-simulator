"""Pre-registered 20-seed coverage calibration and >=2M-bit vectorised Viterbi coding sweep."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wls.channels import ChannelType, apply_awgn, noise_variance_from_eb_n0
from wls.coding import conv_encode_batch, viterbi_decode_hard_batch
from wls.engine import simulate_ber_curve
from wls.modulation import ModulationScheme, demodulate_hard, modulate
from wls.stats import wilson_interval
from wls.theory import ber_bpsk_awgn, theoretical_ber

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"


def run_20_seed_calibration(n_seeds: int = 20, max_bits: int = 2_000_000) -> dict[str, object]:
    configs = [
        (ModulationScheme.BPSK, ChannelType.AWGN, np.arange(0, 15, 1), 0.0),
        (ModulationScheme.QPSK, ChannelType.AWGN, np.arange(0, 15, 1), 0.0),
        (ModulationScheme.BPSK, ChannelType.RAYLEIGH, np.arange(0, 15, 1), 0.0),
        (ModulationScheme.BPSK, ChannelType.RICIAN, np.arange(0, 15, 1), 3.0),
        (ModulationScheme.BPSK, ChannelType.RICIAN, np.arange(0, 15, 1), 10.0),
        (ModulationScheme.QAM16, ChannelType.AWGN, np.arange(0, 19, 1), 0.0),
        (ModulationScheme.QAM64, ChannelType.AWGN, np.arange(0, 23, 1), 0.0),
    ]

    used_seeds: set[int] = set()
    per_seed: list[dict[str, object]] = []
    z_residuals: list[float] = []
    non_degen_covered = 0
    non_degen_total = 0

    for s in range(n_seeds):
        base_seed = 5_000_000 + s * 10_000
        covered = 0
        total = 0
        for cfg_idx, (scheme, channel, grid, k_db) in enumerate(configs):
            curve_seed = base_seed + cfg_idx * 100
            results = simulate_ber_curve(
                scheme=scheme,
                channel=channel,
                eb_n0_db_grid=grid,
                min_errors=100,
                max_bits=max_bits,
                batch_symbols=100_000,
                seed=curve_seed,
                rician_k_db=k_db,
            )
            for r in results:
                assert r.seed not in used_seeds, f"Duplicate seed {r.seed}"
                used_seeds.add(r.seed)
                th = float(
                    theoretical_ber(
                        r.eb_n0_db,
                        scheme=scheme,
                        channel=channel,
                        rician_k_db=k_db,
                    )
                )
                in_ci = r.ber_ci_low <= th <= r.ber_ci_high
                total += 1
                if in_ci:
                    covered += 1

                expected_err = r.total_bits * th
                if expected_err >= 5.0 and 0.0 < th < 1.0:
                    se = np.sqrt(th * (1.0 - th) / r.total_bits)
                    z_residuals.append(float((r.ber - th) / se))
                    non_degen_total += 1
                    if in_ci:
                        non_degen_covered += 1

        per_seed.append(
            {
                "seed_index": s,
                "base_seed": base_seed,
                "covered": covered,
                "total": total,
                "fraction": round(covered / total, 4),
            }
        )

    pooled_cov = sum(int(p["covered"]) for p in per_seed)
    pooled_tot = sum(int(p["total"]) for p in per_seed)
    z_arr = np.array(z_residuals, dtype=np.float64)
    z_mean = float(np.mean(z_arr))
    z_std = float(np.std(z_arr, ddof=1))

    # Normal Q-Q plot
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    qq_path = FIG_DIR / "qq_calibration.png"
    sorted_z = np.sort(z_arr)
    probs = (np.arange(1, sorted_z.size + 1) - 0.5) / sorted_z.size
    theo_q = norm.ppf(probs)

    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=150)
    ax.scatter(
        theo_q,
        sorted_z,
        s=10,
        alpha=0.6,
        label=f"Standardized residuals (N={sorted_z.size})",
    )
    lim = max(3.5, float(np.max(np.abs(theo_q))))
    ax.plot([-lim, lim], [-lim, lim], "r--", lw=1.2, label="y = x (N(0,1))")
    ax.set_xlabel("Theoretical Normal Quantiles N(0, 1)")
    ax.set_ylabel("Observed Standardized Residual z")
    ax.set_title(f"20-Seed Calibration Q-Q Plot (mean={z_mean:.3f}, std={z_std:.3f})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(qq_path)
    plt.close(fig)

    _, p_lo, p_hi = wilson_interval(pooled_cov, pooled_tot)
    _, nd_lo, nd_hi = wilson_interval(non_degen_covered, non_degen_total)

    return {
        "n_seeds": n_seeds,
        "unique_seeds_checked": len(used_seeds),
        "per_seed": per_seed,
        "pooled_covered": pooled_cov,
        "pooled_total": pooled_tot,
        "pooled_fraction": round(pooled_cov / pooled_tot, 4),
        "pooled_ci95": [round(p_lo, 4), round(p_hi, 4)],
        "non_degen_covered": non_degen_covered,
        "non_degen_total": non_degen_total,
        "non_degen_fraction": round(non_degen_covered / non_degen_total, 4),
        "non_degen_ci95": [round(nd_lo, 4), round(nd_hi, 4)],
        "z_count": int(z_arr.size),
        "z_mean": round(z_mean, 4),
        "z_std": round(z_std, 4),
        "qq_plot": str(qq_path),
    }


def run_vectorised_coding_sweep() -> dict[str, object]:
    """Run >=2e6 information bits/point near 1e-4 crossing using batch Viterbi."""
    eb_grid = [0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]
    frame_len = 1000
    batch_frames = 500
    n_batches = 4  # 4 * 500 * 1000 = 2,000,000 information bits per point
    total_info_bits = frame_len * batch_frames * n_batches

    rows: list[dict[str, object]] = []
    for idx, eb_db in enumerate(eb_grid):
        rng = np.random.default_rng(7_000_000 + idx)
        noise_var = noise_variance_from_eb_n0(eb_db, bits_per_symbol=1, code_rate=0.5)
        errors = 0
        for _ in range(n_batches):
            info_bits = rng.integers(0, 2, size=(batch_frames, frame_len), dtype=np.uint8)
            coded = conv_encode_batch(info_bits, terminate=True)
            tx_sym = modulate(coded.ravel(), ModulationScheme.BPSK)
            rx_sym = apply_awgn(tx_sym, noise_var, rng=rng)
            rx_bits = demodulate_hard(rx_sym, ModulationScheme.BPSK).reshape(coded.shape)
            dec_bits = viterbi_decode_hard_batch(rx_bits, terminated=True)
            errors += int(np.count_nonzero(info_bits != dec_bits))

        ber, lo, hi = wilson_interval(errors, total_info_bits)
        unc_th = float(ber_bpsk_awgn(eb_db))
        rows.append(
            {
                "eb_n0_db": eb_db,
                "info_bits": total_info_bits,
                "errors": errors,
                "coded_ber": ber,
                "ci_low": lo,
                "ci_high": hi,
                "uncoded_theory": unc_th,
            }
        )

    return {"total_info_bits_per_point": total_info_bits, "rows": rows}


if __name__ == "__main__":
    t0 = time.time()
    cal = run_20_seed_calibration()
    t1 = time.time()
    cod = run_vectorised_coding_sweep()
    t2 = time.time()
    out = {
        "calibration_elapsed_s": round(t1 - t0, 2),
        "coding_elapsed_s": round(t2 - t1, 2),
        "calibration": cal,
        "coding": cod,
    }
    print(json.dumps(out, indent=2))
